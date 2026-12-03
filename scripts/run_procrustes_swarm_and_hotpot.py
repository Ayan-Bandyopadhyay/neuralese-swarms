"""True Plato's Key Mixed 4-Family Swarm (Pure Orthogonal Procrustes) on MBPP-8 + HotpotQA-10Doc.

Fits ONLY Pure Orthogonal Procrustes rotations R_l in O(2048) (Y_hat = X @ R_l, zero gradient descent,
zero new translator parameters) from frozen TinyLlama-1.1B (22L, d=2048) and frozen OLMo-2-1B (16L, d=2048)
straight into frozen SmolLM2-1.7B's K=64 KV translator -> frozen Qwen2.5-1.5B.

Evaluates ALL 4 families + Mixed 4-Family Procrustes Swarm ZERO-SHOT on:
  1. MBPP-8 Standard (n=257, 8-way, chance=12.5%)
  2. MBPP-8 Stripped (def f0(v0):, n=257, 8-way, chance=12.5%)
  3. HotpotQA-10Doc (n=200, 10-doc retrieval, Hit@1 chance=20%, Recall@2)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from datasets import load_dataset

from scripts.run_kv_cache_mbpp import CrossFamilyKVTranslator, extract_all_layer_pooled
from scripts.run_kv_pretrain_mbpp import build_pretrain_corpus, build_rope_combined_cache
from scripts.run_mbpp_hotpot_swarm import prepare_mbpp_splits
from scripts.run_mbpp_stripped_swarm import strip_identifiers
from scripts.run_platos_key_kv_swarm import compute_translated_kvs, eval_mbpp8_multifamily
from src.eval_utils import bootstrap_ci, paired_bootstrap_diff
from src.models import LLMWrapper


def prepare_hotpot_10doc(n_eval: int = 200, seed: int = 42) -> List[Dict]:
    rng = random.Random(seed)
    va_ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation[:2500]")
    items = []
    for r in va_ds:
        ans = r["answer"].strip()
        if not ans or ans.lower() in ("yes", "no") or len(ans) > 35:
            continue
        titles = r["context"]["title"]
        sents = r["context"]["sentences"]
        sup = list(dict.fromkeys(r["supporting_facts"]["title"]))
        if len(sup) < 2 or any(t not in titles for t in sup[:2]) or len(titles) < 10:
            continue
        sup_set = set(sup[:2])
        docs = [(f"{t}: " + " ".join(sents[i]), t in sup_set) for i, t in enumerate(titles[:10])]
        rng.shuffle(docs)
        items.append({
            "docs": [d[0] for d in docs],
            "gold_idxs": [i for i, d in enumerate(docs) if d[1]],
            "question": r["question"].strip(),
            "answer": ans,
        })
        if len(items) >= n_eval:
            break
    return items


def fit_pure_procrustes(
    src_tr: List[torch.Tensor],
    dst_tr: List[torch.Tensor],
    src_va: List[torch.Tensor],
    dst_va: List[torch.Tensor],
    dev: torch.device,
) -> Tuple[List[Dict], Dict[str, float]]:
    """Pure Orthogonal Procrustes per layer: R_l = U V^T from SVD(X^T Y), zero training."""
    t0 = time.time()
    L_src, L_dst = src_tr[0].shape[0], dst_tr[0].shape[0]
    D = src_tr[0].shape[-1]
    layer_map = [round(l * (L_src - 1) / (L_dst - 1)) for l in range(L_dst)]
    maps, cos_list = [], []
    for l_dst in range(L_dst):
        l_src = layer_map[l_dst]
        X = torch.stack([t[l_src] for t in src_tr], dim=0).reshape(-1, D).to(dev, dtype=torch.float32)
        Y = torch.stack([t[l_dst] for t in dst_tr], dim=0).reshape(-1, D).to(dev, dtype=torch.float32)
        Xv = torch.stack([t[l_src] for t in src_va], dim=0).reshape(-1, D).to(dev, dtype=torch.float32)
        Yv = torch.stack([t[l_dst] for t in dst_va], dim=0).reshape(-1, D).to(dev, dtype=torch.float32)

        U, _, Vh = torch.linalg.svd(X.T @ Y, full_matrices=False)
        R = U @ Vh
        maps.append({"l_src": l_src, "R": R.cpu()})
        cos_list.append(float(F.cosine_similarity(Xv @ R, Yv, dim=-1).mean().item()))
        del X, Y, Xv, Yv, U, Vh, R
    return maps, {"val_cos": round(float(np.mean(cos_list)), 4), "fit_sec": round(time.time() - t0, 2)}


@torch.inference_mode()
def rotate_and_translate(
    feats: List[torch.Tensor],
    layer_maps: List[Dict],
    anchor_trans: CrossFamilyKVTranslator,
    dev: torch.device,
    batch_size: int = 32,
) -> List[Tuple[List[torch.Tensor], List[torch.Tensor]]]:
    L_dst = len(layer_maps)
    gpu_maps = [{"l_src": m["l_src"], "R": m["R"].to(dev)} for m in layer_maps]
    kvs = []
    for s in range(0, len(feats), batch_size):
        batch = feats[s : s + batch_size]
        B = len(batch)
        K, D = batch[0].shape[1], batch[0].shape[2]
        src_b = torch.stack(batch, dim=0).to(dev, dtype=torch.float32)
        mapped = torch.empty((B, L_dst, K, D), device=dev, dtype=torch.float32)
        for l_dst, gm in enumerate(gpu_maps):
            mapped[:, l_dst] = src_b[:, gm["l_src"], :, :] @ gm["R"]
        ks, vs = anchor_trans(mapped)
        for b in range(B):
            kvs.append((
                [k[b : b + 1].to(torch.bfloat16).cpu() for k in ks],
                [v[b : b + 1].to(torch.bfloat16).cpu() for v in vs],
            ))
    return kvs


@torch.inference_mode()
def eval_hotpot10_multifamily(
    recv: LLMWrapper,
    hp_items: List[Dict],
    d2i: Dict[str, int],
    fam_kvs: Dict[str, List[Tuple[List[torch.Tensor], List[torch.Tensor]]]],
    seed: int = 42,
) -> Dict:
    dev, dt = recv.device, recv.dtype
    n_layers = recv.model.config.num_hidden_layers
    het_assign = ["smollm", "tinyllama", "olmo2", "smollm", "tinyllama", "olmo2", "smollm", "tinyllama", "olmo2", "smollm"]
    modes = ["smollm_anchor", "tinyllama_procrustes", "olmo2_procrustes", "het_4family_procrustes_swarm", "shuffled_control"]
    hit1: Dict[str, List[float]] = {m: [] for m in modes}
    rec2: Dict[str, List[float]] = {m: [] for m in modes}
    rng = random.Random(seed + 777)

    for it in hp_items:
        idxs = [d2i[d] for d in it["docs"]]
        shuf = idxs[:]
        rng.shuffle(shuf)
        gold_set = set(it["gold_idxs"])
        q_ids = recv.tokenizer.encode("\nQuestion: " + it["question"], add_special_tokens=False)[:48]
        q_t = torch.tensor([q_ids], dtype=torch.long, device=dev).expand(10, -1)

        for m in modes:
            use_idxs = shuf if m == "shuffled_control" else idxs
            ks10, vs10 = [], []
            for l in range(n_layers):
                k_parts, v_parts = [], []
                for j, idx in enumerate(use_idxs):
                    if m in ("smollm_anchor", "shuffled_control"):
                        src_kv = fam_kvs["smollm"][idx]
                    elif m == "tinyllama_procrustes":
                        src_kv = fam_kvs["tinyllama"][idx]
                    elif m == "olmo2_procrustes":
                        src_kv = fam_kvs["olmo2"][idx]
                    elif m == "het_4family_procrustes_swarm":
                        src_kv = fam_kvs[het_assign[j]][idx]
                    k_parts.append(src_kv[0][l].to(dev))
                    v_parts.append(src_kv[1][l].to(dev))
                ks10.append(torch.cat(k_parts, dim=0))
                vs10.append(torch.cat(v_parts, dim=0))

            cache, c_len = build_rope_combined_cache(recv, [(ks10, vs10, True)], dt)
            pos = torch.arange(c_len, c_len + len(q_ids), device=dev).unsqueeze(0).expand(10, -1)
            out = recv.model(input_ids=q_t, past_key_values=cache, position_ids=pos, use_cache=False)
            lg = out.logits[:, 2:-1, :].float()
            tgt = q_t[:, 3:]
            nlls = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view(10, -1).mean(dim=1)
            top2 = torch.topk(-nlls, k=2).indices.tolist()
            hit1[m].append(1.0 if top2[0] in gold_set else 0.0)
            rec2[m].append(len(set(top2) & gold_set) / max(1, len(gold_set)))

    res = {}
    print(f"\n=== [HotpotQA-10Doc] True Plato's Key (Pure Procrustes) Multi-Family Results (n={len(hp_items)}) ===", flush=True)
    for m in modes:
        h_m, h_lo, h_hi = bootstrap_ci(hit1[m], seed=seed)
        r_m, r_lo, r_hi = bootstrap_ci(rec2[m], seed=seed)
        res[m] = {
            "hit1_pct": round(100.0 * h_m, 2),
            "hit1_ci95": [round(100.0 * h_lo, 2), round(100.0 * h_hi, 2)],
            "recall2_pct": round(100.0 * r_m, 2),
            "recall2_ci95": [round(100.0 * r_lo, 2), round(100.0 * r_hi, 2)],
        }
        print(
            f"  {m:30s}: Hit@1={res[m]['hit1_pct']:5.2f}% {res[m]['hit1_ci95']} | "
            f"Rec@2={res[m]['recall2_pct']:5.2f}% {res[m]['recall2_ci95']}",
            flush=True,
        )

    res["paired_diffs_hit1_pct"] = {
        "het4fam_vs_shuffled": [round(100.0 * x, 2) for x in paired_bootstrap_diff(hit1["het_4family_procrustes_swarm"], hit1["shuffled_control"], seed=seed)],
        "het4fam_vs_smollm": [round(100.0 * x, 2) for x in paired_bootstrap_diff(hit1["het_4family_procrustes_swarm"], hit1["smollm_anchor"], seed=seed)],
    }
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor-ckpt", type=str, default="checkpoints/kv_pretrained_k64.pt")
    parser.add_argument("--k-slots", type=int, default=64)
    parser.add_argument("--n-align", type=int, default=4000)
    parser.add_argument("--n-hotpot", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="results/procrustes_swarm_and_hotpot_k64.json")
    args = parser.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_pairs, val_pairs = build_pretrain_corpus(n_code=3000, n_wiki=3000, seed=args.seed)
    align_tr = [c for c, _ in tr_pairs[: args.n_align]]
    align_va = [c for c, _ in val_pairs[:120]]

    _, _, raw_test8 = prepare_mbpp_splits(seed=args.seed)
    str_test8 = [
        {"files": [strip_identifiers(c) for c in it["files"]], "prompt": it["prompt"], "ans_idx": it["ans_idx"]}
        for it in raw_test8
    ]
    uniq_std = list(dict.fromkeys(c for it in raw_test8 for c in it["files"]))
    std_c2i = {c: i for i, c in enumerate(uniq_std)}
    uniq_str = list(dict.fromkeys(c for it in str_test8 for c in it["files"]))
    str_c2i = {c: i for i, c in enumerate(uniq_str)}

    hp_items = prepare_hotpot_10doc(n_eval=args.n_hotpot, seed=args.seed)
    uniq_hp = list(dict.fromkeys(d for it in hp_items for d in it["docs"]))
    hp_d2i = {d: i for i, d in enumerate(uniq_hp)}
    print(f"Prepared MBPP-8 (n={len(raw_test8)}) and HotpotQA-10Doc (n={len(hp_items)}, {len(uniq_hp)} unique docs).", flush=True)

    print("\n[1/4] Extracting frozen SmolLM2-1.7B anchor features & KVs...", flush=True)
    smol = LLMWrapper("smollm")
    smol_tr = extract_all_layer_pooled(smol, align_tr, k_slots=args.k_slots, batch_size=32)
    smol_va = extract_all_layer_pooled(smol, align_va, k_slots=args.k_slots, batch_size=32)
    smol_std = extract_all_layer_pooled(smol, uniq_std, k_slots=args.k_slots, batch_size=32)
    smol_str = extract_all_layer_pooled(smol, uniq_str, k_slots=args.k_slots, batch_size=32)
    smol_hp = extract_all_layer_pooled(smol, uniq_hp, k_slots=args.k_slots, batch_size=32)
    n_smol_layers, d_smol = smol.model.config.num_hidden_layers, smol.hidden_size
    del smol
    gc.collect()
    torch.cuda.empty_cache()

    ck = torch.load(args.anchor_ckpt, map_location="cpu", weights_only=False)
    anchor_trans = CrossFamilyKVTranslator(
        n_src_layers=n_smol_layers, d_src=d_smol, n_dst_layers=28, n_kv_heads=2, head_dim=128, bottleneck=256
    ).to(dev)
    anchor_trans.load_state_dict(ck["translator"])
    anchor_trans.eval()

    fam_std_kvs: Dict[str, List] = {"smollm": compute_translated_kvs(anchor_trans, smol_std, dev, torch.bfloat16)}
    fam_str_kvs: Dict[str, List] = {"smollm": compute_translated_kvs(anchor_trans, smol_str, dev, torch.bfloat16)}
    fam_hp_kvs: Dict[str, List] = {"smollm": compute_translated_kvs(anchor_trans, smol_hp, dev, torch.bfloat16)}
    del smol_std, smol_str, smol_hp
    gc.collect()

    fit_stats = {}
    for fam_key, model_id in [
        ("tinyllama", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
        ("olmo2", "allenai/OLMo-2-0425-1B-Instruct"),
    ]:
        print(f"\n[Pure Procrustes] Loading frozen {model_id}...", flush=True)
        w = LLMWrapper(model_id)
        f_tr = extract_all_layer_pooled(w, align_tr, k_slots=args.k_slots, batch_size=32)
        f_va = extract_all_layer_pooled(w, align_va, k_slots=args.k_slots, batch_size=32)
        f_std = extract_all_layer_pooled(w, uniq_std, k_slots=args.k_slots, batch_size=32)
        f_str = extract_all_layer_pooled(w, uniq_str, k_slots=args.k_slots, batch_size=32)
        f_hp = extract_all_layer_pooled(w, uniq_hp, k_slots=args.k_slots, batch_size=32)
        del w
        gc.collect()
        torch.cuda.empty_cache()

        lmaps, stats = fit_pure_procrustes(f_tr, smol_tr, f_va, smol_va, dev)
        fit_stats[fam_key] = stats
        print(f"  [{fam_key} Pure Procrustes] {stats}", flush=True)

        fam_std_kvs[fam_key] = rotate_and_translate(f_std, lmaps, anchor_trans, dev)
        fam_str_kvs[fam_key] = rotate_and_translate(f_str, lmaps, anchor_trans, dev)
        fam_hp_kvs[fam_key] = rotate_and_translate(f_hp, lmaps, anchor_trans, dev)

        del f_tr, f_va, f_std, f_str, f_hp, lmaps
        gc.collect()
        torch.cuda.empty_cache()

    del smol_tr, smol_va, anchor_trans
    gc.collect()
    torch.cuda.empty_cache()

    print("\n[4/4] Loading frozen Qwen2.5-1.5B for Mixed 4-Family Procrustes Swarm Evaluation...", flush=True)
    recv = LLMWrapper("qwen")
    res_std = eval_mbpp8_multifamily("MBPP-8_Standard_Procrustes", recv, raw_test8, std_c2i, fam_std_kvs, seed=args.seed)
    res_str = eval_mbpp8_multifamily("MBPP-8_Stripped_Procrustes", recv, str_test8, str_c2i, fam_str_kvs, seed=args.seed)
    res_hp = eval_hotpot10_multifamily(recv, hp_items, hp_d2i, fam_hp_kvs, seed=args.seed)

    out = {
        "config": vars(args),
        "pure_procrustes_fit_stats": fit_stats,
        "mbpp8_standard": res_std,
        "mbpp8_stripped": res_str,
        "hotpot10": res_hp,
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Procrustes 4-Family Swarm + HotpotQA results to {args.out_json} in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
