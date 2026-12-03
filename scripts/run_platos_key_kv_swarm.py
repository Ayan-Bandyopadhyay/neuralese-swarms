"""Plato's Key + C2C: Zero-Shot 3-Family Layer-Wise RoPE KV-Cache Swarm (SmolLM2 + TinyLlama + OLMo-2 -> Qwen2.5).

Demonstrates true O(N) Plato's Key universal alignment in 28-layer RoPE KV-cache space:
  - Anchor: Frozen `SmolLM2-1.7B` (24L) + pretrained `CrossFamilyKVTranslator` (`kv_pretrained_smol2qwen.pt`)
    defines the frozen 28-layer Universal KV Space `(K_hub[0..27], V_hub[0..27])` for frozen `Qwen2.5-1.5B`.
  - Zero-Shot Family 2: Frozen `TinyLlama-1.1B-Chat-v1.0` (22L, SentencePiece) aligns to the frozen
    28-layer `(K_hub, V_hub)` via PURE MSE + Cosine on 4,000 unlabeled Python+Wiki texts
    (ZERO Qwen2.5 backprop, ZERO task labels, ZERO MBPP data!).
  - Zero-Shot Family 3: Frozen `allenai/OLMo-2-0425-1B-Instruct` (16L, OLMo-2 BPE) aligns via
    PURE MSE + Cosine on the exact same 4,000 unlabeled texts (ZERO Qwen2.5 backprop!).
  - Heterogeneous 3-Family Swarm: Mixes SmolLM2 + TinyLlama + OLMo-2 workers INSIDE the same
    8-file MBPP-8 swarm -> frozen Qwen2.5-1.5B coordinator (0 literal code words!).

Evaluated ZERO-SHOT on BOTH:
  - `MBPP-8 Standard` (n=257 full sanitized test, chance = 12.5%)
  - `MBPP-8 Stripped` (`def f0(v0):`, n=257, zero function/variable names, chance = 12.5%)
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
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_kv_cache_mbpp import CrossFamilyKVTranslator, extract_all_layer_pooled
from scripts.run_kv_pretrain_mbpp import build_pretrain_corpus, build_rope_combined_cache
from scripts.run_mbpp_hotpot_swarm import prepare_mbpp_splits
from scripts.run_mbpp_stripped_swarm import strip_identifiers
from src.eval_utils import bootstrap_ci, paired_bootstrap_diff
from src.hub import make_warmup_cosine_scheduler
from src.models import LLMWrapper


def train_zero_shot_kv_align(
    translator: CrossFamilyKVTranslator,
    src_feats: List[torch.Tensor],
    tgt_k: torch.Tensor,
    tgt_v: torch.Tensor,
    val_src_feats: List[torch.Tensor],
    val_tgt_k: torch.Tensor,
    val_tgt_v: torch.Tensor,
    steps: int = 900,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    label: str = "NewFamily",
) -> Dict:
    """Pure MSE + Cosine alignment of a new frozen LLM family to the frozen 28-layer KV Hub (ZERO Qwen backprop!)."""
    dev = tgt_k.device
    translator.to(dev).train()
    opt = torch.optim.AdamW(translator.parameters(), lr=lr, weight_decay=0.01)
    sched = make_warmup_cosine_scheduler(opt, warmup_steps=50, total_steps=steps)
    rng = random.Random(seed)
    t0 = time.time()

    val_x = torch.stack(val_src_feats, dim=0).to(dev)  # (N_v, L_src, K, D_src)
    v_mse, v_cos_k, v_cos_v = 0.0, 0.0, 0.0

    for step in range(1, steps + 1):
        idxs = rng.sample(range(len(src_feats)), batch_size)
        xb = torch.stack([src_feats[i] for i in idxs], dim=0).to(dev)
        ks, vs = translator(xb)
        pk = torch.stack(ks, dim=1)  # (B, 28, 2, K, 128)
        pv = torch.stack(vs, dim=1)
        tk = tgt_k[idxs].float()
        tv = tgt_v[idxs].float()

        loss_mse = F.mse_loss(pk, tk) + F.mse_loss(pv, tv)
        loss_cos = 0.5 * (
            (1.0 - F.cosine_similarity(pk, tk, dim=-1).mean())
            + (1.0 - F.cosine_similarity(pv, tv, dim=-1).mean())
        )
        loss = loss_mse + 0.5 * loss_cos

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(translator.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (1, 150, 450, steps):
            translator.eval()
            with torch.inference_mode():
                vks, vvs = translator(val_x)
                vpk = torch.stack(vks, dim=1)
                vpv = torch.stack(vvs, dim=1)
                vtk = val_tgt_k.float()
                vtv = val_tgt_v.float()
                v_mse = float((F.mse_loss(vpk, vtk) + F.mse_loss(vpv, vtv)).item())
                v_cos_k = float(F.cosine_similarity(vpk, vtk, dim=-1).mean().item())
                v_cos_v = float(F.cosine_similarity(vpv, vtv, dim=-1).mean().item())
            translator.train()
            print(
                f"  [ZeroShot Align {label}] Step {step:4d}/{steps} | loss={loss.item():.4f} | "
                f"val_mse={v_mse:.4f} | val_cos_K={v_cos_k:.4f} | val_cos_V={v_cos_v:.4f} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    translator.eval()
    return {
        "val_mse": round(v_mse, 5),
        "val_cos_k": round(v_cos_k, 4),
        "val_cos_v": round(v_cos_v, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }


@torch.inference_mode()
def compute_translated_kvs(
    translator: CrossFamilyKVTranslator,
    feats: List[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 32,
) -> List[Tuple[List[torch.Tensor], List[torch.Tensor]]]:
    kvs = []
    for s in range(0, len(feats), batch_size):
        sub = torch.stack(feats[s : s + batch_size], dim=0).to(device)
        ks, vs = translator(sub)
        for b in range(sub.shape[0]):
            kvs.append(([k[b : b + 1].to(dtype).cpu() for k in ks], [v[b : b + 1].to(dtype).cpu() for v in vs]))
    return kvs


@torch.inference_mode()
def eval_mbpp8_multifamily(
    name: str,
    recv: LLMWrapper,
    test8: List[Dict],
    c2i: Dict[str, int],
    fam_kvs: Dict[str, List[Tuple[List[torch.Tensor], List[torch.Tensor]]]],
    seed: int = 42,
) -> Dict:
    dev, dt = recv.device, recv.dtype
    n_layers = recv.model.config.num_hidden_layers
    het_assign = ["smollm", "tinyllama", "olmo2", "smollm", "tinyllama", "olmo2", "smollm", "tinyllama"]
    modes = ["smollm_anchor", "tinyllama_0shot", "olmo2_0shot", "het_3family_swarm", "shuffled_control"]
    hits: Dict[str, List[float]] = {m: [] for m in modes}
    rng = random.Random(seed + 999)

    for it in test8:
        idxs = [c2i[c] for c in it["files"]]
        shuf = idxs[:]
        rng.shuffle(shuf)
        cont_ids = recv.tokenizer.encode("\nTask description: " + it["prompt"], add_special_tokens=False)[:48]
        c_t = torch.tensor([cont_ids], dtype=torch.long, device=dev).expand(8, -1)

        for m in modes:
            use_idxs = shuf if m == "shuffled_control" else idxs
            ks8, vs8 = [], []
            for l in range(n_layers):
                k_parts, v_parts = [], []
                for j, idx in enumerate(use_idxs):
                    if m in ("smollm_anchor", "shuffled_control"):
                        src_kv = fam_kvs["smollm"][idx]
                    elif m == "tinyllama_0shot":
                        src_kv = fam_kvs["tinyllama"][idx]
                    elif m == "olmo2_0shot":
                        src_kv = fam_kvs["olmo2"][idx]
                    elif m == "het_3family_swarm":
                        src_kv = fam_kvs[het_assign[j]][idx]
                    k_parts.append(src_kv[0][l].to(dev))
                    v_parts.append(src_kv[1][l].to(dev))
                ks8.append(torch.cat(k_parts, dim=0))
                vs8.append(torch.cat(v_parts, dim=0))

            cache, c_len = build_rope_combined_cache(recv, [(ks8, vs8, True)], dt)
            pos = torch.arange(c_len, c_len + len(cont_ids), device=dev).unsqueeze(0).expand(8, -1)
            out = recv.model(input_ids=c_t, past_key_values=cache, position_ids=pos, use_cache=False)
            lg = out.logits[:, 3:-1, :].float()
            tgt = c_t[:, 4:]
            nlls = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view(8, -1).mean(dim=1)
            pred = int(nlls.argmin().item())
            hits[m].append(1.0 if pred == it["ans_idx"] else 0.0)

    res = {}
    print(f"\n=== [{name}] Zero-Shot 3-Family Plato's Key KV-Cache Results (n={len(test8)}, 0 literal words) ===", flush=True)
    for m in modes:
        mean, lo, hi = bootstrap_ci(hits[m], seed=seed)
        res[m] = {"acc_pct": round(100.0 * mean, 2), "ci95": [round(100.0 * lo, 2), round(100.0 * hi, 2)]}
        print(f"  {m:22s}: {res[m]['acc_pct']:5.2f}% {res[m]['ci95']}", flush=True)

    res["paired_diffs_pct"] = {
        "het3fam_vs_shuffled": [round(100.0 * x, 2) for x in paired_bootstrap_diff(hits["het_3family_swarm"], hits["shuffled_control"], seed=seed)],
        "tinyllama_0shot_vs_smollm": [round(100.0 * x, 2) for x in paired_bootstrap_diff(hits["tinyllama_0shot"], hits["smollm_anchor"], seed=seed)],
        "olmo2_0shot_vs_smollm": [round(100.0 * x, 2) for x in paired_bootstrap_diff(hits["olmo2_0shot"], hits["smollm_anchor"], seed=seed)],
        "het3fam_vs_smollm": [round(100.0 * x, 2) for x in paired_bootstrap_diff(hits["het_3family_swarm"], hits["smollm_anchor"], seed=seed)],
    }
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor-ckpt", type=str, default="checkpoints/kv_pretrained_smol2qwen.pt")
    parser.add_argument("--k-slots", type=int, default=16)
    parser.add_argument("--n-align", type=int, default=4000)
    parser.add_argument("--align-steps", type=int, default=900)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=str, default="")
    parser.add_argument("--out-json", type=str, default="results/platos_key_kv_swarm.json")
    args = parser.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Preparing {args.n_align} unlabeled alignment texts + MBPP-8 Standard & Stripped test sets...", flush=True)
    tr_pairs, val_pairs = build_pretrain_corpus(n_code=3000, n_wiki=3000, seed=args.seed)
    align_tr_texts = [c for c, _ in tr_pairs[: args.n_align]]
    align_va_texts = [c for c, _ in val_pairs[:120]]

    _, _, raw_test8 = prepare_mbpp_splits(seed=args.seed)
    str_test8 = [
        {"files": [strip_identifiers(c) for c in it["files"]], "prompt": it["prompt"], "ans_idx": it["ans_idx"]}
        for it in raw_test8
    ]
    uniq_std = list(dict.fromkeys(c for it in raw_test8 for c in it["files"]))
    std_c2i = {c: i for i, c in enumerate(uniq_std)}
    uniq_str = list(dict.fromkeys(c for it in str_test8 for c in it["files"]))
    str_c2i = {c: i for i, c in enumerate(uniq_str)}

    # 1. Load frozen SmolLM2-1.7B anchor + pretrained 28-layer RoPE KV translator -> generate target KV Hub!
    print("\n[1/4] Generating frozen 28-layer KV Hub targets from SmolLM2-1.7B anchor...", flush=True)
    smol = LLMWrapper("smollm")
    ck = torch.load(args.anchor_ckpt, map_location="cpu", weights_only=False)
    trans_smol = CrossFamilyKVTranslator(
        n_src_layers=smol.model.config.num_hidden_layers,
        d_src=smol.hidden_size,
        n_dst_layers=28,
        n_kv_heads=2,
        head_dim=128,
        bottleneck=256,
    ).to(dev)
    trans_smol.load_state_dict(ck["translator"])
    trans_smol.eval()

    smol_tr_f = extract_all_layer_pooled(smol, align_tr_texts, k_slots=args.k_slots, batch_size=32)
    smol_va_f = extract_all_layer_pooled(smol, align_va_texts, k_slots=args.k_slots, batch_size=32)
    smol_std_f = extract_all_layer_pooled(smol, uniq_std, k_slots=args.k_slots, batch_size=32)
    smol_str_f = extract_all_layer_pooled(smol, uniq_str, k_slots=args.k_slots, batch_size=32)

    with torch.inference_mode():
        tk_list, tv_list = [], []
        for s in range(0, len(smol_tr_f), 64):
            sub = torch.stack(smol_tr_f[s : s + 64], dim=0).to(dev)
            ks, vs = trans_smol(sub)
            tk_list.append(torch.stack(ks, dim=1).to(torch.bfloat16))
            tv_list.append(torch.stack(vs, dim=1).to(torch.bfloat16))
        tgt_k_tr = torch.cat(tk_list, dim=0)  # (N_align, 28, 2, 16, 128) on GPU (~1.1 GB!)
        tgt_v_tr = torch.cat(tv_list, dim=0)

        vsub = torch.stack(smol_va_f, dim=0).to(dev)
        vks, vvs = trans_smol(vsub)
        tgt_k_va = torch.stack(vks, dim=1).to(torch.bfloat16)
        tgt_v_va = torch.stack(vvs, dim=1).to(torch.bfloat16)

    fam_std_kvs: Dict[str, List] = {"smollm": compute_translated_kvs(trans_smol, smol_std_f, dev, torch.bfloat16)}
    fam_str_kvs: Dict[str, List] = {"smollm": compute_translated_kvs(trans_smol, smol_str_f, dev, torch.bfloat16)}

    del smol, smol_tr_f, smol_va_f, smol_std_f, smol_str_f, trans_smol
    gc.collect()
    torch.cuda.empty_cache()

    # 2 & 3. Zero-Shot Align TinyLlama-1.1B (22L) and OLMo-2-1B (16L) to the frozen 28L KV Hub!
    align_stats = {}
    for fam_key, model_id in [
        ("tinyllama", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
        ("olmo2", "allenai/OLMo-2-0425-1B-Instruct"),
    ]:
        print(f"\n[Zero-Shot Align] Loading 100% frozen {model_id}...", flush=True)
        w = LLMWrapper(model_id)
        f_tr = extract_all_layer_pooled(w, align_tr_texts, k_slots=args.k_slots, batch_size=32)
        f_va = extract_all_layer_pooled(w, align_va_texts, k_slots=args.k_slots, batch_size=32)
        f_std = extract_all_layer_pooled(w, uniq_std, k_slots=args.k_slots, batch_size=32)
        f_str = extract_all_layer_pooled(w, uniq_str, k_slots=args.k_slots, batch_size=32)

        trans_new = CrossFamilyKVTranslator(
            n_src_layers=w.model.config.num_hidden_layers,
            d_src=w.hidden_size,
            n_dst_layers=28,
            n_kv_heads=2,
            head_dim=128,
            bottleneck=256,
        ).to(dev)
        del w
        gc.collect()
        torch.cuda.empty_cache()

        align_stats[fam_key] = train_zero_shot_kv_align(
            trans_new, f_tr, tgt_k_tr, tgt_v_tr, f_va, tgt_k_va, tgt_v_va,
            steps=args.align_steps, batch_size=64, lr=1e-3, seed=args.seed, label=fam_key
        )
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            ckpt_p = os.path.join(args.save_dir, f"{fam_key}_k{args.k_slots}.pt")
            torch.save({"translator": trans_new.state_dict(), "k_slots": args.k_slots, "model_id": model_id}, ckpt_p)
            print(f"  Saved {fam_key} K={args.k_slots} checkpoint to {ckpt_p}", flush=True)
        fam_std_kvs[fam_key] = compute_translated_kvs(trans_new, f_std, dev, torch.bfloat16)
        fam_str_kvs[fam_key] = compute_translated_kvs(trans_new, f_str, dev, torch.bfloat16)

        del f_tr, f_va, f_std, f_str, trans_new
        gc.collect()
        torch.cuda.empty_cache()

    del tgt_k_tr, tgt_v_tr, tgt_k_va, tgt_v_va
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Evaluate ALL 3 frozen families + Heterogeneous 3-Family Swarm into 100% frozen Qwen2.5-1.5B!
    print("\n[4/4] Loading 100% frozen Qwen2.5-1.5B coordinator for Zero-Shot 3-Family Evaluation...", flush=True)
    recv = LLMWrapper("qwen")
    res_std = eval_mbpp8_multifamily("MBPP-8_Standard", recv, raw_test8, std_c2i, fam_std_kvs, seed=args.seed)
    res_str = eval_mbpp8_multifamily("MBPP-8_Stripped", recv, str_test8, str_c2i, fam_str_kvs, seed=args.seed)

    out = {
        "config": vars(args),
        "zero_shot_kv_alignment": align_stats,
        "mbpp8_standard": res_std,
        "mbpp8_stripped": res_str,
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Plato's Key 3-Family KV Swarm results to {args.out_json} in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
