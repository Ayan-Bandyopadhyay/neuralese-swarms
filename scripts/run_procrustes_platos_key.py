"""True Plato's Key Test: Closed-Form Orthogonal Procrustes Rotation into Frozen Anchor KV Translator.

Tests the Platonic Representation Hypothesis directly at K=64 with ZERO gradient descent
and ZERO new translator parameters:
  - Anchor: Frozen SmolLM2-1.7B (24L, d=2048) + FROZEN K=64 KV translator (checkpoints/kv_pretrained_k64.pt)
  - New frozen families (same hidden_size=2048, different depths & tokenizers):
      * TinyLlama-1.1B-Chat-v1.0 (22L, d=2048, SentencePiece)
      * OLMo-2-0425-1B-Instruct  (16L, d=2048, OLMo-2 BPE)
  - For each anchor layer l in 0..23, pick nearest proportional source layer and fit on 4,000 unlabeled texts:
      1. Pure Orthogonal Procrustes (uncentered, unscaled): Y_hat = X @ R_l, R_l in O(2048)
      2. Generalized Orthogonal Procrustes (centered + scalar norm): Y_hat = s_l * (X - mu_x) @ R_l + mu_y
      3. Closed-Form Ridge Linear Map (centered, lambda=10.0): Y_hat = (X - mu_x) @ W_l + mu_y
  - Feed mapped 24-layer states STRAIGHT into the FROZEN SmolLM2 K=64 KV translator -> frozen Qwen2.5-1.5B.
  - Evaluate zero-shot on MBPP-8 Standard (n=257) and MBPP-8 Stripped (def f0(v0):, n=257).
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

from scripts.run_kv_cache_mbpp import CrossFamilyKVTranslator, extract_all_layer_pooled
from scripts.run_kv_pretrain_mbpp import build_pretrain_corpus, build_rope_combined_cache
from scripts.run_mbpp_hotpot_swarm import prepare_mbpp_splits
from scripts.run_mbpp_stripped_swarm import strip_identifiers
from src.eval_utils import bootstrap_ci
from src.models import LLMWrapper


def fit_layerwise_closed_form(
    src_tr: List[torch.Tensor],   # list of N tensors, each (L_src, K, D)
    dst_tr: List[torch.Tensor],   # list of N tensors, each (L_dst, K, D)
    src_va: List[torch.Tensor],
    dst_va: List[torch.Tensor],
    dev: torch.device,
    ridge_lambda: float = 10.0,
) -> Tuple[Dict[str, List[Dict]], Dict[str, float]]:
    """Fit per-layer closed-form Procrustes (pure & generalized) and Ridge linear maps on GPU."""
    t0 = time.time()
    L_src = src_tr[0].shape[0]
    L_dst = dst_tr[0].shape[0]
    D = src_tr[0].shape[-1]
    assert dst_tr[0].shape[-1] == D, f"Hidden size mismatch: {D} vs {dst_tr[0].shape[-1]}"

    layer_map = [round(l * (L_src - 1) / (L_dst - 1)) for l in range(L_dst)]
    maps: Dict[str, List[Dict]] = {"procrustes_pure": [], "procrustes_gen": [], "ridge_linear": []}
    cos_scores: Dict[str, List[float]] = {k: [] for k in maps}

    eye_d = torch.eye(D, device=dev, dtype=torch.float32)

    for l_dst in range(L_dst):
        l_src = layer_map[l_dst]
        # Stack (N, K, D) -> (N*K, D) in float32 on GPU
        X = torch.stack([t[l_src] for t in src_tr], dim=0).reshape(-1, D).to(dev, dtype=torch.float32)
        Y = torch.stack([t[l_dst] for t in dst_tr], dim=0).reshape(-1, D).to(dev, dtype=torch.float32)
        Xv = torch.stack([t[l_src] for t in src_va], dim=0).reshape(-1, D).to(dev, dtype=torch.float32)
        Yv = torch.stack([t[l_dst] for t in dst_va], dim=0).reshape(-1, D).to(dev, dtype=torch.float32)

        # 1. Pure Orthogonal Procrustes: min ||X R - Y||_F, R^T R = I
        C_raw = X.T @ Y
        U, S, Vh = torch.linalg.svd(C_raw, full_matrices=False)
        R_pure = U @ Vh
        maps["procrustes_pure"].append({"l_src": l_src, "R": R_pure.cpu()})
        cos_scores["procrustes_pure"].append(float(F.cosine_similarity(Xv @ R_pure, Yv, dim=-1).mean().item()))

        # 2. Generalized Orthogonal Procrustes: Y_hat = s * (X - mu_x) @ R + mu_y
        mu_x = X.mean(dim=0, keepdim=True)
        mu_y = Y.mean(dim=0, keepdim=True)
        Xc = X - mu_x
        Yc = Y - mu_y
        C_c = Xc.T @ Yc
        Uc, Sc, Vhc = torch.linalg.svd(C_c, full_matrices=False)
        R_gen = Uc @ Vhc
        s_gen = float((Sc.sum() / (Xc.pow(2).sum() + 1e-8)).item())
        maps["procrustes_gen"].append({
            "l_src": l_src, "R": R_gen.cpu(), "s": s_gen, "mu_x": mu_x.cpu(), "mu_y": mu_y.cpu()
        })
        Yv_gen = s_gen * ((Xv - mu_x) @ R_gen) + mu_y
        cos_scores["procrustes_gen"].append(float(F.cosine_similarity(Yv_gen, Yv, dim=-1).mean().item()))

        # 3. Closed-Form Ridge Linear Map: W = (Xc^T Xc + lambda * I)^-1 (Xc^T Yc)
        # Scale lambda proportionally to number of samples N*K for stability
        lam = ridge_lambda * (Xc.shape[0] / 1000.0)
        A = Xc.T @ Xc + lam * eye_d
        W_ridge = torch.linalg.solve(A, C_c)
        maps["ridge_linear"].append({
            "l_src": l_src, "W": W_ridge.cpu(), "mu_x": mu_x.cpu(), "mu_y": mu_y.cpu()
        })
        Yv_ridge = (Xv - mu_x) @ W_ridge + mu_y
        cos_scores["ridge_linear"].append(float(F.cosine_similarity(Yv_ridge, Yv, dim=-1).mean().item()))

        del X, Y, Xv, Yv, Xc, Yc, C_raw, C_c, A

    stats = {
        f"{k}_val_cos": round(float(np.mean(v)), 4) for k, v in cos_scores.items()
    }
    stats["fit_sec"] = round(time.time() - t0, 2)
    return maps, stats


@torch.inference_mode()
def apply_closed_form_and_translate(
    feats: List[torch.Tensor],
    method_name: str,
    layer_maps: List[Dict],
    anchor_trans: CrossFamilyKVTranslator,
    dev: torch.device,
    batch_size: int = 32,
) -> List[Tuple[List[torch.Tensor], List[torch.Tensor]]]:
    """Map src features -> anchor hidden space via closed-form map, then run FROZEN anchor KV translator."""
    L_dst = len(layer_maps)
    kvs = []
    # Move layer maps to GPU once
    gpu_maps = []
    for m in layer_maps:
        gm = {"l_src": m["l_src"]}
        for k, v in m.items():
            if isinstance(v, torch.Tensor):
                gm[k] = v.to(dev)
            elif k != "l_src":
                gm[k] = v
        gpu_maps.append(gm)

    for s in range(0, len(feats), batch_size):
        batch = feats[s : s + batch_size]
        B = len(batch)
        K, D = batch[0].shape[1], batch[0].shape[2]
        mapped = torch.empty((B, L_dst, K, D), device=dev, dtype=torch.float32)
        src_b = torch.stack(batch, dim=0).to(dev, dtype=torch.float32)
        for l_dst, gm in enumerate(gpu_maps):
            xl = src_b[:, gm["l_src"], :, :]  # (B, K, D)
            if method_name == "procrustes_pure":
                mapped[:, l_dst] = xl @ gm["R"]
            elif method_name == "procrustes_gen":
                mapped[:, l_dst] = gm["s"] * ((xl - gm["mu_x"]) @ gm["R"]) + gm["mu_y"]
            elif method_name == "ridge_linear":
                mapped[:, l_dst] = (xl - gm["mu_x"]) @ gm["W"] + gm["mu_y"]
        ks, vs = anchor_trans(mapped)
        for b in range(B):
            kvs.append((
                [k[b : b + 1].to(torch.bfloat16).cpu() for k in ks],
                [v[b : b + 1].to(torch.bfloat16).cpu() for v in vs],
            ))
    return kvs


@torch.inference_mode()
def eval_mbpp8_single(
    recv: LLMWrapper,
    test8: List[Dict],
    c2i: Dict[str, int],
    kvs: List[Tuple[List[torch.Tensor], List[torch.Tensor]]],
    seed: int = 42,
) -> Dict:
    dev, dt = recv.device, recv.dtype
    n_layers = recv.model.config.num_hidden_layers
    hits = []
    for it in test8:
        idxs = [c2i[c] for c in it["files"]]
        cont_ids = recv.tokenizer.encode("\nTask description: " + it["prompt"], add_special_tokens=False)[:48]
        c_t = torch.tensor([cont_ids], dtype=torch.long, device=dev).expand(8, -1)
        ks8, vs8 = [], []
        for l in range(n_layers):
            ks8.append(torch.cat([kvs[idx][0][l].to(dev) for idx in idxs], dim=0))
            vs8.append(torch.cat([kvs[idx][1][l].to(dev) for idx in idxs], dim=0))
        cache, c_len = build_rope_combined_cache(recv, [(ks8, vs8, True)], dt)
        pos = torch.arange(c_len, c_len + len(cont_ids), device=dev).unsqueeze(0).expand(8, -1)
        out = recv.model(input_ids=c_t, past_key_values=cache, position_ids=pos, use_cache=False)
        lg = out.logits[:, 3:-1, :].float()
        tgt = c_t[:, 4:]
        nlls = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view(8, -1).mean(dim=1)
        pred = int(nlls.argmin().item())
        hits.append(1.0 if pred == it["ans_idx"] else 0.0)
    mean, lo, hi = bootstrap_ci(hits, seed=seed)
    return {"acc_pct": round(100.0 * mean, 2), "ci95": [round(100.0 * lo, 2), round(100.0 * hi, 2)]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor-ckpt", type=str, default="checkpoints/kv_pretrained_k64.pt")
    parser.add_argument("--k-slots", type=int, default=64)
    parser.add_argument("--n-align", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="results/procrustes_platos_key_k64.json")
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

    print("[1/4] Extracting frozen SmolLM2-1.7B anchor hidden states (24L, d=2048)...", flush=True)
    smol = LLMWrapper("smollm")
    smol_tr = extract_all_layer_pooled(smol, align_tr, k_slots=args.k_slots, batch_size=32)
    smol_va = extract_all_layer_pooled(smol, align_va, k_slots=args.k_slots, batch_size=32)
    n_smol_layers, d_smol = smol.model.config.num_hidden_layers, smol.hidden_size
    del smol
    gc.collect()
    torch.cuda.empty_cache()

    ck = torch.load(args.anchor_ckpt, map_location="cpu", weights_only=False)
    anchor_trans = CrossFamilyKVTranslator(
        n_src_layers=n_smol_layers,
        d_src=d_smol,
        n_dst_layers=28,
        n_kv_heads=2,
        head_dim=128,
        bottleneck=256,
    ).to(dev)
    anchor_trans.load_state_dict(ck["translator"])
    anchor_trans.eval()

    all_std_kvs: Dict[str, List] = {}
    all_str_kvs: Dict[str, List] = {}
    fit_stats: Dict[str, Dict] = {}

    for fam_key, model_id in [
        ("tinyllama", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
        ("olmo2", "allenai/OLMo-2-0425-1B-Instruct"),
    ]:
        print(f"\n[Closed-Form Fit] Loading frozen {model_id}...", flush=True)
        w = LLMWrapper(model_id)
        print(f"  {fam_key}: layers={w.model.config.num_hidden_layers}, hidden_size={w.hidden_size}", flush=True)
        f_tr = extract_all_layer_pooled(w, align_tr, k_slots=args.k_slots, batch_size=32)
        f_va = extract_all_layer_pooled(w, align_va, k_slots=args.k_slots, batch_size=32)
        f_std = extract_all_layer_pooled(w, uniq_std, k_slots=args.k_slots, batch_size=32)
        f_str = extract_all_layer_pooled(w, uniq_str, k_slots=args.k_slots, batch_size=32)
        del w
        gc.collect()
        torch.cuda.empty_cache()

        maps, stats = fit_layerwise_closed_form(f_tr, smol_tr, f_va, smol_va, dev)
        fit_stats[fam_key] = stats
        print(f"  [{fam_key} Closed-Form Fit] {stats}", flush=True)

        for mname, lmaps in maps.items():
            key = f"{fam_key}_{mname}"
            all_std_kvs[key] = apply_closed_form_and_translate(f_std, mname, lmaps, anchor_trans, dev)
            all_str_kvs[key] = apply_closed_form_and_translate(f_str, mname, lmaps, anchor_trans, dev)

        del f_tr, f_va, f_std, f_str, maps
        gc.collect()
        torch.cuda.empty_cache()

    del smol_tr, smol_va, anchor_trans
    gc.collect()
    torch.cuda.empty_cache()

    print("\n[4/4] Evaluating closed-form rotations on frozen Qwen2.5-1.5B (MBPP-8 Standard & Stripped)...", flush=True)
    recv = LLMWrapper("qwen")
    res_std, res_str = {}, {}
    for key in all_std_kvs:
        res_std[key] = eval_mbpp8_single(recv, raw_test8, std_c2i, all_std_kvs[key], seed=args.seed)
        res_str[key] = eval_mbpp8_single(recv, str_test8, str_c2i, all_str_kvs[key], seed=args.seed)
        print(
            f"  {key:28s} | Std={res_std[key]['acc_pct']:5.2f}% {res_std[key]['ci95']} "
            f"| Str={res_str[key]['acc_pct']:5.2f}% {res_str[key]['ci95']}",
            flush=True,
        )

    out = {
        "config": vars(args),
        "closed_form_fit_stats": fit_stats,
        "mbpp8_standard": res_std,
        "mbpp8_stripped": res_str,
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved closed-form Procrustes Plato's Key results to {args.out_json} in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
