"""Words-Before-KV (v=0.5) Follow-Up Suite:
  1. Full-scale MBPP Free-Form Code Generation (all sanitized test problems, n<=257, M=16):
     - Surprisal-Only (M=16)
     - Shuffled-KV + Words-Before-KV (v=0.5, M=16)
     - Words-Before-KV (v=1.0, M=16)
     - Words-Before-KV (v=0.5, M=16)
     with exact paired McNemar p-values & bootstrap 95% CIs.

  2. Cross-Family Zero-Training Procrustes Replication on MBPP-8 Stripped (n=257, M=16):
     - Fits closed-form Pure Orthogonal Procrustes (R_l in O(2048)) for TinyLlama-1.1B & OLMo-2-1B
       straight into SmolLM2's frozen K=64 KV translator -> frozen Qwen2.5-1.5B.
     - Compares Pure KV (M=0), Surprisal-Only (M=16), Shuffled-KV + WBK (v=0.5),
       and Hybrid Words-Before-KV (v=0.5, M=16) for each family + Mixed 3-Family Swarm.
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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_kv_cache_mbpp import extract_all_layer_pooled
from scripts.run_kv_generative_eval import (
    clean_generated_body,
    greedy_generate_from_kv,
    greedy_generate_from_text,
    load_mbpp_gen_problems,
    run_unit_tests,
)
from scripts.run_kv_hybrid_diagnostics import paired_summary, score_candidates_ex
from scripts.run_kv_hybrid_surprisal import (
    empty_device_cache,
    extract_pooled_and_surprisal,
    load_translator,
    select_top_m_words,
    stat_dict,
)
from scripts.run_kv_pretrain_mbpp import build_pretrain_corpus
from scripts.run_mbpp_hotpot_swarm import prepare_mbpp_splits
from scripts.run_mbpp_stripped_swarm import strip_identifiers
from scripts.run_procrustes_platos_key import fit_layerwise_closed_form
from src.models import LLMWrapper


@torch.inference_mode()
def greedy_generate_words_before_kv(
    recv: LLMWrapper,
    copied_text: str,
    ks_kv: List[torch.Tensor],
    vs_kv: List[torch.Tensor],
    header_text: str,
    v_scale: float = 0.5,
    max_new_tokens: int = 96,
) -> Tuple[str, float]:
    """Build real Qwen KV for copied_text at pos 0..P-1, append translated KV at P..P+K-1, then decode."""
    dev = recv.device
    cfg_q = recv.model.config
    vs_scaled = [v * v_scale for v in vs_kv]

    if not copied_text:
        return greedy_generate_from_kv(recv, [(ks_kv, vs_scaled, True)], header_text, max_new_tokens=max_new_tokens)

    c_ids = recv.tokenizer.encode("Key terms: " + copied_text + "\n", add_special_tokens=False)[:96]
    c_inp = torch.tensor([c_ids], dtype=torch.long, device=dev)
    c_out = recv.model(input_ids=c_inp, use_cache=True)
    pkv_txt = c_out.past_key_values
    ks_txt = [pkv_txt.layers[l].keys.detach() for l in range(cfg_q.num_hidden_layers)]
    vs_txt = [pkv_txt.layers[l].values.detach() for l in range(cfg_q.num_hidden_layers)]

    return greedy_generate_from_kv(
        recv,
        [(ks_txt, vs_txt, False), (ks_kv, vs_scaled, True)],
        header_text,
        max_new_tokens=max_new_tokens,
    )


@torch.inference_mode()
def run_full_mbpp_gen(
    ckpt: str,
    k_slots: int = 64,
    m_tokens: int = 16,
    max_new_tokens: int = 96,
    seed: int = 42,
    out_json: str = "results/kv_wbk_mbpp_gen_full_k64.json",
) -> Dict:
    problems = load_mbpp_gen_problems(n_eval=500, seed=seed)  # load all valid sanitized test problems (~257)
    n_eval = len(problems)
    print(f"\n=== Full MBPP Code Gen Words-Before-KV (n={n_eval}, K={k_slots}, M={m_tokens}) ===", flush=True)

    sender = LLMWrapper("smollm")
    specs = [f"Task: {p['prompt']}\nExample: {p['example_test']}" for p in problems]
    feats, wscores = extract_pooled_and_surprisal(sender, specs, k_slots=k_slots, batch_size=16)
    n_src_layers, d_src = sender.model.config.num_hidden_layers, sender.hidden_size
    sender.close()
    empty_device_cache(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    recv = LLMWrapper("qwen")
    dev, dt = recv.device, recv.dtype
    translator = load_translator(ckpt, n_src_layers, d_src, recv)

    kvs = []
    for s in range(0, len(feats), 16):
        sub = torch.stack(feats[s : s + 16], dim=0).to(dev)
        ks, vs = translator(sub)
        for b in range(sub.shape[0]):
            kvs.append(([k[b : b + 1].to(dt).cpu() for k in ks], [v[b : b + 1].to(dt).cpu() for v in vs]))

    shuf_order = list(range(n_eval))
    random.Random(777).shuffle(shuf_order)

    out: Dict = {"n_eval": n_eval, "k_slots": k_slots, "m_tokens": m_tokens, "max_new_tokens": max_new_tokens}
    mode_hits: Dict[str, List[float]] = {}

    def save_now():
        os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(out, f, indent=2)

    modes = [
        ("surprisal_only", False, False, 1.0),
        ("wbk_v0.5", True, False, 0.5),
        ("wbk_v1.0", True, False, 1.0),
        ("shuf_wbk_v0.5", True, True, 0.5),
    ]

    for name, use_kv, shuf, v_scale in modes:
        t0 = time.time()
        hits = []
        for idx, p in enumerate(problems):
            copied = select_top_m_words(wscores[idx], m_tokens)
            if not use_kv:
                gen, _ = greedy_generate_from_text(recv, f"Key terms: {copied}", p["header"], max_new_tokens=max_new_tokens)
            else:
                kv_i = shuf_order[idx] if shuf else idx
                ks1 = [k.to(dev) for k in kvs[kv_i][0]]
                vs1 = [v.to(dev) for v in kvs[kv_i][1]]
                gen, _ = greedy_generate_words_before_kv(
                    recv, copied, ks1, vs1, p["header"], v_scale=v_scale, max_new_tokens=max_new_tokens
                )
            code = clean_generated_body(p["header"], gen)
            hits.append(1.0 if run_unit_tests(code, p["eval_tests"]) else 0.0)
        mode_hits[name] = hits
        out[name] = stat_dict(hits, seed)
        print(f"  [{name:18s}] pass@1={out[name]['pct']:5.2f}% {out[name]['ci95']} ({time.time()-t0:.1f}s)", flush=True)
        save_now()

    out["paired_wbk_v0.5_vs_surprisal"] = paired_summary(mode_hits["wbk_v0.5"], mode_hits["surprisal_only"], seed)
    out["paired_wbk_v1.0_vs_surprisal"] = paired_summary(mode_hits["wbk_v1.0"], mode_hits["surprisal_only"], seed)
    out["paired_wbk_v0.5_vs_shuf"] = paired_summary(mode_hits["wbk_v0.5"], mode_hits["shuf_wbk_v0.5"], seed)
    print(
        f"  -> Paired WBK(v=0.5) - Surp: {out['paired_wbk_v0.5_vs_surprisal']['diff_pts']:+.2f} pts "
        f"(p={out['paired_wbk_v0.5_vs_surprisal']['p_mcnemar']:.4f}) | "
        f"WBK(v=0.5) - Shuf: {out['paired_wbk_v0.5_vs_shuf']['diff_pts']:+.2f} pts "
        f"(p={out['paired_wbk_v0.5_vs_shuf']['p_mcnemar']:.4f})",
        flush=True,
    )
    save_now()
    recv.close()
    empty_device_cache(dev)
    return out


def apply_pure_procrustes(feats: List[torch.Tensor], r_list: List[Dict], dev: torch.device) -> List[torch.Tensor]:
    """Map source (L_src, K, D) -> anchor (24, K, D) via pure orthogonal rotations R_l."""
    r_gpu = [(item["l_src"], item["R"].to(dev, dtype=torch.float32)) for item in r_list]
    mapped = []
    for f in feats:
        f_gpu = f.to(dev, dtype=torch.float32)
        per_l = [torch.matmul(f_gpu[l_src], R).to(torch.bfloat16).cpu() for l_src, R in r_gpu]
        mapped.append(torch.stack(per_l, dim=0))
    return mapped


@torch.inference_mode()
def run_procrustes_wbk_stripped(
    ckpt: str,
    k_slots: int = 64,
    m_tokens: int = 16,
    n_align: int = 3200,
    seed: int = 42,
    out_json: str = "results/kv_wbk_procrustes_mbpp_stripped_k64.json",
) -> Dict:
    print(f"\n=== Cross-Family Procrustes Words-Before-KV on MBPP-8 Stripped (n=257, K={k_slots}, M={m_tokens}) ===", flush=True)
    _, _, test8 = prepare_mbpp_splits(seed=seed)
    items = [
        {"files": [strip_identifiers(c) for c in it["files"]], "prompt": it["prompt"], "ans_idx": it["ans_idx"]}
        for it in test8
    ]
    uniq = list(dict.fromkeys(c for it in items for c in it["files"]))
    c2i = {c: i for i, c in enumerate(uniq)}

    # Unlabeled alignment texts (exact same corpus as run_procrustes_platos_key.py)
    pairs, _ = build_pretrain_corpus(n_code=n_align // 2 + 200, n_wiki=n_align // 2 + 200, seed=seed)
    align_texts = [p[0] for p in pairs[: n_align + 200]]
    tr_texts, va_texts = align_texts[:n_align], align_texts[n_align : n_align + 200]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Extract anchor (SmolLM2) alignment features + eval features/surprisal
    print("Extracting SmolLM2 anchor features...", flush=True)
    smol = LLMWrapper("smollm")
    smol_tr = extract_all_layer_pooled(smol, tr_texts, k_slots=k_slots, batch_size=32)
    smol_va = extract_all_layer_pooled(smol, va_texts, k_slots=k_slots, batch_size=32)
    smol_eval_f, smol_eval_ws = extract_pooled_and_surprisal(smol, uniq, k_slots=k_slots, batch_size=24)
    n_src_layers, d_src = smol.model.config.num_hidden_layers, smol.hidden_size
    smol.close()
    empty_device_cache(dev)

    family_specs = [
        ("tinyllama", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
        ("olmo2", "allenai/OLMo-2-0425-1B-Instruct"),
    ]
    fam_eval_mapped: Dict[str, List[torch.Tensor]] = {"smollm": smol_eval_f}
    fam_eval_ws: Dict[str, List] = {"smollm": smol_eval_ws}
    fam_cos: Dict[str, float] = {}

    for fname, model_id in family_specs:
        print(f"Fitting closed-form Pure Procrustes for {fname} ({model_id})...", flush=True)
        w = LLMWrapper(model_id)
        f_tr = extract_all_layer_pooled(w, tr_texts, k_slots=k_slots, batch_size=32)
        f_va = extract_all_layer_pooled(w, va_texts, k_slots=k_slots, batch_size=32)
        f_ev, ws_ev = extract_pooled_and_surprisal(w, uniq, k_slots=k_slots, batch_size=24)
        w.close()
        empty_device_cache(dev)

        maps, cos_d = fit_layerwise_closed_form(f_tr, smol_tr, f_va, smol_va, dev)
        fam_cos[fname] = round(float(cos_d["procrustes_pure_val_cos"]), 4)
        print(f"  [{fname}] Pure Procrustes val_cos={fam_cos[fname]:.4f}", flush=True)
        fam_eval_mapped[fname] = apply_pure_procrustes(f_ev, maps["procrustes_pure"], dev)
        fam_eval_ws[fname] = ws_ev
        del f_tr, f_va, f_ev, maps
        empty_device_cache(dev)

    del smol_tr, smol_va
    empty_device_cache(dev)

    # 2. Translate all families through frozen SmolLM2 K=64 translator -> frozen Qwen2.5
    recv = LLMWrapper("qwen")
    dt = recv.dtype
    translator = load_translator(ckpt, n_src_layers, d_src, recv)

    fam_kvs: Dict[str, List] = {}
    for fname, feats in fam_eval_mapped.items():
        kvs = []
        for s in range(0, len(feats), 24):
            sub = torch.stack(feats[s : s + 24], dim=0).to(recv.device)
            ks, vs = translator(sub)
            for b in range(sub.shape[0]):
                kvs.append(([k[b : b + 1].to(dt).cpu() for k in ks], [v[b : b + 1].to(dt).cpu() for v in vs]))
        fam_kvs[fname] = kvs

    out: Dict = {
        "n_eval": len(items),
        "k_slots": k_slots,
        "m_tokens": m_tokens,
        "procrustes_val_cos": fam_cos,
        "families": {},
    }

    for fname in ["smollm", "tinyllama", "olmo2"]:
        kvs = fam_kvs[fname]
        ws = fam_eval_ws[fname]
        hits_map: Dict[str, List[float]] = {k: [] for k in ["pure_kv", "surprisal_only", "shuf_wbk_v0.5", "wbk_v0.5"]}
        rng_s = random.Random(seed + 999)

        for it in items:
            idxs = [c2i[c] for c in it["files"]]
            shuf = idxs[:]
            rng_s.shuffle(shuf)
            copied = [select_top_m_words(ws[i], m_tokens) for i in idxs]
            q_ids = recv.tokenizer.encode("\nTask description: " + it["prompt"], add_special_tokens=False)[:48]

            n_kv = score_candidates_ex(recv, kvs, idxs, [""] * 8, q_ids, 3, use_kv=True)
            n_sp = score_candidates_ex(recv, kvs, idxs, copied, q_ids, 3, use_kv=False)
            n_sh = score_candidates_ex(recv, kvs, shuf, copied, q_ids, 3, use_kv=True, v_scale=0.5, words_before_kv=True)
            n_hy = score_candidates_ex(recv, kvs, idxs, copied, q_ids, 3, use_kv=True, v_scale=0.5, words_before_kv=True)

            for key, arr in [("pure_kv", n_kv), ("surprisal_only", n_sp), ("shuf_wbk_v0.5", n_sh), ("wbk_v0.5", n_hy)]:
                hits_map[key].append(1.0 if int(np.argmin(arr)) == it["ans_idx"] else 0.0)

        fres = {k: stat_dict(v, seed) for k, v in hits_map.items()}
        fres["paired_wbk_vs_surprisal"] = paired_summary(hits_map["wbk_v0.5"], hits_map["surprisal_only"], seed)
        fres["paired_wbk_vs_pure_kv"] = paired_summary(hits_map["wbk_v0.5"], hits_map["pure_kv"], seed)
        out["families"][fname] = fres
        print(
            f"  [{fname:10s}] PureKV={fres['pure_kv']['pct']:5.2f}% | Surp={fres['surprisal_only']['pct']:5.2f}% | "
            f"ShufWBK={fres['shuf_wbk_v0.5']['pct']:5.2f}% | WBK(v=0.5)={fres['wbk_v0.5']['pct']:5.2f}% "
            f"(vs Surp: {fres['paired_wbk_vs_surprisal']['diff_pts']:+.2f} pts, p={fres['paired_wbk_vs_surprisal']['p_mcnemar']:.4f})",
            flush=True,
        )

    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved Procrustes WBK results to {out_json}", flush=True)
    recv.close()
    empty_device_cache(dev)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, required=True, choices=["procrustes_stripped", "mbpp_gen", "all"])
    ap.add_argument("--ckpt", type=str, default="checkpoints/kv_pretrained_k64.pt")
    ap.add_argument("--k-slots", type=int, default=64)
    ap.add_argument("--m-tokens", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.task in ("procrustes_stripped", "all"):
        run_procrustes_wbk_stripped(args.ckpt, k_slots=args.k_slots, m_tokens=args.m_tokens, seed=args.seed)
    if args.task in ("mbpp_gen", "all"):
        run_full_mbpp_gen(args.ckpt, k_slots=args.k_slots, m_tokens=args.m_tokens, seed=args.seed)


if __name__ == "__main__":
    main()
