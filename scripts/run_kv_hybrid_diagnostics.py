"""Truth-Serum Diagnostics for Zero-Training Hybrid KV-Cache + Surprisal Tokens.

Answers the core scientific questions on HotpotQA-10Doc (n=200) and MBPP-8 Stripped (n=257):
  1. Paired statistical significance (paired bootstrap 95% CI + exact two-sided McNemar p-value)
     and Oracle Union (KV-correct U Surprisal-correct) + disagreement matrix.
  2. Late Fusion: z-scored combination z(NLL_words) + w * z(NLL_kv), both sweep & 2-fold CV.
     Tests whether KV carries complementary ranking signal without early-fusion interference.
  3. Early-Fusion Calibration (zero training):
     - KV V-scaling (alpha in {0.25, 0.5, 0.75})
     - Ordering swap: Copied Words BEFORE K=64 KV cache (with exact global RoPE)
  4. Selection & Budget-Matched Controls:
     - Surprisal-Only at M in {8, 16, 24, 64} (M=64 matches K=64 slot budget)
     - Random-M, Lead-M, and TF-IDF-M (zero-LLM lexical baseline) at M in {8, 16, 24}
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_kv_hybrid_surprisal import (
    WORD_RE,
    empty_device_cache,
    extract_pooled_and_surprisal,
    load_translator,
    select_top_m_words,
    stat_dict,
)
from scripts.run_kv_pretrain_mbpp import build_rope_combined_cache
from scripts.run_mbpp_hotpot_swarm import prepare_mbpp_splits
from scripts.run_mbpp_stripped_swarm import strip_identifiers
from src.eval_utils import paired_bootstrap_diff
from src.models import LLMWrapper


def exact_mcnemar_p(a: Sequence[float], b: Sequence[float]) -> Tuple[float, int, int, int, int]:
    """Exact two-sided binomial McNemar test on binary correctness vectors a, b.
    Returns (p_value, both_ok, only_a, only_b, both_wrong)."""
    both_ok = sum(1 for x, y in zip(a, b) if x >= 0.5 and y >= 0.5)
    only_a = sum(1 for x, y in zip(a, b) if x >= 0.5 and y < 0.5)
    only_b = sum(1 for x, y in zip(a, b) if x < 0.5 and y >= 0.5)
    both_wrong = sum(1 for x, y in zip(a, b) if x < 0.5 and y < 0.5)
    n = only_a + only_b
    if n == 0:
        return 1.0, both_ok, only_a, only_b, both_wrong
    k = min(only_a, only_b)
    # Two-sided exact binomial p-value: 2 * sum_{i=0..k} C(n, i) * 0.5^n
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, p), both_ok, only_a, only_b, both_wrong


def paired_summary(a: Sequence[float], b: Sequence[float], seed: int = 42) -> Dict:
    diff, lo, hi = paired_bootstrap_diff(list(a), list(b), seed=seed)
    p_mcn, both_ok, only_a, only_b, both_wrong = exact_mcnemar_p(a, b)
    n = len(a)
    oracle_union = (both_ok + only_a + only_b) / max(1, n)
    return {
        "diff_pts": round(100.0 * diff, 2),
        "ci95_pts": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        "p_mcnemar": round(p_mcn, 5),
        "oracle_union_pct": round(100.0 * oracle_union, 2),
        "counts": {"both_ok": both_ok, "only_a": only_a, "only_b": only_b, "both_wrong": both_wrong},
    }


def build_idf_map(docs: List[str]) -> Dict[str, float]:
    df: Counter = Counter()
    n = len(docs)
    for d in docs:
        toks = set(w.lower() for w in WORD_RE.findall(d))
        for t in toks:
            df[t] += 1
    return {t: math.log((n + 1.0) / (c + 1.0)) + 1.0 for t, c in df.items()}


def select_tfidf_words(doc: str, idf: Dict[str, float], m_tokens: int) -> str:
    words = WORD_RE.findall(doc)
    if len(words) <= m_tokens:
        return " ".join(words)
    tf = Counter(w.lower() for w in words)
    scored = [(i, tf[w.lower()] * idf.get(w.lower(), 1.0), w) for i, w in enumerate(words)]
    top = sorted(scored, key=lambda x: x[1], reverse=True)[:m_tokens]
    top.sort(key=lambda x: x[0])
    return " ".join(w for _, _, w in top)


def select_lead_words(doc: str, m_tokens: int) -> str:
    return " ".join(WORD_RE.findall(doc)[:m_tokens])


def select_random_words(doc: str, m_tokens: int, seed: int) -> str:
    words = WORD_RE.findall(doc)
    if len(words) <= m_tokens:
        return " ".join(words)
    rng = random.Random(seed)
    idxs = sorted(rng.sample(range(len(words)), m_tokens))
    return " ".join(words[i] for i in idxs)


@torch.inference_mode()
def score_candidates_ex(
    recv: LLMWrapper,
    kvs: List[Tuple[List[torch.Tensor], List[torch.Tensor]]],
    cand_idxs: Sequence[int],
    copied_texts: Sequence[str],
    query_ids: List[int],
    skip_query_prefix: int,
    use_kv: bool = True,
    v_scale: float = 1.0,
    words_before_kv: bool = False,
) -> np.ndarray:
    """Flexible candidate scorer supporting Pure KV, Surprisal-Only, V-scaled Hybrid, and Words-Before-KV."""
    dev, dt = recv.device, recv.dtype
    cfg_q = recv.model.config
    n_cand = len(cand_idxs)
    pad_id = recv.tokenizer.pad_token_id if recv.tokenizer.pad_token_id is not None else recv.tokenizer.eos_token_id
    q_len = len(query_ids)

    if use_kv and words_before_kv:
        # 1. Encode copied words and build Qwen's real KV cache at pos 0..P_max-1
        c_seqs = [
            recv.tokenizer.encode("Key terms: " + txt + "\n", add_special_tokens=False)[:96] if txt else [pad_id]
            for txt in copied_texts
        ]
        p_max = max(len(s) for s in c_seqs)
        c_inp = torch.full((n_cand, p_max), pad_id, dtype=torch.long, device=dev)
        c_mask = torch.zeros((n_cand, p_max), dtype=torch.long, device=dev)
        for j, s in enumerate(c_seqs):
            c_inp[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            c_mask[j, : len(s)] = 1 if copied_texts[j] else 0
        c_out = recv.model(input_ids=c_inp, attention_mask=c_mask, use_cache=True)
        pkv_txt = c_out.past_key_values
        ks_txt = [pkv_txt.layers[l].keys.detach() for l in range(cfg_q.num_hidden_layers)]
        vs_txt = [pkv_txt.layers[l].values.detach() for l in range(cfg_q.num_hidden_layers)]

        # 2. Concatenate [real text KV (pos 0..p_max-1), translated KV (RoPE pos p_max..p_max+K-1)]
        ks_kv = [torch.cat([kvs[i][0][l].to(dev) for i in cand_idxs], dim=0) for l in range(cfg_q.num_hidden_layers)]
        vs_kv = [
            torch.cat([kvs[i][1][l].to(dev) for i in cand_idxs], dim=0) * v_scale
            for l in range(cfg_q.num_hidden_layers)
        ]
        cache, total_prefix = build_rope_combined_cache(
            recv, [(ks_txt, vs_txt, False), (ks_kv, vs_kv, True)], dt
        )
        k_len = total_prefix - p_max

        # 3. Score query at pos total_prefix .. total_prefix + q_len - 1
        q_t = torch.tensor([query_ids], dtype=torch.long, device=dev).expand(n_cand, -1)
        full_mask = torch.cat(
            [c_mask, torch.ones((n_cand, k_len + q_len), dtype=torch.long, device=dev)], dim=1
        )
        pos = torch.arange(total_prefix, total_prefix + q_len, device=dev).unsqueeze(0).expand(n_cand, -1)
        out = recv.model(
            input_ids=q_t,
            attention_mask=full_mask,
            past_key_values=cache,
            position_ids=pos,
            use_cache=False,
        )
        lg = out.logits[:, skip_query_prefix : q_len - 1, :].float()
        tgt = q_t[:, skip_query_prefix + 1 : q_len]
        nlls = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view(n_cand, -1).mean(dim=1)
        return nlls.cpu().numpy()

    # Standard path: [optional KV at 0..K-1] + [optional copied words] + [query]
    seqs: List[List[int]] = []
    p_lens: List[int] = []
    for txt in copied_texts:
        c_ids = recv.tokenizer.encode("\nKey terms: " + txt, add_special_tokens=False)[:160] if txt else []
        p_lens.append(len(c_ids))
        seqs.append(c_ids + query_ids)

    max_l = max(len(s) for s in seqs)
    inp = torch.full((n_cand, max_l), pad_id, dtype=torch.long, device=dev)
    tok_mask = torch.zeros((n_cand, max_l), dtype=torch.long, device=dev)
    for j, s in enumerate(seqs):
        inp[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        tok_mask[j, : len(s)] = 1

    if use_kv:
        ks_n = [torch.cat([kvs[i][0][l].to(dev) for i in cand_idxs], dim=0) for l in range(cfg_q.num_hidden_layers)]
        vs_n = [
            torch.cat([kvs[i][1][l].to(dev) for i in cand_idxs], dim=0) * v_scale
            for l in range(cfg_q.num_hidden_layers)
        ]
        cache, c_len = build_rope_combined_cache(recv, [(ks_n, vs_n, True)], dt)
        full_mask = torch.cat([torch.ones((n_cand, c_len), dtype=torch.long, device=dev), tok_mask], dim=1)
        pos = torch.arange(c_len, c_len + max_l, device=dev).unsqueeze(0).expand(n_cand, -1)
        out = recv.model(
            input_ids=inp,
            attention_mask=full_mask,
            past_key_values=cache,
            position_ids=pos,
            use_cache=False,
        )
    else:
        out = recv.model(input_ids=inp, attention_mask=tok_mask, use_cache=False)

    nlls = []
    for j, p in enumerate(p_lens):
        lg = out.logits[j, p + skip_query_prefix : p + q_len - 1, :].float()
        tgt = inp[j, p + skip_query_prefix + 1 : p + q_len]
        nlls.append(float(F.cross_entropy(lg, tgt).item()))
    return np.array(nlls, dtype=np.float64)


def zscore(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s if s > 1e-8 else 1.0)


def eval_late_fusion(
    kv_nlls: List[np.ndarray],
    txt_nlls: List[np.ndarray],
    is_gold_fn,
    weights: Sequence[float] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0),
    seed: int = 42,
) -> Dict:
    """Sweep z-scored late fusion + 2-fold cross-validated weight selection."""
    n = len(kv_nlls)
    per_w_hits: Dict[float, List[float]] = {}
    sweep = {}
    for w in weights:
        hits = []
        for i in range(n):
            comb = zscore(txt_nlls[i]) + w * zscore(kv_nlls[i])
            order = np.argsort(comb).tolist()
            hits.append(is_gold_fn(i, order))
        per_w_hits[w] = hits
        sweep[str(w)] = stat_dict(hits, seed)

    # 2-fold CV: tune w on fold A, eval on fold B, and vice versa
    mid = n // 2
    best_w_0 = max(weights, key=lambda w: float(np.mean(per_w_hits[w][:mid])))
    best_w_1 = max(weights, key=lambda w: float(np.mean(per_w_hits[w][mid:])))
    cv_hits = per_w_hits[best_w_1][:mid] + per_w_hits[best_w_0][mid:]
    return {
        "sweep": sweep,
        "cv_2fold": stat_dict(cv_hits, seed),
        "cv_weights": [best_w_1, best_w_0],
        "cv_hits": cv_hits,
    }


@torch.inference_mode()
def run_benchmark_diagnostics(
    bench_name: str,
    sender: LLMWrapper,
    recv: LLMWrapper,
    translator,
    items: List[Dict],
    uniq_docs: List[str],
    doc_to_idx: Dict[str, int],
    get_cand_docs,
    get_query_ids,
    is_gold_hit1,
    skip_query_prefix: int,
    k_slots: int,
    seed: int = 42,
) -> Dict:
    print(f"\n================ {bench_name} (n={len(items)}, K={k_slots}) ================", flush=True)
    feats, wscores = extract_pooled_and_surprisal(sender, uniq_docs, k_slots=k_slots, batch_size=24)
    idf = build_idf_map(uniq_docs)

    dev, dt = recv.device, recv.dtype
    kvs = []
    for s in range(0, len(feats), 24):
        sub = torch.stack(feats[s : s + 24], dim=0).to(dev)
        ks, vs = translator(sub)
        for b in range(sub.shape[0]):
            kvs.append(([k[b : b + 1].to(dt).cpu() for k in ks], [v[b : b + 1].to(dt).cpu() for v in vs]))

    def run_pass(label: str, text_fn, use_kv: bool, v_scale: float = 1.0, words_before_kv: bool = False):
        nll_list, hits = [], []
        for idx_it, it in enumerate(items):
            c_docs = get_cand_docs(it)
            c_idxs = [doc_to_idx[d] for d in c_docs]
            copied = [text_fn(i, d) for i, d in zip(c_idxs, c_docs)]
            q_ids = get_query_ids(it)
            nlls = score_candidates_ex(
                recv,
                kvs,
                c_idxs,
                copied,
                q_ids,
                skip_query_prefix=skip_query_prefix,
                use_kv=use_kv,
                v_scale=v_scale,
                words_before_kv=words_before_kv,
            )
            order = np.argsort(nlls).tolist()
            nll_list.append(nlls)
            hits.append(is_gold_hit1(idx_it, order))
        st = stat_dict(hits, seed)
        print(f"  [{label:30s}] {st['pct']:5.2f}% {st['ci95']}", flush=True)
        return nll_list, hits, st

    out: Dict = {"n_eval": len(items)}

    # 1. Pure KV
    kv_nlls, kv_hits, out["pure_kv"] = run_pass("Pure KV (M=0)", lambda i, d: "", use_kv=True)

    # 2. Surprisal-Only & Hybrid at M=8, 16, 24 + budget-matched M=64
    out["surprisal_vs_hybrid"] = {}
    for m in [8, 16, 24]:
        s_nlls, s_hits, s_st = run_pass(f"Surprisal-Only (M={m})", lambda i, d, m=m: select_top_m_words(wscores[i], m), use_kv=False)
        h_nlls, h_hits, h_st = run_pass(f"Hybrid KV + M={m} (v=1.0)", lambda i, d, m=m: select_top_m_words(wscores[i], m), use_kv=True, v_scale=1.0)
        lf = eval_late_fusion(kv_nlls, s_nlls, is_gold_hit1, seed=seed)
        lf_cv_hits = lf.pop("cv_hits")

        p_hyb_vs_surp = paired_summary(h_hits, s_hits, seed)
        p_hyb_vs_kv = paired_summary(h_hits, kv_hits, seed)
        p_kv_vs_surp = paired_summary(kv_hits, s_hits, seed)
        p_lf_vs_surp = paired_summary(lf_cv_hits, s_hits, seed)

        print(
            f"    -> M={m} Paired Hybrid-Surp: {p_hyb_vs_surp['diff_pts']:+.2f} pts (p={p_hyb_vs_surp['p_mcnemar']:.4f}) | "
            f"Oracle Union(KV U Surp)={p_kv_vs_surp['oracle_union_pct']:.2f}% | "
            f"LateFusion(2-fold CV)={lf['cv_2fold']['pct']:.2f}% ({p_lf_vs_surp['diff_pts']:+.2f} pts, p={p_lf_vs_surp['p_mcnemar']:.4f})",
            flush=True,
        )
        out["surprisal_vs_hybrid"][f"m{m}"] = {
            "surprisal_only": s_st,
            "hybrid_v1": h_st,
            "paired_hybrid_vs_surprisal": p_hyb_vs_surp,
            "paired_hybrid_vs_kv": p_hyb_vs_kv,
            "kv_vs_surprisal_union": p_kv_vs_surp,
            "late_fusion": lf,
            "paired_late_fusion_vs_surprisal": p_lf_vs_surp,
        }

    # Budget-matched Surprisal-Only (M=64)
    _, s64_hits, out["surprisal_only_m64"] = run_pass(
        "Surprisal-Only (M=64 budget)", lambda i, d: select_top_m_words(wscores[i], 64), use_kv=False
    )
    out["paired_m64_vs_pure_kv"] = paired_summary(s64_hits, kv_hits, seed)

    # 3. Selection baselines (TF-IDF, Lead, Random) at M=8, 16, 24
    out["selection_baselines"] = {}
    for m in [8, 16, 24]:
        _, _, tf_st = run_pass(f"TF-IDF-Only (M={m})", lambda i, d, m=m: select_tfidf_words(d, idf, m), use_kv=False)
        _, _, ld_st = run_pass(f"Lead-Only (M={m})", lambda i, d, m=m: select_lead_words(d, m), use_kv=False)
        _, _, rd_st = run_pass(f"Random-Only (M={m})", lambda i, d, m=m: select_random_words(d, m, seed + i), use_kv=False)
        out["selection_baselines"][f"m{m}"] = {"tfidf": tf_st, "lead": ld_st, "random": rd_st}

    # 4. Early-fusion KV calibration at M=16 (V-scaling + Words-Before-KV)
    out["kv_calibration_m16"] = {}
    for alpha in [0.25, 0.5, 0.75]:
        _, _, st_a = run_pass(
            f"Hybrid M=16 (v_scale={alpha})",
            lambda i, d: select_top_m_words(wscores[i], 16),
            use_kv=True,
            v_scale=alpha,
        )
        out["kv_calibration_m16"][f"v_scale_{alpha}"] = st_a

    _, _, st_wbk = run_pass(
        "Hybrid M=16 (Words-Before-KV)",
        lambda i, d: select_top_m_words(wscores[i], 16),
        use_kv=True,
        v_scale=1.0,
        words_before_kv=True,
    )
    out["kv_calibration_m16"]["words_before_kv_v1.0"] = st_wbk
    _, _, st_wbk_half = run_pass(
        "Hybrid M=16 (Words-Before-KV v=0.5)",
        lambda i, d: select_top_m_words(wscores[i], 16),
        use_kv=True,
        v_scale=0.5,
        words_before_kv=True,
    )
    out["kv_calibration_m16"]["words_before_kv_v0.5"] = st_wbk_half

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Truth-serum diagnostics for Hybrid KV + Surprisal")
    ap.add_argument("--ckpt", type=str, default="checkpoints/kv_pretrained_k64.pt")
    ap.add_argument("--k-slots", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=str, default="results/kv_hybrid_diagnostics_k64.json")
    args = ap.parse_args()

    sender = LLMWrapper("smollm")
    recv = LLMWrapper("qwen")
    translator = load_translator(
        args.ckpt,
        n_src_layers=sender.model.config.num_hidden_layers,
        d_src=sender.hidden_size,
        recv=recv,
    )

    results = {"ckpt": args.ckpt, "k_slots": args.k_slots, "seed": args.seed}

    # --- 1. HotpotQA-10Doc (n=200) ---
    rng = random.Random(args.seed)
    va_ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation[:2500]")
    hp_items = []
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
        hp_items.append({"docs": [d[0] for d in docs], "is_gold": [d[1] for d in docs], "question": r["question"].strip()})
        if len(hp_items) >= 200:
            break
    hp_uniq = list(dict.fromkeys(d for it in hp_items for d in it["docs"]))
    hp_d2i = {d: i for i, d in enumerate(hp_uniq)}

    results["hotpot10"] = run_benchmark_diagnostics(
        "HotpotQA-10Doc",
        sender,
        recv,
        translator,
        items=hp_items,
        uniq_docs=hp_uniq,
        doc_to_idx=hp_d2i,
        get_cand_docs=lambda it: it["docs"],
        get_query_ids=lambda it: recv.tokenizer.encode("\nQuestion: " + it["question"], add_special_tokens=False)[:48],
        is_gold_hit1=lambda i, order: 1.0 if hp_items[i]["is_gold"][order[0]] else 0.0,
        skip_query_prefix=2,
        k_slots=args.k_slots,
        seed=args.seed,
    )

    # --- 2. MBPP-8 Stripped (n=257) ---
    _, _, test8 = prepare_mbpp_splits(seed=args.seed)
    mb_items = [
        {"files": [strip_identifiers(c) for c in it["files"]], "prompt": it["prompt"], "ans_idx": it["ans_idx"]}
        for it in test8
    ]
    mb_uniq = list(dict.fromkeys(c for it in mb_items for c in it["files"]))
    mb_c2i = {c: i for i, c in enumerate(mb_uniq)}

    results["mbpp_stripped"] = run_benchmark_diagnostics(
        "MBPP-8 Stripped",
        sender,
        recv,
        translator,
        items=mb_items,
        uniq_docs=mb_uniq,
        doc_to_idx=mb_c2i,
        get_cand_docs=lambda it: it["files"],
        get_query_ids=lambda it: recv.tokenizer.encode("\nTask description: " + it["prompt"], add_special_tokens=False)[:48],
        is_gold_hit1=lambda i, order: 1.0 if order[0] == mb_items[i]["ans_idx"] else 0.0,
        skip_query_prefix=3,
        k_slots=args.k_slots,
        seed=args.seed,
    )

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved diagnostics to {args.out_json}", flush=True)

    sender.close()
    recv.close()
    empty_device_cache(recv.device)


if __name__ == "__main__":
    main()
