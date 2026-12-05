"""Zero-Training Hybrid Neuralese: RoPE KV-Cache + Single-Pass Top-M Surprisal Tokens.

Tests whether combining frozen cross-family RoPE KV-cache neuralese (for semantic gist)
with M exact words copied directly from the worker's document by word-level self-surprisal
(-log P(word | prefix), computed in the EXACT SAME single worker forward pass — zero
autoregressive decoding, zero extra training) outperforms both pure KV neuralese and
copied-tokens-only on:
  1. HotpotQA-10Doc retrieval (n=200, Hit@1 & Recall@2)
  2. MBPP free-form stripped code generation (n=100, pass@1)
  3. MBPP-8 identifier-stripped retrieval (n=257, accuracy)

Includes matched ablations at every M:
  - Pure KV (M=0)
  - Surprisal-Only (no KV cache)
  - Shuffled-KV + Surprisal (verifies KV cache adds genuine signal on top of copied words)
  - Hybrid KV + Surprisal
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_kv_cache_mbpp import CrossFamilyKVTranslator
from scripts.run_kv_generative_eval import (
    clean_generated_body,
    greedy_generate_from_kv,
    greedy_generate_from_text,
    load_mbpp_gen_problems,
    run_unit_tests,
)
from scripts.run_kv_pretrain_mbpp import build_rope_combined_cache
from scripts.run_mbpp_hotpot_swarm import prepare_mbpp_splits
from scripts.run_mbpp_stripped_swarm import strip_identifiers
from src.eval_utils import bootstrap_ci
from src.models import LLMWrapper

WORD_RE = re.compile(r"\S+")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def empty_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


@torch.inference_mode()
def extract_pooled_and_surprisal(
    sender: LLMWrapper,
    texts: List[str],
    k_slots: int = 64,
    max_len: int = 256,
    batch_size: int = 24,
    prefix: str = "Code:\n",
) -> Tuple[List[torch.Tensor], List[List[Tuple[int, float, str]]]]:
    """Single worker forward pass -> (pooled all-layer hidden states, per-word surprisals).

    Returns:
      feats: list of (L_src, K, D_src) bfloat16 CPU tensors (identical to extract_all_layer_pooled).
      word_scores: list of [(word_idx, surprisal_nats, word_str), ...] in original document order,
        where surprisal_nats = sum_{t in word} -log P(x_t | x_<t) (exact chain-rule word surprisal).
    """
    feats: List[torch.Tensor] = []
    word_scores: List[List[Tuple[int, float, str]]] = []

    orig_side = sender.tokenizer.padding_side
    sender.tokenizer.padding_side = "right"
    if sender.tokenizer.pad_token_id is None:
        sender.tokenizer.pad_token_id = sender.tokenizer.eos_token_id

    prefix_len = len(prefix)

    try:
        for s in range(0, len(texts), batch_size):
            batch_raw = texts[s : s + batch_size]
            batch_full = [prefix + t for t in batch_raw]
            enc = sender.tokenizer(
                batch_full,
                return_tensors="pt",
                return_offsets_mapping=True,
                padding=True,
                truncation=True,
                max_length=max_len,
            )
            offsets_batch = enc.pop("offset_mapping").tolist()
            enc = {k: v.to(sender.device) for k, v in enc.items()}

            out = sender.model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                output_hidden_states=True,
                use_cache=False,
            )

            # Exact token-level NLL: nll[i, t] = -log P(x_{t+1} | x_{<=t}) for token position t+1
            logits_shift = out.logits[:, :-1, :].float()
            targets_shift = enc["input_ids"][:, 1:]
            tok_nll = F.cross_entropy(
                logits_shift.reshape(-1, logits_shift.shape[-1]),
                targets_shift.reshape(-1),
                reduction="none",
            ).view(len(batch_raw), -1).cpu().numpy()

            n_layers = len(out.hidden_states) - 1
            for i, raw_text in enumerate(batch_raw):
                L = int(enc["attention_mask"][i].sum().item())

                # 1. Pooled all-layer hidden states for KV translator
                per_l = []
                for l in range(1, n_layers + 1):
                    h = out.hidden_states[l][i, :L, :].float().transpose(0, 1).unsqueeze(0)
                    hp = F.adaptive_avg_pool1d(h, k_slots).squeeze(0).transpose(0, 1)
                    per_l.append(hp.to(torch.bfloat16).cpu())
                feats.append(torch.stack(per_l, dim=0))

                # 2. Aggregate exact token surprisals into original whitespace-delimited words
                offs = offsets_batch[i][:L]
                # Map each token t (for t >= 1) to its character span in batch_full[i]
                w_list: List[Tuple[int, float, str]] = []
                tok_ptr = 1
                for w_idx, m in enumerate(WORD_RE.finditer(raw_text)):
                    w_start = prefix_len + m.start()
                    w_end = prefix_len + m.end()
                    # Advance tok_ptr past tokens ending at or before w_start
                    while tok_ptr < L and (offs[tok_ptr][1] <= w_start or offs[tok_ptr][1] == offs[tok_ptr][0]):
                        tok_ptr += 1
                    score = 0.0
                    j = tok_ptr
                    matched = False
                    while j < L and offs[j][0] < w_end:
                        if offs[j][1] > offs[j][0] and offs[j][1] > w_start:
                            score += float(tok_nll[i, j - 1])
                            matched = True
                        j += 1
                    if matched:
                        w_list.append((w_idx, score, m.group(0)))
                word_scores.append(w_list)
    finally:
        sender.tokenizer.padding_side = orig_side

    return feats, word_scores


def select_top_m_words(word_scores: List[Tuple[int, float, str]], m_tokens: int) -> str:
    """Pick top-M highest-surprisal words and return them in original document order."""
    if m_tokens <= 0 or not word_scores:
        return ""
    if len(word_scores) <= m_tokens:
        return " ".join(w for _, _, w in word_scores)
    top = sorted(word_scores, key=lambda x: x[1], reverse=True)[:m_tokens]
    top.sort(key=lambda x: x[0])  # preserve original document order
    return " ".join(w for _, _, w in top)


def load_translator(
    ckpt_path: str,
    n_src_layers: int,
    d_src: int,
    recv: LLMWrapper,
) -> CrossFamilyKVTranslator:
    cfg_q = recv.model.config
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    translator = CrossFamilyKVTranslator(
        n_src_layers=n_src_layers,
        d_src=d_src,
        n_dst_layers=cfg_q.num_hidden_layers,
        n_kv_heads=cfg_q.num_key_value_heads,
        head_dim=cfg_q.hidden_size // cfg_q.num_attention_heads,
        bottleneck=256,
    ).to(recv.device)
    translator.load_state_dict(ck["translator"])
    translator.eval()
    return translator


@torch.inference_mode()
def score_candidates_hybrid(
    recv: LLMWrapper,
    kvs: List[Tuple[List[torch.Tensor], List[torch.Tensor]]],
    cand_idxs: Sequence[int],
    copied_texts: Sequence[str],
    query_ids: List[int],
    skip_query_prefix: int,
    use_kv: bool = True,
) -> List[float]:
    """Score N candidates via NLL(query | [optional KV cache] + [optional copied tokens])."""
    dev, dt = recv.device, recv.dtype
    cfg_q = recv.model.config
    n_cand = len(cand_idxs)
    pad_id = recv.tokenizer.pad_token_id if recv.tokenizer.pad_token_id is not None else recv.tokenizer.eos_token_id

    seqs: List[List[int]] = []
    p_lens: List[int] = []
    for txt in copied_texts:
        c_ids = recv.tokenizer.encode("\nKey terms: " + txt, add_special_tokens=False)[:96] if txt else []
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
        vs_n = [torch.cat([kvs[i][1][l].to(dev) for i in cand_idxs], dim=0) for l in range(cfg_q.num_hidden_layers)]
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

    nlls: List[float] = []
    q_len = len(query_ids)
    for j, p in enumerate(p_lens):
        lg = out.logits[j, p + skip_query_prefix : p + q_len - 1, :].float()
        tgt = inp[j, p + skip_query_prefix + 1 : p + q_len]
        nlls.append(float(F.cross_entropy(lg, tgt).item()))
    return nlls


def stat_dict(arr: List[float], seed: int = 42) -> Dict:
    m, lo, hi = bootstrap_ci(arr, seed=seed)
    return {"pct": round(100.0 * m, 2), "ci95": [round(100.0 * lo, 2), round(100.0 * hi, 2)]}


@torch.inference_mode()
def run_hotpot10_eval(
    sender: LLMWrapper,
    recv: LLMWrapper,
    translator: CrossFamilyKVTranslator,
    k_slots: int,
    m_values: List[int],
    n_eval: int = 200,
    seed: int = 42,
) -> Dict:
    print(f"\n=== HotpotQA-10Doc Hybrid Eval (n={n_eval}, K={k_slots}, M={m_values}) ===", flush=True)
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
        items.append({"docs": [d[0] for d in docs], "is_gold": [d[1] for d in docs], "question": r["question"].strip()})
        if len(items) >= n_eval:
            break

    uniq = list(dict.fromkeys(d for it in items for d in it["docs"]))
    d2i = {d: i for i, d in enumerate(uniq)}
    print(f"Extracting single-pass KV features + surprisal for {len(uniq)} unique docs...", flush=True)
    feats, wscores = extract_pooled_and_surprisal(sender, uniq, k_slots=k_slots, batch_size=24)

    dev, dt = recv.device, recv.dtype
    kvs = []
    for s in range(0, len(feats), 24):
        sub = torch.stack(feats[s : s + 24], dim=0).to(dev)
        ks, vs = translator(sub)
        for b in range(sub.shape[0]):
            kvs.append(([k[b : b + 1].to(dt).cpu() for k in ks], [v[b : b + 1].to(dt).cpu() for v in vs]))

    results: Dict[str, Dict] = {}

    def eval_mode(label: str, m_tok: int, use_kv: bool, shuffle_kv: bool) -> Dict:
        h1, r2 = [], []
        rng_s = random.Random(777)
        for it in items:
            idxs = [d2i[d] for d in it["docs"]]
            kv_idxs = idxs[:]
            if shuffle_kv:
                rng_s.shuffle(kv_idxs)
            copied = [select_top_m_words(wscores[i], m_tok) for i in idxs]
            q_ids = recv.tokenizer.encode("\nQuestion: " + it["question"], add_special_tokens=False)[:48]
            nlls = score_candidates_hybrid(
                recv, kvs, kv_idxs, copied, q_ids, skip_query_prefix=2, use_kv=use_kv
            )
            order = np.argsort(nlls).tolist()
            h1.append(1.0 if it["is_gold"][order[0]] else 0.0)
            r2.append(sum(1.0 for k in order[:2] if it["is_gold"][k]) / 2.0)
        res = {"hit1": stat_dict(h1, seed), "recall2": stat_dict(r2, seed)}
        print(
            f"  [{label:26s}] Hit@1={res['hit1']['pct']:5.2f}% {res['hit1']['ci95']} | "
            f"Rec@2={res['recall2']['pct']:5.2f}%",
            flush=True,
        )
        return res

    results["pure_kv_m0"] = eval_mode("Pure KV (M=0)", 0, use_kv=True, shuffle_kv=False)
    for m in m_values:
        results[f"surprisal_only_m{m}"] = eval_mode(f"Surprisal-Only (M={m})", m, use_kv=False, shuffle_kv=False)
        results[f"shuf_kv_plus_m{m}"] = eval_mode(f"Shuffled-KV + M={m}", m, use_kv=True, shuffle_kv=True)
        results[f"hybrid_kv_plus_m{m}"] = eval_mode(f"Hybrid KV + M={m}", m, use_kv=True, shuffle_kv=False)

    # End-to-end 10-doc latency for Hybrid at middle M
    m_lat = m_values[len(m_values) // 2]
    sync_device(sender.device)
    sync_device(recv.device)
    t0 = time.perf_counter()
    n_lat = min(15, len(items))
    for it in items[:n_lat]:
        f10, ws10 = extract_pooled_and_surprisal(sender, it["docs"], k_slots=k_slots, batch_size=10)
        ks10, vs10 = translator(torch.stack(f10, dim=0).to(dev))
        tmp_kvs = [([k[b : b + 1].to(dt) for k in ks10], [v[b : b + 1].to(dt) for v in vs10]) for b in range(10)]
        copied = [select_top_m_words(ws10[b], m_lat) for b in range(10)]
        q_ids = recv.tokenizer.encode("\nQuestion: " + it["question"], add_special_tokens=False)[:48]
        _ = score_candidates_hybrid(recv, tmp_kvs, list(range(10)), copied, q_ids, skip_query_prefix=2, use_kv=True)
    sync_device(sender.device)
    sync_device(recv.device)
    results["hybrid_e2e_10doc_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_lat, 1)
    results["hybrid_e2e_m_tested"] = m_lat
    print(f"  [Latency 10-doc Hybrid M={m_lat}] {results['hybrid_e2e_10doc_ms']} ms", flush=True)
    return results


@torch.inference_mode()
def run_mbpp_gen_eval(
    sender: LLMWrapper,
    recv: LLMWrapper,
    translator: CrossFamilyKVTranslator,
    k_slots: int,
    m_values: List[int],
    n_eval: int = 100,
    seed: int = 42,
) -> Dict:
    print(f"\n=== MBPP Free-Form Code Generation Hybrid Eval (n={n_eval}, K={k_slots}, M={m_values}) ===", flush=True)
    problems = load_mbpp_gen_problems(n_eval=n_eval, seed=seed)
    specs = [f"Task: {p['prompt']}\nExample: {p['example_test']}" for p in problems]

    feats, wscores = extract_pooled_and_surprisal(sender, specs, k_slots=k_slots, batch_size=16)
    dev, dt = recv.device, recv.dtype
    kvs = []
    for s in range(0, len(feats), 16):
        sub = torch.stack(feats[s : s + 16], dim=0).to(dev)
        ks, vs = translator(sub)
        for b in range(sub.shape[0]):
            kvs.append(([k[b : b + 1].to(dt).cpu() for k in ks], [v[b : b + 1].to(dt).cpu() for v in vs]))

    results: Dict[str, Dict] = {}

    def eval_gen_mode(label: str, m_tok: int, use_kv: bool, shuffle_kv: bool) -> Dict:
        passes = []
        shuf_order = list(range(len(problems)))
        if shuffle_kv:
            random.Random(777).shuffle(shuf_order)
        for idx, p in enumerate(problems):
            copied = select_top_m_words(wscores[idx], m_tok)
            if use_kv:
                kv_i = shuf_order[idx] if shuffle_kv else idx
                ks1 = [k.to(dev) for k in kvs[kv_i][0]]
                vs1 = [v.to(dev) for v in kvs[kv_i][1]]
                hdr = f"\nKey terms: {copied}\n{p['header']}" if copied else p["header"]
                gen, _ = greedy_generate_from_kv(recv, [(ks1, vs1, True)], hdr, max_new_tokens=128)
            else:
                prefix_txt = f"Key terms: {copied}" if copied else ""
                gen, _ = greedy_generate_from_text(recv, prefix_txt, p["header"], max_new_tokens=128)
            code = clean_generated_body(p["header"], gen)
            ok = run_unit_tests(code, p["eval_tests"])
            passes.append(1.0 if ok else 0.0)
        res = {"pass1": stat_dict(passes, seed)}
        print(f"  [{label:26s}] pass@1={res['pass1']['pct']:5.2f}% {res['pass1']['ci95']}", flush=True)
        return res

    results["pure_kv_m0"] = eval_gen_mode("Pure KV (M=0)", 0, use_kv=True, shuffle_kv=False)
    for m in m_values:
        results[f"surprisal_only_m{m}"] = eval_gen_mode(f"Surprisal-Only (M={m})", m, use_kv=False, shuffle_kv=False)
        results[f"shuf_kv_plus_m{m}"] = eval_gen_mode(f"Shuffled-KV + M={m}", m, use_kv=True, shuffle_kv=True)
        results[f"hybrid_kv_plus_m{m}"] = eval_gen_mode(f"Hybrid KV + M={m}", m, use_kv=True, shuffle_kv=False)

    return results


@torch.inference_mode()
def run_mbpp_stripped_eval(
    sender: LLMWrapper,
    recv: LLMWrapper,
    translator: CrossFamilyKVTranslator,
    k_slots: int,
    m_values: List[int],
    seed: int = 42,
) -> Dict:
    print(f"\n=== MBPP-8 Stripped Hybrid Eval (n=257, K={k_slots}, M={m_values}) ===", flush=True)
    _, _, test8 = prepare_mbpp_splits(seed=seed)
    test8_strip = [{"files": [strip_identifiers(c) for c in it["files"]], "prompt": it["prompt"], "ans_idx": it["ans_idx"]} for it in test8]

    uniq = list(dict.fromkeys(c for it in test8_strip for c in it["files"]))
    c2i = {c: i for i, c in enumerate(uniq)}
    feats, wscores = extract_pooled_and_surprisal(sender, uniq, k_slots=k_slots, batch_size=24)

    dev, dt = recv.device, recv.dtype
    kvs = []
    for s in range(0, len(feats), 24):
        sub = torch.stack(feats[s : s + 24], dim=0).to(dev)
        ks, vs = translator(sub)
        for b in range(sub.shape[0]):
            kvs.append(([k[b : b + 1].to(dt).cpu() for k in ks], [v[b : b + 1].to(dt).cpu() for v in vs]))

    results: Dict[str, Dict] = {}

    def eval_mode(label: str, m_tok: int, use_kv: bool, shuffle_kv: bool) -> Dict:
        hits = []
        rng_s = random.Random(seed + 999)
        for it in test8_strip:
            idxs = [c2i[c] for c in it["files"]]
            kv_idxs = idxs[:]
            if shuffle_kv:
                rng_s.shuffle(kv_idxs)
            copied = [select_top_m_words(wscores[i], m_tok) for i in idxs]
            q_ids = recv.tokenizer.encode("\nTask description: " + it["prompt"], add_special_tokens=False)[:48]
            nlls = score_candidates_hybrid(
                recv, kvs, kv_idxs, copied, q_ids, skip_query_prefix=3, use_kv=use_kv
            )
            pred = int(np.argmin(nlls))
            hits.append(1.0 if pred == it["ans_idx"] else 0.0)
        res = {"acc": stat_dict(hits, seed)}
        print(f"  [{label:26s}] acc={res['acc']['pct']:5.2f}% {res['acc']['ci95']}", flush=True)
        return res

    results["pure_kv_m0"] = eval_mode("Pure KV (M=0)", 0, use_kv=True, shuffle_kv=False)
    for m in m_values:
        results[f"surprisal_only_m{m}"] = eval_mode(f"Surprisal-Only (M={m})", m, use_kv=False, shuffle_kv=False)
        results[f"shuf_kv_plus_m{m}"] = eval_mode(f"Shuffled-KV + M={m}", m, use_kv=True, shuffle_kv=True)
        results[f"hybrid_kv_plus_m{m}"] = eval_mode(f"Hybrid KV + M={m}", m, use_kv=True, shuffle_kv=False)

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-training Hybrid KV-Cache + Top-M Surprisal Token Benchmark")
    # Prefer the K=64 translator written by run_kv_k64_all.py (the name every other script uses).
    default_ckpt = next(
        (
            c
            for c in (
                "checkpoints/kv_pretrained_k64.pt",
                "checkpoints/kv_pretrained_smol2qwen_k64.pt",
            )
            if os.path.exists(c)
        ),
        "checkpoints/kv_pretrained_smol2qwen.pt",
    )
    ap.add_argument("--ckpt", type=str, default=default_ckpt)
    ap.add_argument("--k-slots", type=int, default=64)
    ap.add_argument("--m-values", type=str, default="8,16,24", help="Comma-separated top-M word budgets")
    ap.add_argument("--tasks", type=str, default="hotpot,mbpp_gen", help="Comma-separated: hotpot,mbpp_gen,mbpp_stripped")
    ap.add_argument("--hotpot-n", type=int, default=200)
    ap.add_argument("--mbpp-gen-n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=str, default="results/kv_hybrid_surprisal.json")
    args = ap.parse_args()

    m_values = [int(x.strip()) for x in args.m_values.split(",") if x.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    sender = LLMWrapper("smollm")
    recv = LLMWrapper("qwen")
    translator = load_translator(
        args.ckpt,
        n_src_layers=sender.model.config.num_hidden_layers,
        d_src=sender.hidden_size,
        recv=recv,
    )

    out = {
        "ckpt": args.ckpt,
        "k_slots": args.k_slots,
        "m_values": m_values,
        "tasks": tasks,
        "device": str(recv.device),
    }

    if "hotpot" in tasks:
        out["hotpot10"] = run_hotpot10_eval(sender, recv, translator, args.k_slots, m_values, n_eval=args.hotpot_n, seed=args.seed)
    if "mbpp_gen" in tasks:
        out["mbpp_gen"] = run_mbpp_gen_eval(sender, recv, translator, args.k_slots, m_values, n_eval=args.mbpp_gen_n, seed=args.seed)
    if "mbpp_stripped" in tasks:
        out["mbpp_stripped"] = run_mbpp_stripped_eval(sender, recv, translator, args.k_slots, m_values, seed=args.seed)

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results to {args.out_json}", flush=True)

    sender.close()
    recv.close()
    empty_device_cache(recv.device)


if __name__ == "__main__":
    main()
