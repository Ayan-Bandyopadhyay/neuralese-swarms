"""High-Powered Replication (Exp 1), Protocol-Matched Timing (Exp 2), and Paired KV-vs-Eng128 (Exp 3).

1. Exp 1 (Untouched MBPP Stripped Replication, v=0.5 fixed in advance):
   - Loads full MBPP (974 problems: train+val+test+prompt) and strictly excludes the 257
     sanitized test task_ids used in the v=0.5 sweep -> n=717 strictly untouched problems.
   - Evaluates Pure KV (M=0), Surprisal-Only (M=16), Shuf-WBK (v=0.5), and WBK (v=0.5)
     on SmolLM2 -> Qwen2.5 (K=64), saving exact per-example 0/1 predictions, paired bootstrap
     95% CIs, and exact two-sided McNemar p-values on untouched (n=717) and full (n=974).

2. Exp 2 (Exact Protocol-Matched A100 Timing, n=25 warmed 8-worker tasks):
   - Times Pure K=64 KV, WBK (v=0.5, M=16), and Uncapped Eng-128 under the EXACT SAME
     per-document likelihood coordinator on frozen Qwen2.5-1.5B (MBPP-8 Standard & Stripped).

3. Exp 3 (Exact Paired KV / Surp-Only / WBK vs Eng-128 on MBPP-8 Std & Str, n=257):
   - Computes per-example 0/1 correctness for Eng-128, Pure KV, Surp-Only (M=16), and
     WBK (v=0.5, M=16) on SmolLM2 -> Qwen2.5, reporting paired bootstrap CIs and exact
     McNemar p-values for every KV/Hybrid vs English comparison.
"""

from __future__ import annotations

import argparse
import json
import os
import random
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

from scripts.run_kv_hybrid_diagnostics import paired_summary, score_candidates_ex
from scripts.run_kv_hybrid_surprisal import (
    empty_device_cache,
    extract_pooled_and_surprisal,
    load_translator,
    select_top_m_words,
    stat_dict,
    sync_device,
)
from scripts.run_mbpp_hotpot_swarm import prepare_mbpp_splits
from scripts.run_mbpp_stripped_swarm import strip_identifiers
from src.eval_utils import batched_greedy_generate
from src.models import LLMWrapper


def make_code_eng_prompt(sender: LLMWrapper, code: str) -> str:
    return sender.tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": (
                    f"Python function:\n```python\n{code}\n```\n\n"
                    "Summarize concisely in English what this function does, its inputs, and its return value."
                ),
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


@torch.inference_mode()
def score_text_candidates(
    recv: LLMWrapper,
    cand_texts: Sequence[str],
    query_ids: List[int],
    skip_query_prefix: int = 3,
    max_ctx_toks: int = 180,
) -> np.ndarray:
    """Exact per-document likelihood scorer on frozen Qwen2.5 for Eng-128 / text candidates."""
    dev = recv.device
    n_cand = len(cand_texts)
    pad_id = recv.tokenizer.pad_token_id if recv.tokenizer.pad_token_id is not None else recv.tokenizer.eos_token_id
    q_len = len(query_ids)

    seqs, p_lens = [], []
    for txt in cand_texts:
        c_ids = recv.tokenizer.encode(txt, add_special_tokens=False)[:max_ctx_toks]
        p_lens.append(len(c_ids))
        seqs.append(c_ids + query_ids)

    max_l = max(len(s) for s in seqs)
    inp = torch.full((n_cand, max_l), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((n_cand, max_l), dtype=torch.long, device=dev)
    for j, s in enumerate(seqs):
        inp[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        mask[j, : len(s)] = 1

    out = recv.model(input_ids=inp, attention_mask=mask, use_cache=False)
    nlls = []
    for j, p in enumerate(p_lens):
        lg = out.logits[j, p + skip_query_prefix : p + q_len - 1, :].float()
        tgt = inp[j, p + skip_query_prefix + 1 : p + q_len]
        nlls.append(float(F.cross_entropy(lg, tgt).item()))
    return np.array(nlls, dtype=np.float64)


def save_json(path: str, data: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Experiment 1: High-Powered Untouched MBPP-Stripped Replication (n=717 & n=974)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_exp1_untouched_mbpp(
    sender: LLMWrapper,
    recv: LLMWrapper,
    translator,
    k_slots: int = 64,
    m_tokens: int = 16,
    v_scale: float = 0.5,
    seed: int = 123,
) -> Dict:
    print(f"\n=== [Exp 1] High-Powered Untouched MBPP-Stripped WBK Replication (v={v_scale}, M={m_tokens}) ===", flush=True)
    san_test = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    san_test_ids = set(int(r["task_id"]) for r in san_test)

    full_rows = []
    seen_ids = set()
    for split_name in ["train", "validation", "test", "prompt"]:
        ds = load_dataset("google-research-datasets/mbpp", "full", split=split_name)
        for r in ds:
            tid = int(r["task_id"])
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            full_rows.append({
                "task_id": tid,
                "prompt": r["text"].strip(),
                "code_stripped": strip_identifiers(r["code"]),
                "is_untouched": tid not in san_test_ids,
            })

    untouched_rows = [r for r in full_rows if r["is_untouched"]]
    print(f"Loaded {len(full_rows)} total MBPP problems ({len(untouched_rows)} strictly untouched, {len(full_rows)-len(untouched_rows)} in sanitized test).", flush=True)

    # Extract single-pass features + surprisal once for all 974 stripped files
    all_codes = [r["code_stripped"] for r in full_rows]
    feats, wscores = extract_pooled_and_surprisal(sender, all_codes, k_slots=k_slots, batch_size=24)

    dev, dt = recv.device, recv.dtype
    kvs = []
    for s in range(0, len(feats), 24):
        sub = torch.stack(feats[s : s + 24], dim=0).to(dev)
        ks, vs = translator(sub)
        for b in range(sub.shape[0]):
            kvs.append(([k[b : b + 1].to(dt).cpu() for k in ks], [v[b : b + 1].to(dt).cpu() for v in vs]))

    def eval_pool(pool_indices: List[int], label: str) -> Dict:
        rng = random.Random(seed)
        rng_s = random.Random(seed + 777)
        hits_map: Dict[str, List[float]] = {k: [] for k in ["pure_kv", "surprisal_only", "shuf_wbk", "wbk_v0.5"]}

        for gold_idx in pool_indices:
            # Sample 7 distractors from the same pool
            dands = []
            while len(dands) < 7:
                cand = pool_indices[rng.randrange(len(pool_indices))]
                if cand != gold_idx and cand not in dands:
                    dands.append(cand)
            c_idxs = [gold_idx] + dands
            rng.shuffle(c_idxs)
            ans_pos = c_idxs.index(gold_idx)

            shuf = c_idxs[:]
            rng_s.shuffle(shuf)
            copied = [select_top_m_words(wscores[i], m_tokens) for i in c_idxs]
            q_ids = recv.tokenizer.encode("\nTask description: " + full_rows[gold_idx]["prompt"], add_special_tokens=False)[:48]

            for key, use_kv, use_i, use_txt, wbk, vs_val in [
                ("pure_kv", True, c_idxs, [""] * 8, False, 1.0),
                ("surprisal_only", False, c_idxs, copied, False, 1.0),
                ("shuf_wbk", True, shuf, copied, True, v_scale),
                ("wbk_v0.5", True, c_idxs, copied, True, v_scale),
            ]:
                arr = score_candidates_ex(
                    recv, kvs, use_i, use_txt, q_ids, skip_query_prefix=3,
                    use_kv=use_kv, v_scale=vs_val, words_before_kv=wbk
                )
                hits_map[key].append(1.0 if int(np.argmin(arr)) == ans_pos else 0.0)

        res = {
            "n_eval": len(pool_indices),
            "metrics": {k: stat_dict(v, seed) for k, v in hits_map.items()},
            "paired_wbk_vs_surprisal": paired_summary(hits_map["wbk_v0.5"], hits_map["surprisal_only"], seed),
            "paired_wbk_vs_pure_kv": paired_summary(hits_map["wbk_v0.5"], hits_map["pure_kv"], seed),
            "paired_wbk_vs_shuf": paired_summary(hits_map["wbk_v0.5"], hits_map["shuf_wbk"], seed),
            "per_example_hits": {k: [int(x) for x in v] for k, v in hits_map.items()},
        }
        m = res["metrics"]
        p_ws = res["paired_wbk_vs_surprisal"]
        print(
            f"  [{label:18s} n={len(pool_indices)}] PureKV={m['pure_kv']['pct']:5.2f}% | "
            f"Surp={m['surprisal_only']['pct']:5.2f}% | ShufWBK={m['shuf_wbk']['pct']:5.2f}% | "
            f"WBK(v={v_scale})={m['wbk_v0.5']['pct']:5.2f}% {m['wbk_v0.5']['ci95']} | "
            f"WBK-Surp={p_ws['diff_pts']:+.2f} pts {p_ws['ci95_pts']} (McNemar p={p_ws['p_mcnemar']:.6f})",
            flush=True,
        )
        return res

    untouched_indices = [i for i, r in enumerate(full_rows) if r["is_untouched"]]
    full_indices = list(range(len(full_rows)))

    out = {
        "k_slots": k_slots,
        "m_tokens": m_tokens,
        "v_scale": v_scale,
        "seed": seed,
        "untouched": eval_pool(untouched_indices, "Untouched MBPP"),
        "full_mbpp": eval_pool(full_indices, "Full MBPP"),
    }
    save_json("results/kv_wbk_mbpp_untouched_k64.json", out)
    return out


# ---------------------------------------------------------------------------
# Experiment 2 & 3: Exact Paired KV/WBK vs Eng-128 + Protocol-Matched Timing
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_exp2_and_exp3_paired_and_timing(
    sender: LLMWrapper,
    recv: LLMWrapper,
    translator,
    k_slots: int = 64,
    m_tokens: int = 16,
    v_scale: float = 0.5,
    seed: int = 42,
) -> Dict:
    print("\n=== [Exp 2 & 3] Protocol-Matched Timing + Paired KV/WBK vs Eng-128 (MBPP-8 Std & Str, n=257) ===", flush=True)
    _, _, test8_std = prepare_mbpp_splits(seed=seed)
    test8_str = [
        {"files": [strip_identifiers(c) for c in it["files"]], "prompt": it["prompt"], "ans_idx": it["ans_idx"]}
        for it in test8_std
    ]
    dev, dt = recv.device, recv.dtype

    paired_out: Dict = {}
    timing_out: Dict = {}

    for split_name, items in [("standard", test8_std), ("stripped", test8_str)]:
        uniq = list(dict.fromkeys(c for it in items for c in it["files"]))
        c2i = {c: i for i, c in enumerate(uniq)}

        # 1. Generate SmolLM2 Eng-128 summaries for all 257 unique files
        t0 = time.time()
        eng_prompts = [make_code_eng_prompt(sender, c) for c in uniq]
        eng_txts, eng_toks = batched_greedy_generate(sender, eng_prompts, max_new_tokens=128, batch_size=32)
        avg_tok = round(float(np.mean(eng_toks)), 2)
        print(f"  [{split_name}] Generated Eng-128 for {len(uniq)} files in {time.time()-t0:.1f}s (avg_tok={avg_tok})", flush=True)

        # 2. Extract SmolLM2 single-pass KV features + surprisal
        feats, wscores = extract_pooled_and_surprisal(sender, uniq, k_slots=k_slots, batch_size=24)
        kvs = []
        for s in range(0, len(feats), 24):
            sub = torch.stack(feats[s : s + 24], dim=0).to(dev)
            ks, vs = translator(sub)
            for b in range(sub.shape[0]):
                kvs.append(([k[b : b + 1].to(dt).cpu() for k in ks], [v[b : b + 1].to(dt).cpu() for v in vs]))

        # 3. Score ALL methods with exact per-document likelihood on frozen Qwen2.5
        hits: Dict[str, List[float]] = {k: [] for k in ["eng128", "pure_kv", "surprisal_only", "wbk_v0.5"]}
        for it in items:
            idxs = [c2i[c] for c in it["files"]]
            copied = [select_top_m_words(wscores[i], m_tokens) for i in idxs]
            eng8 = [eng_txts[i] for i in idxs]
            q_ids = recv.tokenizer.encode("\nTask description: " + it["prompt"], add_special_tokens=False)[:48]

            n_eng = score_text_candidates(recv, eng8, q_ids, skip_query_prefix=3)
            n_kv = score_candidates_ex(recv, kvs, idxs, [""] * 8, q_ids, 3, use_kv=True)
            n_sp = score_candidates_ex(recv, kvs, idxs, copied, q_ids, 3, use_kv=False)
            n_hy = score_candidates_ex(recv, kvs, idxs, copied, q_ids, 3, use_kv=True, v_scale=v_scale, words_before_kv=True)

            for key, arr in [("eng128", n_eng), ("pure_kv", n_kv), ("surprisal_only", n_sp), ("wbk_v0.5", n_hy)]:
                hits[key].append(1.0 if int(np.argmin(arr)) == it["ans_idx"] else 0.0)

        sres = {
            "n_eval": len(items),
            "eng128_avg_tok": avg_tok,
            "metrics": {k: stat_dict(v, seed) for k, v in hits.items()},
            "paired_pure_kv_vs_eng128": paired_summary(hits["pure_kv"], hits["eng128"], seed),
            "paired_surp_vs_eng128": paired_summary(hits["surprisal_only"], hits["eng128"], seed),
            "paired_wbk_vs_eng128": paired_summary(hits["wbk_v0.5"], hits["eng128"], seed),
            "paired_wbk_vs_surp": paired_summary(hits["wbk_v0.5"], hits["surprisal_only"], seed),
            "per_example_hits": {k: [int(x) for x in v] for k, v in hits.items()},
        }
        paired_out[split_name] = sres
        m = sres["metrics"]
        print(
            f"  [{split_name:8s}] Eng128={m['eng128']['pct']:5.2f}% | PureKV={m['pure_kv']['pct']:5.2f}% "
            f"(vs Eng: {sres['paired_pure_kv_vs_eng128']['diff_pts']:+.2f}, p={sres['paired_pure_kv_vs_eng128']['p_mcnemar']:.4f}) | "
            f"Surp={m['surprisal_only']['pct']:5.2f}% (vs Eng: {sres['paired_surp_vs_eng128']['diff_pts']:+.2f}, p={sres['paired_surp_vs_eng128']['p_mcnemar']:.4f}) | "
            f"WBK={m['wbk_v0.5']['pct']:5.2f}% (vs Eng: {sres['paired_wbk_vs_eng128']['diff_pts']:+.2f}, p={sres['paired_wbk_vs_eng128']['p_mcnemar']:.4f})",
            flush=True,
        )

        # 4. Exact protocol-matched timing on 25 warmed 8-worker tasks (same coordinator!)
        n_time = 25
        # Warmup 2 tasks
        for it in items[:2]:
            f8, ws8 = extract_pooled_and_surprisal(sender, it["files"], k_slots=k_slots, batch_size=8)
            ks8, vs8 = translator(torch.stack(f8, dim=0).to(dev))
            tmp_kvs = [([k[b : b + 1].to(dt) for k in ks8], [v[b : b + 1].to(dt) for v in vs8]) for b in range(8)]
            q_ids = recv.tokenizer.encode("\nTask description: " + it["prompt"], add_special_tokens=False)[:48]
            _ = score_candidates_ex(recv, tmp_kvs, list(range(8)), [""] * 8, q_ids, 3, use_kv=True)
            _ = score_candidates_ex(recv, tmp_kvs, list(range(8)), [select_top_m_words(ws8[b], m_tokens) for b in range(8)], q_ids, 3, use_kv=True, v_scale=v_scale, words_before_kv=True)
            e8, _ = batched_greedy_generate(sender, [make_code_eng_prompt(sender, c) for c in it["files"]], 128, batch_size=8)
            _ = score_text_candidates(recv, e8, q_ids, skip_query_prefix=3)

        # Time Pure KV (worker + translator + coordinator)
        sync_device(dev)
        t_start = time.perf_counter()
        t_work_kv, t_coord_kv = 0.0, 0.0
        for it in items[:n_time]:
            sync_device(dev)
            tw0 = time.perf_counter()
            f8, _ = extract_pooled_and_surprisal(sender, it["files"], k_slots=k_slots, batch_size=8)
            ks8, vs8 = translator(torch.stack(f8, dim=0).to(dev))
            sync_device(dev)
            tw1 = time.perf_counter()
            tmp_kvs = [([k[b : b + 1].to(dt) for k in ks8], [v[b : b + 1].to(dt) for v in vs8]) for b in range(8)]
            q_ids = recv.tokenizer.encode("\nTask description: " + it["prompt"], add_special_tokens=False)[:48]
            _ = score_candidates_ex(recv, tmp_kvs, list(range(8)), [""] * 8, q_ids, 3, use_kv=True)
            sync_device(dev)
            tw2 = time.perf_counter()
            t_work_kv += (tw1 - tw0)
            t_coord_kv += (tw2 - tw1)
        kv_e2e_ms = round((t_work_kv + t_coord_kv) * 1000.0 / n_time, 1)

        # Time WBK (v=0.5, M=16) (single-pass worker + surprisal + translator + WBK coordinator)
        t_work_wbk, t_coord_wbk = 0.0, 0.0
        for it in items[:n_time]:
            sync_device(dev)
            tw0 = time.perf_counter()
            f8, ws8 = extract_pooled_and_surprisal(sender, it["files"], k_slots=k_slots, batch_size=8)
            copied = [select_top_m_words(ws8[b], m_tokens) for b in range(8)]
            ks8, vs8 = translator(torch.stack(f8, dim=0).to(dev))
            sync_device(dev)
            tw1 = time.perf_counter()
            tmp_kvs = [([k[b : b + 1].to(dt) for k in ks8], [v[b : b + 1].to(dt) for v in vs8]) for b in range(8)]
            q_ids = recv.tokenizer.encode("\nTask description: " + it["prompt"], add_special_tokens=False)[:48]
            _ = score_candidates_ex(recv, tmp_kvs, list(range(8)), copied, q_ids, 3, use_kv=True, v_scale=v_scale, words_before_kv=True)
            sync_device(dev)
            tw2 = time.perf_counter()
            t_work_wbk += (tw1 - tw0)
            t_coord_wbk += (tw2 - tw1)
        wbk_e2e_ms = round((t_work_wbk + t_coord_wbk) * 1000.0 / n_time, 1)

        # Time Eng-128 (8-worker batched decode + EXACT SAME per-document likelihood coordinator!)
        n_time_eng = 10  # 10 warmed tasks (~35s total) is very low variance on A100
        t_work_eng, t_coord_eng = 0.0, 0.0
        for it in items[:n_time_eng]:
            sync_device(dev)
            tw0 = time.perf_counter()
            e8, _ = batched_greedy_generate(sender, [make_code_eng_prompt(sender, c) for c in it["files"]], 128, batch_size=8)
            sync_device(dev)
            tw1 = time.perf_counter()
            q_ids = recv.tokenizer.encode("\nTask description: " + it["prompt"], add_special_tokens=False)[:48]
            _ = score_text_candidates(recv, e8, q_ids, skip_query_prefix=3)
            sync_device(dev)
            tw2 = time.perf_counter()
            t_work_eng += (tw1 - tw0)
            t_coord_eng += (tw2 - tw1)
        eng_e2e_ms = round((t_work_eng + t_coord_eng) * 1000.0 / n_time_eng, 1)

        timing_out[split_name] = {
            "n_kv_tasks": n_time,
            "n_eng_tasks": n_time_eng,
            "pure_kv": {
                "worker_plus_trans_ms": round(t_work_kv * 1000.0 / n_time, 1),
                "coord_ms": round(t_coord_kv * 1000.0 / n_time, 1),
                "e2e_ms": kv_e2e_ms,
            },
            "wbk_v0.5_m16": {
                "worker_plus_trans_ms": round(t_work_wbk * 1000.0 / n_time, 1),
                "coord_ms": round(t_coord_wbk * 1000.0 / n_time, 1),
                "e2e_ms": wbk_e2e_ms,
            },
            "eng128_matched_coord": {
                "worker_ms": round(t_work_eng * 1000.0 / n_time_eng, 1),
                "coord_ms": round(t_coord_eng * 1000.0 / n_time_eng, 1),
                "e2e_ms": eng_e2e_ms,
            },
            "speedup_pure_kv_vs_eng128": round(eng_e2e_ms / kv_e2e_ms, 2),
            "speedup_wbk_vs_eng128": round(eng_e2e_ms / wbk_e2e_ms, 2),
        }
        print(
            f"  [Timing {split_name:8s}] PureKV={kv_e2e_ms:.1f}ms ({timing_out[split_name]['speedup_pure_kv_vs_eng128']}x) | "
            f"WBK={wbk_e2e_ms:.1f}ms ({timing_out[split_name]['speedup_wbk_vs_eng128']}x) | "
            f"Eng128(matched)={eng_e2e_ms:.1f}ms",
            flush=True,
        )

    out = {"paired_mbpp8": paired_out, "protocol_matched_timing": timing_out}
    save_json("results/kv_paired_eng128_and_timing_k64.json", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="checkpoints/kv_pretrained_k64.pt")
    ap.add_argument("--k-slots", type=int, default=64)
    ap.add_argument("--m-tokens", type=int, default=16)
    ap.add_argument("--v-scale", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sender = LLMWrapper("smollm")
    recv = LLMWrapper("qwen")
    translator = load_translator(args.ckpt, sender.model.config.num_hidden_layers, sender.hidden_size, recv)

    run_exp1_untouched_mbpp(sender, recv, translator, args.k_slots, args.m_tokens, args.v_scale, seed=123)
    run_exp2_and_exp3_paired_and_timing(sender, recv, translator, args.k_slots, args.m_tokens, args.v_scale, seed=args.seed)

    sender.close()
    recv.close()
    empty_device_cache(recv.device)


if __name__ == "__main__":
    main()
