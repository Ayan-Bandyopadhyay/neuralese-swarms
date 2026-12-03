"""True Generative Cross-Family KV-Cache Evaluation & Multi-Worker Fusion (MBPP pass@1).

Tests whether 100% frozen Qwen2.5-1.5B can actually GENERATE executable Python code
(scored by real unit-test execution, pass@1) directly from another frozen LLM family's
K=64 RoPE KV-cache vectors — with ZERO English words transmitted and ZERO function-name hints.

Two experiments (n=100 sanitized MBPP test problems):
  1. Single-Worker Cross-Family Code Generation (pass@1):
     - Worker (SmolLM2-1.7B, TinyLlama-1.1B 0-shot, or OLMo-2-1B 0-shot) reads the problem
       description + 1 example assertion (with stripped function name `f0`) and transmits
       ONLY K=64 RoPE KV slots (0 words).
     - Frozen Qwen2.5-1.5B sees ONLY the translated KV cache + stripped header `def f0(v0, ...):\n`
       and autoregressively generates the function body.
     - Executed in isolated subprocesses against all MBPP unit tests (pass@1).
     - Compared against: Shuffled KV Control, Uncapped English-128 (worker paraphrases spec),
       and Verbatim Raw Spec Ceiling.

  2. Two-Worker Cross-Family KV Fusion (SmolLM2 + TinyLlama -> Frozen Qwen2.5):
     - Worker 1 (SmolLM2-1.7B) sees ONLY the natural-language task description -> K=64 KV (pos 0..63).
     - Worker 2 (TinyLlama-1.1B, 0-shot) sees ONLY 1 example assertion -> K=64 KV (pos 64..127).
     - Frozen Qwen2.5 generates `def f0(...)` conditioned on:
       (a) Worker 1 alone, (b) Worker 2 alone, (c) Fused Worker 1 + Worker 2 KV (128 slots, 0 words).
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import os
import random
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import load_dataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_kv_cache_mbpp import CrossFamilyKVTranslator, extract_all_layer_pooled
from scripts.run_kv_pretrain_mbpp import build_rope_combined_cache
from src.eval_utils import bootstrap_ci, paired_bootstrap_diff
from src.models import LLMWrapper


def extract_sig_and_strip(code: str, tests: List[str]) -> Optional[Tuple[str, str, List[str]]]:
    """Extract primary function name & stripped header `def f0(v0, v1):`, and rewrite tests to call `f0`."""
    try:
        tree = ast.parse(code)
    except Exception:
        return None
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not funcs:
        return None
    # Pick the function name referenced in the first test assertion
    fn = None
    for f in funcs:
        if any(re.search(rf"\b{re.escape(f.name)}\s*\(", t) for t in tests):
            fn = f
            break
    if fn is None:
        fn = funcs[-1]

    orig_name = fn.name
    n_args = len(fn.args.args)
    vararg = fn.args.vararg is not None
    arg_list = [f"v{i}" for i in range(n_args)]
    if vararg:
        arg_list.append("*vargs")
    header = f"def f0({', '.join(arg_list)}):\n"

    rewritten_tests = [re.sub(rf"\b{re.escape(orig_name)}\b", "f0", t) for t in tests]
    return orig_name, header, rewritten_tests


def load_mbpp_gen_problems(n_eval: int = 100, seed: int = 42) -> List[Dict]:
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    items = []
    for row in ds:
        tests = list(row["test_list"])
        if len(tests) < 2:
            continue
        parsed = extract_sig_and_strip(row["code"], tests)
        if parsed is None:
            continue
        orig_name, header, rw_tests = parsed
        items.append({
            "task_id": int(row["task_id"]),
            "prompt": row["prompt"].strip(),
            "header": header,
            "example_test": rw_tests[0].strip(),
            "eval_tests": rw_tests,  # all tests including held-out ones
            "orig_name": orig_name,
        })
    rng = random.Random(seed)
    rng.shuffle(items)
    return items[:n_eval]


def clean_generated_body(header: str, gen_text: str) -> str:
    """Extract a clean Python function starting from `header` + generated continuation."""
    lines = gen_text.splitlines()
    body_lines = []
    for ln in lines:
        # Stop if model starts a new top-level def/class/test/markdown fence
        if body_lines and (
            ln.startswith("def ")
            or ln.startswith("class ")
            or ln.startswith("assert ")
            or ln.startswith("```")
            or ln.startswith("# ")
            or ln.startswith("if __name__")
            or (ln.strip() and not ln.startswith((" ", "\t")))
        ):
            break
        if ln.startswith("```"):
            break
        body_lines.append(ln)
    if not body_lines:
        return header + "    pass\n"
    # Ensure indentation if first non-empty line isn't indented
    first_nonempty = next((l for l in body_lines if l.strip()), "")
    if first_nonempty and not first_nonempty.startswith((" ", "\t")):
        body_lines = ["    " + l if l.strip() else l for l in body_lines]
    return header + "\n".join(body_lines) + "\n"


def run_unit_tests(code_str: str, tests: List[str], timeout_sec: float = 2.0) -> bool:
    script = code_str + "\n" + "\n".join(tests) + "\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
        )
        return proc.returncode == 0
    except Exception:
        return False


@torch.inference_mode()
def greedy_generate_from_kv(
    recv: LLMWrapper,
    segments: List[Tuple[List[torch.Tensor], List[torch.Tensor], bool]],
    header_text: str,
    max_new_tokens: int = 128,
) -> Tuple[str, float]:
    """Greedy-decode from frozen Qwen2.5 conditioned on 1 or more RoPE KV-cache segments."""
    dev, dt = recv.device, recv.dtype
    eos_id = recv.tokenizer.eos_token_id
    t0 = time.perf_counter()

    cache, c_len = build_rope_combined_cache(recv, segments, dt)
    h_ids = recv.tokenizer.encode(header_text, add_special_tokens=False)
    inp = torch.tensor([h_ids], dtype=torch.long, device=dev)
    pos = torch.arange(c_len, c_len + len(h_ids), device=dev).unsqueeze(0)

    out = recv.model(input_ids=inp, past_key_values=cache, position_ids=pos, use_cache=True)
    past = out.past_key_values
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen_ids = [int(next_tok.item())]
    cur_pos = c_len + len(h_ids)

    for _ in range(max_new_tokens - 1):
        if gen_ids[-1] == eos_id:
            break
        p_t = torch.tensor([[cur_pos]], dtype=torch.long, device=dev)
        out = recv.model(input_ids=next_tok, past_key_values=past, position_ids=p_t, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tok_id = int(next_tok.item())
        gen_ids.append(tok_id)
        cur_pos += 1
        # Early stop on double newline followed by top-level token or markdown fence
        if len(gen_ids) >= 6 and len(gen_ids) % 8 == 0:
            dec = recv.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if "\n\ndef " in dec or "\n\nassert " in dec or "\n```" in dec or "\n# " in dec:
                break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    text = recv.tokenizer.decode(gen_ids, skip_special_tokens=True)
    return text, elapsed_ms


@torch.inference_mode()
def greedy_generate_from_text(
    recv: LLMWrapper,
    prefix_text: str,
    header_text: str,
    max_new_tokens: int = 128,
) -> Tuple[str, float]:
    """Greedy-decode from frozen Qwen2.5 conditioned on raw text prefix + stripped header."""
    dev = recv.device
    eos_id = recv.tokenizer.eos_token_id
    t0 = time.perf_counter()

    full_ids = recv.tokenizer.encode(prefix_text + "\n" + header_text, add_special_tokens=False)
    inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
    out = recv.model(input_ids=inp, use_cache=True)
    past = out.past_key_values
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen_ids = [int(next_tok.item())]

    for _ in range(max_new_tokens - 1):
        if gen_ids[-1] == eos_id:
            break
        out = recv.model(input_ids=next_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_ids.append(int(next_tok.item()))
        if len(gen_ids) >= 6 and len(gen_ids) % 8 == 0:
            dec = recv.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if "\n\ndef " in dec or "\n\nassert " in dec or "\n```" in dec or "\n# " in dec:
                break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    text = recv.tokenizer.decode(gen_ids, skip_special_tokens=True)
    return text, elapsed_ms


@torch.inference_mode()
def generate_eng128_worker_msgs(worker: LLMWrapper, specs: List[str], max_new_tokens: int = 128) -> Tuple[List[str], float]:
    """Worker reads each spec and autoregressively writes an English summary (<=128 tokens)."""
    msgs = []
    t0 = time.perf_counter()
    for sp in specs:
        prompt = (
            "Summarize this Python programming task clearly and concisely for another programmer, "
            "including inputs, output, and edge cases:\n" + sp + "\nSummary:"
        )
        ids = worker.tokenizer.encode(prompt, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=worker.device)
        out = worker.model.generate(
            input_ids=inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=worker.tokenizer.eos_token_id,
        )
        gen = worker.tokenizer.decode(out[0, len(ids) :], skip_special_tokens=True).strip()
        msgs.append(f"# Task: {gen}")
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(specs))
    return msgs, avg_ms


@torch.inference_mode()
def extract_kvs_for_family(
    model_id: str,
    ckpt_path: str,
    texts: List[str],
    k_slots: int,
    dev: torch.device,
) -> Tuple[List[Tuple[List[torch.Tensor], List[torch.Tensor]]], float]:
    w = LLMWrapper(model_id)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    trans = CrossFamilyKVTranslator(
        n_src_layers=w.model.config.num_hidden_layers,
        d_src=w.hidden_size,
        n_dst_layers=28,
        n_kv_heads=2,
        head_dim=128,
        bottleneck=256,
    ).to(dev)
    trans.load_state_dict(ck["translator"])
    trans.eval()

    t0 = time.perf_counter()
    feats = extract_all_layer_pooled(w, texts, k_slots=k_slots, batch_size=32)
    kvs = []
    for s in range(0, len(feats), 32):
        sub = torch.stack(feats[s : s + 32], dim=0).to(dev)
        ks, vs = trans(sub)
        for b in range(sub.shape[0]):
            kvs.append(([k[b : b + 1].to(torch.bfloat16).cpu() for k in ks], [v[b : b + 1].to(torch.bfloat16).cpu() for v in vs]))
    worker_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(texts))

    del w, trans, feats
    gc.collect()
    torch.cuda.empty_cache()
    return kvs, worker_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k-slots", type=int, default=64)
    parser.add_argument("--n-eval", type=int, default=100)
    parser.add_argument("--smol-ckpt", type=str, default="checkpoints/kv_pretrained_k64.pt")
    parser.add_argument("--tiny-ckpt", type=str, default="checkpoints/k64_families/tinyllama_k64.pt")
    parser.add_argument("--olmo-ckpt", type=str, default="checkpoints/k64_families/olmo2_k64.pt")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="results/kv_generative_mbpp_k64.json")
    args = parser.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    problems = load_mbpp_gen_problems(n_eval=args.n_eval, seed=args.seed)
    print(f"Loaded {len(problems)} sanitized MBPP problems for TRUE GENERATIVE pass@1 eval.", flush=True)

    full_specs = [f"# Task: {p['prompt']}\n# Example: {p['example_test']}" for p in problems]
    desc_only = [f"# Task: {p['prompt']}" for p in problems]
    ex_only = [f"# Example: {p['example_test']}" for p in problems]

    # 1. Extract K=64 KVs for SmolLM2 (full + desc_only), TinyLlama (full + ex_only), OLMo-2 (full)
    #    and generate Eng-128 messages from SmolLM2.
    print("\n[1/4] Extracting SmolLM2 K=64 KVs + Eng-128 summaries...", flush=True)
    smol_full_kvs, smol_ms = extract_kvs_for_family("smollm", args.smol_ckpt, full_specs, args.k_slots, dev)
    smol_desc_kvs, _ = extract_kvs_for_family("smollm", args.smol_ckpt, desc_only, args.k_slots, dev)

    smol_w = LLMWrapper("smollm")
    eng128_msgs, eng128_worker_ms = generate_eng128_worker_msgs(smol_w, full_specs, max_new_tokens=128)
    del smol_w
    gc.collect()
    torch.cuda.empty_cache()

    print("\n[2/4] Extracting TinyLlama 0-shot K=64 KVs (full + example-only for fusion)...", flush=True)
    tiny_full_kvs, tiny_ms = extract_kvs_for_family(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0", args.tiny_ckpt, full_specs, args.k_slots, dev
    )
    tiny_ex_kvs, _ = extract_kvs_for_family(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0", args.tiny_ckpt, ex_only, args.k_slots, dev
    )

    print("\n[3/4] Extracting OLMo-2 0-shot K=64 KVs...", flush=True)
    olmo_full_kvs, olmo_ms = extract_kvs_for_family(
        "allenai/OLMo-2-0425-1B-Instruct", args.olmo_ckpt, full_specs, args.k_slots, dev
    )

    # 2. Load frozen Qwen2.5-1.5B and run TRUE greedy generation + unit test execution!
    print("\n[4/4] Running TRUE greedy code generation on frozen Qwen2.5-1.5B + unit test execution...", flush=True)
    recv = LLMWrapper("qwen")
    rng = random.Random(args.seed + 77)
    shuf_idxs = list(range(len(problems)))
    rng.shuffle(shuf_idxs)
    for i in range(len(shuf_idxs)):
        if shuf_idxs[i] == i:
            shuf_idxs[i] = (i + 1) % len(shuf_idxs)

    def to_dev(kv):
        return ([k.to(dev) for k in kv[0]], [v.to(dev) for v in kv[1]], True)

    modes = [
        "smollm_k64_neuralese",
        "tinyllama_0shot_k64_neuralese",
        "olmo2_0shot_k64_neuralese",
        "shuffled_kv_control",
        "eng128_baseline",
        "verbatim_ceiling",
        "fusion_w1_smollm_desc_only",
        "fusion_w2_tinyllama_ex_only",
        "fusion_2worker_smol_plus_tiny",
    ]
    passes: Dict[str, List[float]] = {m: [] for m in modes}
    gen_ms: Dict[str, List[float]] = {m: [] for m in modes}
    samples = []

    for i, p in enumerate(problems):
        hdr = p["header"]
        tests = p["eval_tests"]

        runs = {
            "smollm_k64_neuralese": lambda: greedy_generate_from_kv(recv, [to_dev(smol_full_kvs[i])], hdr, args.max_new_tokens),
            "tinyllama_0shot_k64_neuralese": lambda: greedy_generate_from_kv(recv, [to_dev(tiny_full_kvs[i])], hdr, args.max_new_tokens),
            "olmo2_0shot_k64_neuralese": lambda: greedy_generate_from_kv(recv, [to_dev(olmo_full_kvs[i])], hdr, args.max_new_tokens),
            "shuffled_kv_control": lambda: greedy_generate_from_kv(recv, [to_dev(smol_full_kvs[shuf_idxs[i]])], hdr, args.max_new_tokens),
            "eng128_baseline": lambda: greedy_generate_from_text(recv, eng128_msgs[i], hdr, args.max_new_tokens),
            "verbatim_ceiling": lambda: greedy_generate_from_text(recv, full_specs[i], hdr, args.max_new_tokens),
            "fusion_w1_smollm_desc_only": lambda: greedy_generate_from_kv(recv, [to_dev(smol_desc_kvs[i])], hdr, args.max_new_tokens),
            "fusion_w2_tinyllama_ex_only": lambda: greedy_generate_from_kv(recv, [to_dev(tiny_ex_kvs[i])], hdr, args.max_new_tokens),
            "fusion_2worker_smol_plus_tiny": lambda: greedy_generate_from_kv(
                recv, [to_dev(smol_desc_kvs[i]), to_dev(tiny_ex_kvs[i])], hdr, args.max_new_tokens
            ),
        }

        row_sample = {"task_id": p["task_id"], "prompt": p["prompt"], "header": hdr.strip()} if i < 5 else None
        for m in modes:
            gen_txt, ms = runs[m]()
            code = clean_generated_body(hdr, gen_txt)
            ok = run_unit_tests(code, tests)
            passes[m].append(1.0 if ok else 0.0)
            gen_ms[m].append(ms)
            if row_sample is not None and m in ("smollm_k64_neuralese", "tinyllama_0shot_k64_neuralese", "fusion_2worker_smol_plus_tiny", "eng128_baseline"):
                row_sample[m] = {"passed": ok, "code": code}
        if row_sample is not None:
            samples.append(row_sample)

        if (i + 1) % 25 == 0 or (i + 1) == len(problems):
            print(
                f"  [Gen Eval {i+1:3d}/{len(problems)}] "
                f"SmolKV={100*np.mean(passes['smollm_k64_neuralese']):5.1f}% | "
                f"TinyKV={100*np.mean(passes['tinyllama_0shot_k64_neuralese']):5.1f}% | "
                f"OLMoKV={100*np.mean(passes['olmo2_0shot_k64_neuralese']):5.1f}% | "
                f"Shuf={100*np.mean(passes['shuffled_kv_control']):4.1f}% | "
                f"Eng128={100*np.mean(passes['eng128_baseline']):5.1f}% | "
                f"Verb={100*np.mean(passes['verbatim_ceiling']):5.1f}% | "
                f"Fusion(W1={100*np.mean(passes['fusion_w1_smollm_desc_only']):4.1f}%, "
                f"W2={100*np.mean(passes['fusion_w2_tinyllama_ex_only']):4.1f}%, "
                f"W1+W2={100*np.mean(passes['fusion_2worker_smol_plus_tiny']):4.1f}%)",
                flush=True,
            )

    summary = {}
    print(f"\n=== TRUE GENERATIVE MBPP pass@1 Results (n={len(problems)}, Stripped `def f0(...)`) ===", flush=True)
    for m in modes:
        mean, lo, hi = bootstrap_ci(passes[m], seed=args.seed)
        summary[m] = {
            "pass1_pct": round(100.0 * mean, 2),
            "ci95": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
            "qwen_gen_ms": round(float(np.mean(gen_ms[m])), 1),
        }
        print(f"  {m:32s}: {summary[m]['pass1_pct']:5.2f}% {summary[m]['ci95']} | qwen_gen={summary[m]['qwen_gen_ms']} ms", flush=True)

    out = {
        "config": vars(args),
        "worker_encode_ms": {
            "smollm_k64": round(smol_ms, 1),
            "tinyllama_k64": round(tiny_ms, 1),
            "olmo2_k64": round(olmo_ms, 1),
            "smollm_eng128_decode": round(eng128_worker_ms, 1),
        },
        "results": summary,
        "paired_diffs_pct": {
            "smol_kv_vs_shuffled": [round(100.0 * x, 2) for x in paired_bootstrap_diff(passes["smollm_k64_neuralese"], passes["shuffled_kv_control"], seed=args.seed)],
            "tiny_kv_vs_shuffled": [round(100.0 * x, 2) for x in paired_bootstrap_diff(passes["tinyllama_0shot_k64_neuralese"], passes["shuffled_kv_control"], seed=args.seed)],
            "olmo_kv_vs_shuffled": [round(100.0 * x, 2) for x in paired_bootstrap_diff(passes["olmo2_0shot_k64_neuralese"], passes["shuffled_kv_control"], seed=args.seed)],
            "fusion_vs_w1_desc_only": [round(100.0 * x, 2) for x in paired_bootstrap_diff(passes["fusion_2worker_smol_plus_tiny"], passes["fusion_w1_smollm_desc_only"], seed=args.seed)],
            "fusion_vs_w2_ex_only": [round(100.0 * x, 2) for x in paired_bootstrap_diff(passes["fusion_2worker_smol_plus_tiny"], passes["fusion_w2_tinyllama_ex_only"], seed=args.seed)],
        },
        "qualitative_samples": samples,
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved generative eval results to {args.out_json} in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
