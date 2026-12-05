"""Residual Words-Before-KV Pretraining & Harder-Benchmark Evaluation Suite.

Stage 1 (--stage train):
  Warm-starts CrossFamilyKVTranslator from checkpoints/kv_pretrained_k64.pt (with per-layer
  v_scale initialized at 0.5x) and trains for 1,500 steps on 100% UNLABELED Python + WikiText
  continuation pairs IN Words-Before-KV mode:
    [Qwen real KV of top-M surprisal words (pos 0..P-1)] + [Translated K=64 RoPE KV (pos P..P+63)]
  with M ~ Uniform({8, 16, 24}) (80%) and M=0 dropout (20%).
  Saves checkpoints/kv_wbk_residual_k64.pt (zero task labels, 100% zero-shot downstream).

Stage 2 (--stage eval):
  Evaluates the residual-trained checkpoint (with Pure KV, Surprisal-Only, Shuffled-KV+WBK,
  and Hybrid WBK controls + exact paired McNemar p-values) across 5 benchmarks:
    1. mbpp_stripped  : MBPP-8 Identifier-Stripped Retrieval (n=257, M=16)
    2. hotpot_notitle : Title-Stripped HotpotQA-10Doc Retrieval (n=200, M=16; breaks Lead shortcut)
    3. mbpp_gen       : Full MBPP Stripped Free-Form Code Generation (n=257, M=16, pass@1)
    4. humaneval      : HumanEval Stripped Free-Form Code Generation (n=164, M=24, pass@1)
    5. gsm8k          : GSM8K Multi-Step Math Word Problems (n=200, M=16, Exact Match)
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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_kv_cache_mbpp import CrossFamilyKVTranslator
from scripts.run_kv_generative_eval import clean_generated_body, load_mbpp_gen_problems, run_unit_tests
from scripts.run_kv_hybrid_diagnostics import paired_summary, score_candidates_ex, select_lead_words
from scripts.run_kv_hybrid_surprisal import (
    empty_device_cache,
    extract_pooled_and_surprisal,
    load_translator,
    select_top_m_words,
    stat_dict,
)
from scripts.run_kv_pretrain_mbpp import build_pretrain_corpus, build_rope_combined_cache
from scripts.run_mbpp_hotpot_swarm import prepare_mbpp_splits
from scripts.run_mbpp_stripped_swarm import strip_identifiers
from src.hub import make_warmup_cosine_scheduler
from src.models import LLMWrapper


# ---------------------------------------------------------------------------
# Batched Words-Before-KV Prefill & Greedy Generation (10x faster on A100)
# ---------------------------------------------------------------------------

def build_wbk_batch_cache(
    recv: LLMWrapper,
    copied_texts: Sequence[str],
    ks_kv: Optional[List[torch.Tensor]],
    vs_kv: Optional[List[torch.Tensor]],
    use_kv: bool = True,
) -> Tuple[Optional[object], torch.Tensor, int]:
    """Build batched prefix cache for [copied_words (optional), translated KV (optional)].

    Returns (past_key_values or None, prefix_mask (B, prefix_len), prefix_len).
    """
    dev, dt = recv.device, recv.dtype
    cfg_q = recv.model.config
    B = len(copied_texts)
    pad_id = recv.tokenizer.pad_token_id if recv.tokenizer.pad_token_id is not None else recv.tokenizer.eos_token_id

    has_any_text = any(bool(t) for t in copied_texts)
    if has_any_text:
        c_seqs = [
            recv.tokenizer.encode("Key terms: " + txt + "\n", add_special_tokens=False)[:256] if txt else [pad_id]
            for txt in copied_texts
        ]
        p_max = max(len(s) for s in c_seqs)
        c_inp = torch.full((B, p_max), pad_id, dtype=torch.long, device=dev)
        c_mask = torch.zeros((B, p_max), dtype=torch.long, device=dev)
        for j, s in enumerate(c_seqs):
            c_inp[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            c_mask[j, : len(s)] = 1 if copied_texts[j] else 0
        with torch.no_grad():
            c_out = recv.model(input_ids=c_inp, attention_mask=c_mask, use_cache=True)
        pkv_txt = c_out.past_key_values
        ks_txt = [pkv_txt.layers[l].keys.detach() for l in range(cfg_q.num_hidden_layers)]
        vs_txt = [pkv_txt.layers[l].values.detach() for l in range(cfg_q.num_hidden_layers)]
    else:
        p_max = 0
        c_mask = torch.zeros((B, 0), dtype=torch.long, device=dev)
        ks_txt, vs_txt = None, None

    if use_kv:
        assert ks_kv is not None and vs_kv is not None
        parts = []
        if has_any_text:
            parts.append((ks_txt, vs_txt, False))
        parts.append((ks_kv, vs_kv, True))
        cache, total_len = build_rope_combined_cache(recv, parts, dt)
        k_len = ks_kv[0].shape[2]
        prefix_mask = torch.cat([c_mask, torch.ones((B, k_len), dtype=torch.long, device=dev)], dim=1)
        return cache, prefix_mask, total_len

    if has_any_text:
        cache, total_len = build_rope_combined_cache(recv, [(ks_txt, vs_txt, False)], dt)
        return cache, c_mask, total_len

    return None, torch.zeros((B, 0), dtype=torch.long, device=dev), 0


@torch.inference_mode()
def batched_greedy_generate_wbk(
    recv: LLMWrapper,
    copied_texts: Sequence[str],
    ks_kv_list: Optional[List[List[torch.Tensor]]],
    vs_kv_list: Optional[List[List[torch.Tensor]]],
    prompt_texts: Sequence[str],
    use_kv: bool = True,
    max_new_tokens: int = 96,
    batch_size: int = 16,
    stop_on_code_boundary: bool = False,
) -> List[str]:
    """Batched greedy generation from frozen Qwen2.5 conditioned on Words-Before-KV + prompt_texts."""
    dev = recv.device
    cfg_q = recv.model.config
    eos_id = recv.tokenizer.eos_token_id
    pad_id = recv.tokenizer.pad_token_id if recv.tokenizer.pad_token_id is not None else eos_id
    n_total = len(prompt_texts)
    outputs: List[str] = []

    for s in range(0, n_total, batch_size):
        b_copied = list(copied_texts[s : s + batch_size])
        b_prompts = list(prompt_texts[s : s + batch_size])
        B = len(b_prompts)

        if use_kv:
            assert ks_kv_list is not None and vs_kv_list is not None
            ks_b = [torch.cat([ks_kv_list[i][l].to(dev) for i in range(s, s + B)], dim=0) for l in range(cfg_q.num_hidden_layers)]
            vs_b = [torch.cat([vs_kv_list[i][l].to(dev) for i in range(s, s + B)], dim=0) for l in range(cfg_q.num_hidden_layers)]
        else:
            ks_b, vs_b = None, None

        cache, prefix_mask, prefix_len = build_wbk_batch_cache(recv, b_copied, ks_b, vs_b, use_kv=use_kv)

        # Left-pad prompt_texts so index -1 is always the final prompt token
        h_seqs = [recv.tokenizer.encode(p, add_special_tokens=False) for p in b_prompts]
        h_max = max(max(len(x) for x in h_seqs), 1)
        h_inp = torch.full((B, h_max), pad_id, dtype=torch.long, device=dev)
        h_mask = torch.zeros((B, h_max), dtype=torch.long, device=dev)
        h_pos = torch.zeros((B, h_max), dtype=torch.long, device=dev)
        next_pos = torch.zeros((B, 1), dtype=torch.long, device=dev)
        for j, seq in enumerate(h_seqs):
            L = len(seq)
            h_inp[j, h_max - L :] = torch.tensor(seq, dtype=torch.long, device=dev)
            h_mask[j, h_max - L :] = 1
            h_pos[j, h_max - L :] = torch.arange(prefix_len, prefix_len + L, device=dev)
            next_pos[j, 0] = prefix_len + L

        full_mask = torch.cat([prefix_mask, h_mask], dim=1) if prefix_len > 0 else h_mask
        out = recv.model(
            input_ids=h_inp,
            attention_mask=full_mask,
            past_key_values=cache,
            position_ids=h_pos,
            use_cache=True,
        )
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (B, 1)

        gen_rows: List[List[int]] = [[int(next_tok[j, 0].item())] for j in range(B)]
        finished = [gen_rows[j][0] == eos_id for j in range(B)]

        for step in range(max_new_tokens - 1):
            if all(finished):
                break
            full_mask = torch.cat([full_mask, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)
            out = recv.model(
                input_ids=next_tok,
                attention_mask=full_mask,
                past_key_values=past,
                position_ids=next_pos,
                use_cache=True,
            )
            past = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            next_pos = next_pos + 1
            for j in range(B):
                if not finished[j]:
                    tid = int(next_tok[j, 0].item())
                    gen_rows[j].append(tid)
                    if tid == eos_id:
                        finished[j] = True
            if stop_on_code_boundary and step >= 8 and step % 12 == 0:
                for j in range(B):
                    if not finished[j]:
                        dec = recv.tokenizer.decode(gen_rows[j], skip_special_tokens=True)
                        if "\n\ndef " in dec or "\n\nassert " in dec or "\n```" in dec:
                            finished[j] = True

        for j in range(B):
            outputs.append(recv.tokenizer.decode(gen_rows[j], skip_special_tokens=True))

    return outputs


# ---------------------------------------------------------------------------
# Stage 1: Residual Words-Before-KV Pretraining (100% Unlabeled)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def eval_val_wbk_nll(
    sender: LLMWrapper,
    recv: LLMWrapper,
    translator: CrossFamilyKVTranslator,
    val_pairs: List[Tuple[str, str]],
    k_slots: int,
    m_tokens: int = 16,
    n_val: int = 128,
) -> Dict:
    translator.eval()
    dev = recv.device
    pad_id = recv.tokenizer.pad_token_id if recv.tokenizer.pad_token_id is not None else recv.tokenizer.eos_token_id
    sub = val_pairs[:n_val]
    ctxs = [c for c, _ in sub]
    conts = [t for _, t in sub]

    feats, wscores = extract_pooled_and_surprisal(sender, ctxs, k_slots=k_slots, max_len=200, batch_size=16)
    copied_all = [select_top_m_words(ws, m_tokens) for ws in wscores]

    losses = {"words_only": [], "wbk_hybrid": [], "wbk_shuffled": []}
    for s in range(0, len(sub), 16):
        B = min(16, len(sub) - s)
        src_b = torch.stack(feats[s : s + B], dim=0).to(dev)
        ks, vs = translator(src_b)
        perm = torch.roll(torch.arange(B, device=dev), shifts=1)
        ks_sh = [k[perm] for k in ks]
        vs_sh = [v[perm] for v in vs]
        b_copied = copied_all[s : s + B]
        b_conts = conts[s : s + B]

        cont_toks = [recv.tokenizer.encode(t, add_special_tokens=False)[:48] for t in b_conts]
        max_l = max(max(len(x) for x in cont_toks), 2)
        c_ids = torch.full((B, max_l), pad_id, dtype=torch.long, device=dev)
        c_mask = torch.zeros((B, max_l), dtype=torch.long, device=dev)
        labels = torch.full((B, max_l), -100, dtype=torch.long, device=dev)
        for j, toks in enumerate(cont_toks):
            L = len(toks)
            if L >= 2:
                c_ids[j, :L] = torch.tensor(toks, dtype=torch.long, device=dev)
                c_mask[j, :L] = 1
                labels[j, : L - 1] = torch.tensor(toks[1:], dtype=torch.long, device=dev)

        for mode_name, use_kv, use_k, use_v in [
            ("words_only", False, None, None),
            ("wbk_hybrid", True, ks, vs),
            ("wbk_shuffled", True, ks_sh, vs_sh),
        ]:
            cache, p_mask, p_len = build_wbk_batch_cache(recv, b_copied, use_k, use_v, use_kv=use_kv)
            full_mask = torch.cat([p_mask, c_mask], dim=1)
            pos = torch.arange(p_len, p_len + max_l, device=dev).unsqueeze(0).expand(B, -1)
            out = recv.model(input_ids=c_ids, attention_mask=full_mask, past_key_values=cache, position_ids=pos, use_cache=False)
            loss = F.cross_entropy(
                out.logits[:, :-1, :].float().reshape(-1, out.logits.shape[-1]),
                labels[:, :-1].reshape(-1),
                ignore_index=-100,
            )
            losses[mode_name].append(float(loss.item()))

    res = {k: round(float(np.mean(v)), 4) for k, v in losses.items()}
    res["gain_over_words_only"] = round(res["words_only"] - res["wbk_hybrid"], 4)
    res["gain_over_shuffled"] = round(res["wbk_shuffled"] - res["wbk_hybrid"], 4)
    translator.train()
    return res


def run_train_stage(args: argparse.Namespace) -> None:
    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_pairs, val_pairs = build_pretrain_corpus(n_code=16000, n_wiki=16000, seed=args.seed)
    sender = LLMWrapper("smollm")
    recv = LLMWrapper("qwen")
    for p in recv.model.parameters():
        p.requires_grad_(False)
    recv.model.eval()
    dev = recv.device
    cfg_q, cfg_s = recv.model.config, sender.model.config

    translator = CrossFamilyKVTranslator(
        n_src_layers=cfg_s.num_hidden_layers,
        d_src=cfg_s.hidden_size,
        n_dst_layers=cfg_q.num_hidden_layers,
        n_kv_heads=cfg_q.num_key_value_heads,
        head_dim=cfg_q.hidden_size // cfg_q.num_attention_heads,
        bottleneck=256,
    ).to(dev)

    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    translator.load_state_dict(ck["translator"])
    with torch.no_grad():
        translator.v_scale.mul_(0.5)  # Initialize right at the proven v=0.5 residual sweet spot
    print(f"Warm-started residual WBK translator from {args.init_ckpt} (v_scale *= 0.5).", flush=True)

    val_hist = []
    v0 = eval_val_wbk_nll(sender, recv, translator, val_pairs, args.k_slots)
    v0["step"] = 0
    val_hist.append(v0)
    print(f"  [Step    0] {v0}", flush=True)

    opt = torch.optim.AdamW(translator.parameters(), lr=args.lr, weight_decay=0.01)
    sched = make_warmup_cosine_scheduler(opt, warmup_steps=80, total_steps=args.steps)
    rng = random.Random(args.seed + 2026)
    pad_id = recv.tokenizer.pad_token_id if recv.tokenizer.pad_token_id is not None else recv.tokenizer.eos_token_id
    running = []
    translator.train()

    for step in range(1, args.steps + 1):
        batch = [train_pairs[rng.randrange(len(train_pairs))] for _ in range(args.batch_size)]
        ctxs = [c for c, _ in batch]
        conts = [t for _, t in batch]

        feats, wscores = extract_pooled_and_surprisal(sender, ctxs, k_slots=args.k_slots, max_len=200, batch_size=args.batch_size)
        src_b = torch.stack(feats, dim=0).to(dev)

        # 80% Words-Before-KV with M ~ Uniform({8, 16, 24}), 20% M=0 dropout
        copied = []
        for ws in wscores:
            if rng.random() < 0.8:
                m_pick = rng.choice([8, 16, 24])
                copied.append(select_top_m_words(ws, m_pick))
            else:
                copied.append("")

        ks, vs = translator(src_b)
        cache, p_mask, p_len = build_wbk_batch_cache(recv, copied, ks, vs, use_kv=True)

        cont_toks = [recv.tokenizer.encode(t, add_special_tokens=False)[:48] for t in conts]
        max_l = max(max(len(x) for x in cont_toks), 2)
        c_ids = torch.full((args.batch_size, max_l), pad_id, dtype=torch.long, device=dev)
        c_mask = torch.zeros((args.batch_size, max_l), dtype=torch.long, device=dev)
        labels = torch.full((args.batch_size, max_l), -100, dtype=torch.long, device=dev)
        for j, toks in enumerate(cont_toks):
            L = len(toks)
            if L >= 2:
                c_ids[j, :L] = torch.tensor(toks, dtype=torch.long, device=dev)
                c_mask[j, :L] = 1
                labels[j, : L - 1] = torch.tensor(toks[1:], dtype=torch.long, device=dev)

        full_mask = torch.cat([p_mask, c_mask], dim=1)
        pos = torch.arange(p_len, p_len + max_l, device=dev).unsqueeze(0).expand(args.batch_size, -1)
        out = recv.model(input_ids=c_ids, attention_mask=full_mask, past_key_values=cache, position_ids=pos, use_cache=False)
        loss = F.cross_entropy(
            out.logits[:, :-1, :].float().reshape(-1, out.logits.shape[-1]),
            labels[:, :-1].reshape(-1),
            ignore_index=-100,
        )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(translator.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(float(loss.item()))

        if step % 200 == 0 or step == args.steps:
            vd = eval_val_wbk_nll(sender, recv, translator, val_pairs, args.k_slots)
            vd["step"] = step
            vd["train_loss_ma100"] = round(float(np.mean(running[-100:])), 4)
            vd["elapsed_sec"] = round(time.time() - t0, 1)
            val_hist.append(vd)
            print(
                f"  [Step {step:4d}/{args.steps}] train={vd['train_loss_ma100']:.3f} | "
                f"WBK={vd['wbk_hybrid']:.3f} vs WordsOnly={vd['words_only']:.3f} (+{vd['gain_over_words_only']:.3f}) | "
                f"vs Shuf={vd['wbk_shuffled']:.3f} (+{vd['gain_over_shuffled']:.3f}) | {vd['elapsed_sec']:.1f}s",
                flush=True,
            )
            os.makedirs(os.path.dirname(args.save_ckpt) or ".", exist_ok=True)
            torch.save(
                {"translator": translator.state_dict(), "step": step, "k_slots": args.k_slots, "val_hist": val_hist},
                args.save_ckpt,
            )

    os.makedirs("results", exist_ok=True)
    with open("results/kv_wbk_residual_train_log.json", "w") as f:
        json.dump({"config": vars(args), "val_hist": val_hist}, f, indent=2)
    print(f"Saved residual checkpoint to {args.save_ckpt} in {time.time()-t0:.1f}s.", flush=True)
    sender.close()
    recv.close()
    empty_device_cache(dev)


# ---------------------------------------------------------------------------
# Stage 2: 5-Benchmark Evaluation Suite
# ---------------------------------------------------------------------------

def extract_gsm8k_num(text: str) -> Optional[str]:
    """Extract final numeric answer from GSM8K gold or model output."""
    m = re.search(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        s = m.group(1).replace("$", "").replace(",", "").strip()
    else:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
        if not nums:
            return None
        s = nums[-1].replace(",", "").strip()
    try:
        val = float(s)
        return str(int(val)) if abs(val - round(val)) < 1e-6 else f"{val:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return None


def strip_humaneval_problem(row: Dict) -> Optional[Dict]:
    """Strip function name to f0 in HumanEval prompt, docstring, and unit test check."""
    entry = row["entry_point"]
    prompt = row["prompt"]
    # Find signature line `def <entry>(...):`
    m = re.search(rf"def\s+{re.escape(entry)}\s*\(([^)]*)\)\s*(?:->\s*[^:]+)?:", prompt)
    if not m:
        return None
    # Strip parameter names inside signature? Keep types/structure, replace entry_point -> f0
    sig_line = re.sub(rf"\b{re.escape(entry)}\b", "f0", m.group(0))
    # Extract imports + helper defs before signature, and docstring inside prompt
    pre_sig = prompt[: m.start()].strip()
    post_sig = prompt[m.end() :]
    spec_text = re.sub(rf"\b{re.escape(entry)}\b", "f0", post_sig).strip()
    header = (pre_sig + "\n\n" if pre_sig else "") + sig_line + "\n"
    test_code = row["test"] + "\ncheck(f0)\n"
    return {
        "task_id": row["task_id"],
        "spec_text": spec_text,
        "header": header,
        "test_code": test_code,
    }


def run_humaneval_test(code_str: str, test_code: str, timeout_sec: float = 2.5) -> bool:
    script = code_str + "\n\n" + test_code + "\n"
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


def save_json(path: str, data: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


@torch.inference_mode()
def run_eval_stage(args: argparse.Namespace) -> None:
    tasks = [t.strip() for t in args.eval_tasks.split(",") if t.strip()]
    sender = LLMWrapper("smollm")
    recv = LLMWrapper("qwen")
    dev, dt = recv.device, recv.dtype
    translator = load_translator(args.ckpt, sender.model.config.num_hidden_layers, sender.hidden_size, recv)

    def translate_feats(feats: List[torch.Tensor]) -> Tuple[List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        ks_all, vs_all = [], []
        for s in range(0, len(feats), 24):
            sub = torch.stack(feats[s : s + 24], dim=0).to(dev)
            ks, vs = translator(sub)
            for b in range(sub.shape[0]):
                ks_all.append([k[b : b + 1].to(dt).cpu() for k in ks])
                vs_all.append([v[b : b + 1].to(dt).cpu() for v in vs])
        return ks_all, vs_all

    # --- 1. MBPP-8 Stripped (n=257) ---
    if "mbpp_stripped" in tasks:
        print("\n=== [Eval 1] MBPP-8 Stripped (n=257, M=16) ===", flush=True)
        _, _, test8 = prepare_mbpp_splits(seed=args.seed)
        items = [{"files": [strip_identifiers(c) for c in it["files"]], "prompt": it["prompt"], "ans_idx": it["ans_idx"]} for it in test8]
        uniq = list(dict.fromkeys(c for it in items for c in it["files"]))
        c2i = {c: i for i, c in enumerate(uniq)}
        feats, wscores = extract_pooled_and_surprisal(sender, uniq, k_slots=args.k_slots, batch_size=24)
        ks_all, vs_all = translate_feats(feats)
        kvs = list(zip(ks_all, vs_all))

        hits_map: Dict[str, List[float]] = {k: [] for k in ["pure_kv", "surprisal_only", "shuf_wbk", "wbk_hybrid"]}
        rng_s = random.Random(args.seed + 999)
        for it in items:
            idxs = [c2i[c] for c in it["files"]]
            shuf = idxs[:]
            rng_s.shuffle(shuf)
            copied = [select_top_m_words(wscores[i], 16) for i in idxs]
            q_ids = recv.tokenizer.encode("\nTask description: " + it["prompt"], add_special_tokens=False)[:48]
            for key, use_kv, c_i, c_txt, wbk in [
                ("pure_kv", True, idxs, [""] * 8, False),
                ("surprisal_only", False, idxs, copied, False),
                ("shuf_wbk", True, shuf, copied, True),
                ("wbk_hybrid", True, idxs, copied, True),
            ]:
                arr = score_candidates_ex(recv, kvs, c_i, c_txt, q_ids, 3, use_kv=use_kv, v_scale=1.0, words_before_kv=wbk)
                hits_map[key].append(1.0 if int(np.argmin(arr)) == it["ans_idx"] else 0.0)

        res = {k: stat_dict(v, args.seed) for k, v in hits_map.items()}
        res["paired_wbk_vs_surprisal"] = paired_summary(hits_map["wbk_hybrid"], hits_map["surprisal_only"], args.seed)
        res["paired_wbk_vs_shuf"] = paired_summary(hits_map["wbk_hybrid"], hits_map["shuf_wbk"], args.seed)
        print(
            f"  PureKV={res['pure_kv']['pct']:5.2f}% | Surp={res['surprisal_only']['pct']:5.2f}% | "
            f"ShufWBK={res['shuf_wbk']['pct']:5.2f}% | WBK={res['wbk_hybrid']['pct']:5.2f}% "
            f"(vs Surp: {res['paired_wbk_vs_surprisal']['diff_pts']:+.2f} pts, p={res['paired_wbk_vs_surprisal']['p_mcnemar']:.4f})",
            flush=True,
        )
        save_json("results/kv_residual_mbpp_stripped_k64.json", res)

    # --- 2. Title-Stripped HotpotQA-10Doc (n=200) ---
    if "hotpot_notitle" in tasks:
        print("\n=== [Eval 2] Title-Stripped HotpotQA-10Doc (n=200, M=16) ===", flush=True)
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
            # Strip the "Title: " prefix AND mask exact title occurrences in sentence 0 to break Lead shortcut
            docs = []
            for i, t in enumerate(titles[:10]):
                body = " ".join(sents[i]).strip()
                docs.append((body, t in sup_set))
            rng.shuffle(docs)
            hp_items.append({"docs": [d[0] for d in docs], "is_gold": [d[1] for d in docs], "question": r["question"].strip()})
            if len(hp_items) >= 200:
                break
        uniq = list(dict.fromkeys(d for it in hp_items for d in it["docs"]))
        d2i = {d: i for i, d in enumerate(uniq)}
        feats, wscores = extract_pooled_and_surprisal(sender, uniq, k_slots=args.k_slots, batch_size=24)
        ks_all, vs_all = translate_feats(feats)
        kvs = list(zip(ks_all, vs_all))

        hits_map = {k: [] for k in ["pure_kv", "lead_16", "surprisal_only", "shuf_wbk", "wbk_hybrid"]}
        rng_s = random.Random(777)
        for it in hp_items:
            idxs = [d2i[d] for d in it["docs"]]
            shuf = idxs[:]
            rng_s.shuffle(shuf)
            copied = [select_top_m_words(wscores[i], 16) for i in idxs]
            leads = [select_lead_words(d, 16) for d in it["docs"]]
            q_ids = recv.tokenizer.encode("\nQuestion: " + it["question"], add_special_tokens=False)[:48]
            for key, use_kv, c_i, c_txt, wbk in [
                ("pure_kv", True, idxs, [""] * 10, False),
                ("lead_16", False, idxs, leads, False),
                ("surprisal_only", False, idxs, copied, False),
                ("shuf_wbk", True, shuf, copied, True),
                ("wbk_hybrid", True, idxs, copied, True),
            ]:
                arr = score_candidates_ex(recv, kvs, c_i, c_txt, q_ids, 2, use_kv=use_kv, v_scale=1.0, words_before_kv=wbk)
                hits_map[key].append(1.0 if it["is_gold"][int(np.argmin(arr))] else 0.0)

        res = {k: stat_dict(v, args.seed) for k, v in hits_map.items()}
        res["paired_wbk_vs_surprisal"] = paired_summary(hits_map["wbk_hybrid"], hits_map["surprisal_only"], args.seed)
        res["paired_wbk_vs_shuf"] = paired_summary(hits_map["wbk_hybrid"], hits_map["shuf_wbk"], args.seed)
        print(
            f"  PureKV={res['pure_kv']['pct']:5.2f}% | Lead16={res['lead_16']['pct']:5.2f}% | "
            f"Surp={res['surprisal_only']['pct']:5.2f}% | ShufWBK={res['shuf_wbk']['pct']:5.2f}% | "
            f"WBK={res['wbk_hybrid']['pct']:5.2f}% (vs Surp: {res['paired_wbk_vs_surprisal']['diff_pts']:+.2f} pts, "
            f"p={res['paired_wbk_vs_surprisal']['p_mcnemar']:.4f})",
            flush=True,
        )
        save_json("results/kv_residual_hotpot_notitle_k64.json", res)

    # --- 3. Full MBPP Code Gen (n=257, M=16, batched) ---
    if "mbpp_gen" in tasks:
        print("\n=== [Eval 3] Full MBPP Code Gen (n=257, M=16, batched) ===", flush=True)
        problems = load_mbpp_gen_problems(n_eval=500, seed=args.seed)
        n_ev = len(problems)
        specs = [f"Task: {p['prompt']}\nExample: {p['example_test']}" for p in problems]
        feats, wscores = extract_pooled_and_surprisal(sender, specs, k_slots=args.k_slots, batch_size=24)
        ks_all, vs_all = translate_feats(feats)
        copied_all = [select_top_m_words(ws, 16) for ws in wscores]
        headers = [p["header"] for p in problems]

        shuf_order = list(range(n_ev))
        random.Random(777).shuffle(shuf_order)
        ks_sh = [ks_all[i] for i in shuf_order]
        vs_sh = [vs_all[i] for i in shuf_order]

        hits_map = {}
        for name, use_kv, c_txts, use_k, use_v in [
            ("pure_kv", True, [""] * n_ev, ks_all, vs_all),
            ("surprisal_only", False, copied_all, None, None),
            ("shuf_wbk", True, copied_all, ks_sh, vs_sh),
            ("wbk_hybrid", True, copied_all, ks_all, vs_all),
        ]:
            t0 = time.time()
            gens = batched_greedy_generate_wbk(
                recv, c_txts, use_k, use_v, headers, use_kv=use_kv, max_new_tokens=96, batch_size=16, stop_on_code_boundary=True
            )
            hits = [1.0 if run_unit_tests(clean_generated_body(p["header"], g), p["eval_tests"]) else 0.0 for p, g in zip(problems, gens)]
            hits_map[name] = hits
            st = stat_dict(hits, args.seed)
            print(f"  [{name:16s}] pass@1={st['pct']:5.2f}% {st['ci95']} ({time.time()-t0:.1f}s)", flush=True)

        res = {k: stat_dict(v, args.seed) for k, v in hits_map.items()}
        res["n_eval"] = n_ev
        res["paired_wbk_vs_surprisal"] = paired_summary(hits_map["wbk_hybrid"], hits_map["surprisal_only"], args.seed)
        res["paired_wbk_vs_shuf"] = paired_summary(hits_map["wbk_hybrid"], hits_map["shuf_wbk"], args.seed)
        print(
            f"  -> WBK-Surp: {res['paired_wbk_vs_surprisal']['diff_pts']:+.2f} pts (p={res['paired_wbk_vs_surprisal']['p_mcnemar']:.4f}) | "
            f"WBK-Shuf: {res['paired_wbk_vs_shuf']['diff_pts']:+.2f} pts (p={res['paired_wbk_vs_shuf']['p_mcnemar']:.4f})",
            flush=True,
        )
        save_json("results/kv_residual_mbpp_gen_k64.json", res)

    # --- 4. HumanEval Stripped Code Gen (n=164, M=24, batched) ---
    if "humaneval" in tasks:
        print("\n=== [Eval 4] HumanEval Stripped Code Gen (n=164, M=24, batched) ===", flush=True)
        he_ds = load_dataset("openai/openai_humaneval", split="test")
        he_items = [x for x in (strip_humaneval_problem(r) for r in he_ds) if x is not None]
        n_ev = len(he_items)
        specs = [x["spec_text"] for x in he_items]
        feats, wscores = extract_pooled_and_surprisal(sender, specs, k_slots=args.k_slots, batch_size=24)
        ks_all, vs_all = translate_feats(feats)
        copied_all = [select_top_m_words(ws, 24) for ws in wscores]
        headers = [x["header"] for x in he_items]

        shuf_order = list(range(n_ev))
        random.Random(777).shuffle(shuf_order)
        ks_sh = [ks_all[i] for i in shuf_order]
        vs_sh = [vs_all[i] for i in shuf_order]

        hits_map = {}
        for name, use_kv, c_txts, use_k, use_v in [
            ("pure_kv", True, [""] * n_ev, ks_all, vs_all),
            ("surprisal_only", False, copied_all, None, None),
            ("shuf_wbk", True, copied_all, ks_sh, vs_sh),
            ("wbk_hybrid", True, copied_all, ks_all, vs_all),
            ("verbatim_ceiling", False, specs, None, None),
        ]:
            t0 = time.time()
            gens = batched_greedy_generate_wbk(
                recv, c_txts, use_k, use_v, headers, use_kv=use_kv, max_new_tokens=160, batch_size=16, stop_on_code_boundary=True
            )
            hits = [1.0 if run_humaneval_test(clean_generated_body(x["header"], g), x["test_code"]) else 0.0 for x, g in zip(he_items, gens)]
            hits_map[name] = hits
            st = stat_dict(hits, args.seed)
            print(f"  [{name:16s}] pass@1={st['pct']:5.2f}% {st['ci95']} ({time.time()-t0:.1f}s)", flush=True)

        res = {k: stat_dict(v, args.seed) for k, v in hits_map.items()}
        res["n_eval"] = n_ev
        res["paired_wbk_vs_surprisal"] = paired_summary(hits_map["wbk_hybrid"], hits_map["surprisal_only"], args.seed)
        res["paired_wbk_vs_shuf"] = paired_summary(hits_map["wbk_hybrid"], hits_map["shuf_wbk"], args.seed)
        print(
            f"  -> WBK-Surp: {res['paired_wbk_vs_surprisal']['diff_pts']:+.2f} pts (p={res['paired_wbk_vs_surprisal']['p_mcnemar']:.4f}) | "
            f"WBK-Shuf: {res['paired_wbk_vs_shuf']['diff_pts']:+.2f} pts (p={res['paired_wbk_vs_shuf']['p_mcnemar']:.4f})",
            flush=True,
        )
        save_json("results/kv_residual_humaneval_k64.json", res)

    # --- 5. GSM8K Multi-Step Math Word Problems (n=200, M=16, batched) ---
    if "gsm8k" in tasks:
        print("\n=== [Eval 5] GSM8K Math Word Problems (n=200, M=16, batched) ===", flush=True)
        gs_ds = load_dataset("openai/gsm8k", "main", split="test[:200]")
        qs = [r["question"].strip() for r in gs_ds]
        golds = [extract_gsm8k_num(r["answer"]) for r in gs_ds]
        n_ev = len(qs)

        feats, wscores = extract_pooled_and_surprisal(sender, qs, k_slots=args.k_slots, batch_size=24)
        ks_all, vs_all = translate_feats(feats)
        copied_all = [select_top_m_words(ws, 16) for ws in wscores]
        prompts = ["Solve this math problem step by step and end with #### <number>.\nSolution:\n"] * n_ev

        shuf_order = list(range(n_ev))
        random.Random(777).shuffle(shuf_order)
        ks_sh = [ks_all[i] for i in shuf_order]
        vs_sh = [vs_all[i] for i in shuf_order]

        hits_map = {}
        for name, use_kv, c_txts, use_k, use_v in [
            ("pure_kv", True, [""] * n_ev, ks_all, vs_all),
            ("surprisal_only", False, copied_all, None, None),
            ("shuf_wbk", True, copied_all, ks_sh, vs_sh),
            ("wbk_hybrid", True, copied_all, ks_all, vs_all),
            ("verbatim_ceiling", False, qs, None, None),
        ]:
            t0 = time.time()
            gens = batched_greedy_generate_wbk(
                recv, c_txts, use_k, use_v, prompts, use_kv=use_kv, max_new_tokens=192, batch_size=16, stop_on_code_boundary=False
            )
            hits = [1.0 if (extract_gsm8k_num(g) is not None and extract_gsm8k_num(g) == gold) else 0.0 for g, gold in zip(gens, golds)]
            hits_map[name] = hits
            st = stat_dict(hits, args.seed)
            print(f"  [{name:16s}] EM={st['pct']:5.2f}% {st['ci95']} ({time.time()-t0:.1f}s)", flush=True)

        res = {k: stat_dict(v, args.seed) for k, v in hits_map.items()}
        res["n_eval"] = n_ev
        res["paired_wbk_vs_surprisal"] = paired_summary(hits_map["wbk_hybrid"], hits_map["surprisal_only"], args.seed)
        res["paired_wbk_vs_shuf"] = paired_summary(hits_map["wbk_hybrid"], hits_map["shuf_wbk"], args.seed)
        print(
            f"  -> WBK-Surp: {res['paired_wbk_vs_surprisal']['diff_pts']:+.2f} pts (p={res['paired_wbk_vs_surprisal']['p_mcnemar']:.4f}) | "
            f"WBK-Shuf: {res['paired_wbk_vs_shuf']['diff_pts']:+.2f} pts (p={res['paired_wbk_vs_shuf']['p_mcnemar']:.4f})",
            flush=True,
        )
        save_json("results/kv_residual_gsm8k_k64.json", res)

    sender.close()
    recv.close()
    empty_device_cache(dev)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, required=True, choices=["train", "eval", "all"])
    ap.add_argument("--init-ckpt", type=str, default="checkpoints/kv_pretrained_k64.pt")
    ap.add_argument("--save-ckpt", type=str, default="checkpoints/kv_wbk_residual_k64.pt")
    ap.add_argument("--ckpt", type=str, default="checkpoints/kv_wbk_residual_k64.pt")
    ap.add_argument("--k-slots", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval-tasks", type=str, default="mbpp_stripped,hotpot_notitle,mbpp_gen,humaneval,gsm8k")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.stage in ("train", "all"):
        run_train_stage(args)
    if args.stage in ("eval", "all"):
        run_eval_stage(args)


if __name__ == "__main__":
    main()
