"""RoPE-Aligned Cross-Family Layer-Wise KV-Cache Pretraining (SmolLM2-1.7B 24L -> Qwen2.5-1.5B 28L).

Fixes the two root causes from our initial 163-example KV test:
  1. Applies Qwen2.5's EXACT RoPE rotary position embeddings (`rotary_emb` + `apply_rotary_pos_emb`)
     to translated pre-RoPE K vectors at their exact global sequence positions in `DynamicCache`.
  2. Pretrains `CrossFamilyKVTranslator` on ~36,000 diverse Python code + WikiText-103 sequences
     (5,000 steps x batch_size=8 = 40,000 sequence updates, ~15 min on A100) using dense next-token
     continuation NLL through ALL 28 layers of 100% frozen Qwen2.5-1.5B.

Built-in 3-minute sanity gate: every 500 steps, logs held-out continuation NLL on 100 unseen
examples comparing:
  - `Translated_KV` (SmolLM2 -> RoPE-aligned 28L K=16 KV cache -> frozen Qwen2.5)
  - `Shuffled_KV`   (wrong document's translated KV cache — floor)
  - `True_Qwen_KV`  (frozen Qwen2.5's own full-text KV cache — oracle ceiling)

Then evaluates BOTH zero-shot AND after light 400-step MBPP-train MC calibration on:
  - Standard MBPP-8 (n=257 full sanitized test, 0 literal code words)
  - Identifier-Stripped MBPP-8 (`def f0(v0):`, n=257, 0 literal code words)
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
from datasets import load_dataset
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_adaptive_showdown import mbpp_user_suffix, split_chat_wrapper
from scripts.run_kv_cache_mbpp import CrossFamilyKVTranslator, extract_all_layer_pooled, precompute_text_kv
from scripts.run_mbpp_hotpot_swarm import prepare_mbpp_splits
from scripts.run_mbpp_stripped_swarm import strip_identifiers
from src.eval_utils import bootstrap_ci, paired_bootstrap_diff
from src.hub import make_warmup_cosine_scheduler
from src.models import LLMWrapper


def rotate_k_at_positions(
    recv: LLMWrapper, k_raw: torch.Tensor, start_pos: int
) -> torch.Tensor:
    """Apply Qwen2.5's exact RoPE to pre-RoPE keys k_raw of shape (B, H_kv, L, head_dim) at [start_pos..start_pos+L)."""
    B, _, L, _ = k_raw.shape
    pos = torch.arange(start_pos, start_pos + L, device=k_raw.device).unsqueeze(0).expand(B, -1)
    cos, sin = recv.model.model.rotary_emb(k_raw, pos)
    _, k_rot = apply_rotary_pos_emb(k_raw, k_raw, cos, sin)
    return k_rot


def build_rope_combined_cache(
    recv: LLMWrapper,
    parts: List[Tuple[List[torch.Tensor], List[torch.Tensor], bool]],
    dtype: torch.dtype,
) -> Tuple[DynamicCache, int]:
    """Concatenate parts = [(ks, vs, needs_rope), ...] into a DynamicCache with exact global RoPE!

    Note: precomputed Qwen text headers (`needs_rope=False`) were computed starting at pos=0,
    so we only keep `chat_pre` at pos=0 (`needs_rope=False`), and for translated segments
    (`needs_rope=True`) we apply exact global RoPE at their exact offset!
    """
    n_layers = len(parts[0][0])
    # Compute offsets once
    offsets = []
    cur = 0
    for ks, _, _ in parts:
        offsets.append(cur)
        cur += ks[0].shape[2]

    cache = DynamicCache()
    for l in range(n_layers):
        k_list, v_list = [], []
        for (ks, vs, needs_rope), off in zip(parts, offsets):
            k_l = ks[l].to(dtype)
            v_l = vs[l].to(dtype)
            if needs_rope:
                k_l = rotate_k_at_positions(recv, k_l, off)
            k_list.append(k_l)
            v_list.append(v_l)
        cache.update(torch.cat(k_list, dim=2), torch.cat(v_list, dim=2), l)
    return cache, cur


@torch.inference_mode()
def precompute_unrotated_header_kv(recv: LLMWrapper, text: str) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Compute Qwen2.5's KV cache for a short label string, then inverse-rotate K so it can be placed at any pos!"""
    ids = recv.tokenizer.encode(text, add_special_tokens=False)
    inp = torch.tensor([ids], dtype=torch.long, device=recv.device)
    out = recv.model(input_ids=inp, use_cache=True)
    pkv = out.past_key_values
    L = len(ids)
    pos = torch.arange(L, device=recv.device).unsqueeze(0)
    ks, vs = [], []
    for l in range(recv.model.config.num_hidden_layers):
        k_rot = pkv.layers[l].keys.detach().clone()
        v_l = pkv.layers[l].values.detach().clone()
        # Inverse RoPE: apply_rotary_pos_emb with (cos, -sin) recovers pre-RoPE K!
        cos, sin = recv.model.model.rotary_emb(k_rot, pos)
        _, k_unrot = apply_rotary_pos_emb(k_rot, k_rot, cos, -sin)
        ks.append(k_unrot)
        vs.append(v_l)
    return ks, vs


def build_pretrain_corpus(n_code: int = 16000, n_wiki: int = 16000, seed: int = 42) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Build (context_text, continuation_text) pairs from Python code instructions + WikiText-103."""
    rng = random.Random(seed)
    pairs: List[Tuple[str, str]] = []

    # 1. Python code -> instruction / explanation pairs (iamtarun/python_code_instructions_18k_alpaca)
    code_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    code_idxs = list(range(len(code_ds)))
    rng.shuffle(code_idxs)
    for i in code_idxs:
        code = (code_ds[i]["output"] or "").strip()
        inst = (code_ds[i]["instruction"] or "").strip()
        if len(code) < 30 or len(inst) < 15 or len(code) > 900:
            continue
        pairs.append((f"Code:\n{code}", f"\nTask description: {inst}"))
        if len(pairs) >= n_code:
            break

    # 2. WikiText-103 first-half -> second-half continuation pairs
    wiki_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:120000]")
    wiki_cnt = 0
    for row in wiki_ds:
        txt = row["text"].strip()
        if not txt or txt.startswith("=") or len(txt) < 220 or len(txt) > 1200:
            continue
        mid = len(txt) // 2
        sp = txt.find(" ", mid)
        if sp == -1 or sp < 80 or len(txt) - sp < 60:
            continue
        pairs.append((txt[:sp], txt[sp:]))
        wiki_cnt += 1
        if wiki_cnt >= n_wiki:
            break

    rng.shuffle(pairs)
    val_pairs = pairs[:120]
    train_pairs = pairs[120:]
    return train_pairs, val_pairs


@torch.inference_mode()
def extract_batch_src_pooled(
    sender: LLMWrapper, texts: List[str], k_slots: int, max_len: int = 200
) -> torch.Tensor:
    """On-the-fly batched frozen SmolLM2 extraction -> (B, 24, K, 2048) bfloat16 on GPU."""
    orig_side = sender.tokenizer.padding_side
    sender.tokenizer.padding_side = "right"
    if sender.tokenizer.pad_token_id is None:
        sender.tokenizer.pad_token_id = sender.tokenizer.eos_token_id
    try:
        enc = sender.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(sender.device)
        out = sender.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False)
        n_layers = len(out.hidden_states) - 1
        B = len(texts)
        lens = enc["attention_mask"].sum(dim=1).tolist()
        batch_out = torch.empty((B, n_layers, k_slots, sender.hidden_size), dtype=torch.bfloat16, device=sender.device)
        for i in range(B):
            L = max(1, int(lens[i]))
            # Stack all 24 layers (24, L, D) -> pool in 1 batched call!
            hs_i = torch.stack([out.hidden_states[l][i, :L, :] for l in range(1, n_layers + 1)], dim=0)  # (24, L, D)
            hp_i = F.adaptive_avg_pool1d(hs_i.float().transpose(1, 2), k_slots).transpose(1, 2)  # (24, K, D)
            batch_out[i] = hp_i.to(torch.bfloat16)
        return batch_out
    finally:
        sender.tokenizer.padding_side = orig_side


@torch.inference_mode()
def eval_val_continuation_nll(
    sender: LLMWrapper,
    recv: LLMWrapper,
    translator: CrossFamilyKVTranslator,
    val_pairs: List[Tuple[str, str]],
    k_slots: int,
) -> Dict[str, float]:
    """Sanity gate: compare Translated_KV vs Shuffled_KV vs True_Qwen_KV continuation NLL on unseen val."""
    dev, dt = recv.device, recv.dtype
    translator.eval()
    nlls_trans, nlls_shuf, nlls_true = [], [], []

    # Pre-extract all val src features
    val_ctxs = [c for c, _ in val_pairs]
    src_all = []
    for s in range(0, len(val_ctxs), 16):
        src_all.append(extract_batch_src_pooled(sender, val_ctxs[s : s + 16], k_slots))
    src_all = torch.cat(src_all, dim=0)  # (N, 24, K, 2048)

    for i, (ctx, cont) in enumerate(val_pairs):
        cont_ids = recv.tokenizer.encode(cont, add_special_tokens=False)[:48]
        if len(cont_ids) < 4:
            continue
        c_t = torch.tensor([cont_ids], dtype=torch.long, device=dev)

        # 1. Translated KV (aligned)
        ks, vs = translator(src_all[i : i + 1])
        cache, c_len = build_rope_combined_cache(recv, [(ks, vs, True)], dt)
        pos = torch.arange(c_len, c_len + len(cont_ids), device=dev).unsqueeze(0)
        out = recv.model(input_ids=c_t, past_key_values=cache, position_ids=pos, use_cache=False)
        loss_t = F.cross_entropy(out.logits[0, :-1, :].float(), c_t[0, 1:]).item()
        nlls_trans.append(loss_t)

        # 2. Shuffled KV (wrong doc)
        j = (i + 17) % len(val_pairs)
        ks_s, vs_s = translator(src_all[j : j + 1])
        cache_s, c_len_s = build_rope_combined_cache(recv, [(ks_s, vs_s, True)], dt)
        out_s = recv.model(input_ids=c_t, past_key_values=cache_s, position_ids=pos, use_cache=False)
        loss_s = F.cross_entropy(out_s.logits[0, :-1, :].float(), c_t[0, 1:]).item()
        nlls_shuf.append(loss_s)

        # 3. True Qwen full-text KV (oracle ceiling)
        ctx_ids = recv.tokenizer.encode(ctx, add_special_tokens=False)[:180]
        full_t = torch.tensor([ctx_ids + cont_ids], dtype=torch.long, device=dev)
        out_q = recv.model(input_ids=full_t, use_cache=False)
        p_len = len(ctx_ids)
        loss_q = F.cross_entropy(out_q.logits[0, p_len : p_len + len(cont_ids) - 1, :].float(), c_t[0, 1:]).item()
        nlls_true.append(loss_q)

    translator.train()
    return {
        "translated_kv_nll": round(float(np.mean(nlls_trans)), 4),
        "shuffled_kv_nll": round(float(np.mean(nlls_shuf)), 4),
        "true_qwen_kv_nll": round(float(np.mean(nlls_true)), 4),
        "nll_gain_over_shuffled": round(float(np.mean(nlls_shuf) - np.mean(nlls_trans)), 4),
    }


def eval_mbpp8_kv(
    name: str,
    sender: LLMWrapper,
    recv: LLMWrapper,
    translator: CrossFamilyKVTranslator,
    test8: List[Dict],
    pre_kv: Tuple[List[torch.Tensor], List[torch.Tensor]],
    hdr_kvs: List[Tuple[List[torch.Tensor], List[torch.Tensor]]],
    k_slots: int,
    seed: int = 42,
) -> Dict:
    dev, dt = recv.device, recv.dtype
    lbls8 = ["A", "B", "C", "D", "E", "F", "G", "H"]
    choice_ids_8 = torch.tensor([recv.tokenizer.encode(c, add_special_tokens=False)[0] for c in lbls8], dtype=torch.long, device=dev)

    uniq_te = list(dict.fromkeys(c for it in test8 for c in it["files"]))
    te_c2i = {c: i for i, c in enumerate(uniq_te)}
    te_feats = extract_all_layer_pooled(sender, uniq_te, k_slots=k_slots, batch_size=24)

    translator.eval()
    with torch.inference_mode():
        te_kvs = []
        for s in range(0, len(te_feats), 32):
            sub = torch.stack(te_feats[s : s + 32], dim=0).to(dev)
            ks, vs = translator(sub)
            for b in range(sub.shape[0]):
                te_kvs.append(([k[b : b + 1].to(dt).cpu() for k in ks], [v[b : b + 1].to(dt).cpu() for v in vs]))

        hits_kv, hits_shuf = [], []
        rng_shuf = random.Random(seed + 777)

        for it in test8:
            idxs = [te_c2i[c] for c in it["files"]]
            ans = it["ans_idx"]
            _, suf_ids = split_chat_wrapper(recv, mbpp_user_suffix(it["prompt"], lbls8))
            q_ids = torch.tensor([suf_ids], dtype=torch.long, device=dev)

            for is_shuf, h_list in [(False, hits_kv), (True, hits_shuf)]:
                use_idxs = idxs[:]
                if is_shuf:
                    rng_shuf.shuffle(use_idxs)
                parts = [(pre_kv[0], pre_kv[1], False)]
                for j, idx in enumerate(use_idxs):
                    parts.append((hdr_kvs[j][0], hdr_kvs[j][1], True))
                    ks_i, vs_i = te_kvs[idx]
                    parts.append(([k.to(dev) for k in ks_i], [v.to(dev) for v in vs_i], True))
                cache, c_len = build_rope_combined_cache(recv, parts, dt)
                pos = torch.arange(c_len, c_len + q_ids.shape[1], device=dev).unsqueeze(0)
                out = recv.model(input_ids=q_ids, past_key_values=cache, position_ids=pos, use_cache=False)
                pred = int(out.logits[0, -1, choice_ids_8].argmax().item())
                h_list.append(1.0 if pred == ans else 0.0)

    m_kv, lo_kv, hi_kv = bootstrap_ci(hits_kv, seed=seed)
    m_sh, lo_sh, hi_sh = bootstrap_ci(hits_shuf, seed=seed)
    diff_sh = [round(100.0 * x, 2) for x in paired_bootstrap_diff(hits_kv, hits_shuf, seed=seed)]
    print(
        f"  [{name}] RoPE_KV_Neuralese={100*m_kv:5.2f}% [{100*lo_kv:.2f}, {100*hi_kv:.2f}] | "
        f"Shuffled={100*m_sh:5.2f}% | diff={diff_sh}",
        flush=True,
    )
    return {
        "acc_pct": round(100.0 * m_kv, 2),
        "ci95": [round(100.0 * lo_kv, 2), round(100.0 * hi_kv, 2)],
        "shuffled_pct": round(100.0 * m_sh, 2),
        "paired_diff_vs_shuffled_pct": diff_sh,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k-slots", type=int, default=16)
    parser.add_argument("--pretrain-steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--calib-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-path", type=str, default="checkpoints/kv_pretrained_smol2qwen.pt")
    parser.add_argument("--out-json", type=str, default="results/kv_pretrain_mbpp.json")
    args = parser.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("Building Python code + WikiText-103 pretraining corpus...", flush=True)
    train_pairs, val_pairs = build_pretrain_corpus(n_code=16000, n_wiki=16000, seed=args.seed)
    print(f"Corpus ready: {len(train_pairs)} train pairs + {len(val_pairs)} held-out val pairs.", flush=True)

    print("Loading 100% frozen SmolLM2-1.7B (24L) and Qwen2.5-1.5B (28L)...", flush=True)
    sender = LLMWrapper("smollm")
    recv = LLMWrapper("qwen")
    for p in recv.model.parameters():
        p.requires_grad_(False)
    recv.model.eval()
    dev, dt = recv.device, recv.dtype

    # Measure Qwen's typical KV norms for clean init
    pre_ids, _ = split_chat_wrapper(recv, "\nTask: dummy")
    pre_str = recv.tokenizer.decode(pre_ids, skip_special_tokens=False)
    pre_kv = precompute_text_kv(recv, pre_str)
    init_k_norm = float(torch.stack([k.float().std() for k in pre_kv[0]]).mean().item())
    init_v_norm = float(torch.stack([v.float().std() for v in pre_kv[1]]).mean().item())

    lbls8 = ["A", "B", "C", "D", "E", "F", "G", "H"]
    hdr_kvs = [precompute_unrotated_header_kv(recv, f"File {lbls8[j]}: " if j == 0 else f"\nFile {lbls8[j]}: ") for j in range(8)]

    cfg_q = recv.model.config
    cfg_s = sender.model.config
    translator = CrossFamilyKVTranslator(
        n_src_layers=cfg_s.num_hidden_layers,
        d_src=cfg_s.hidden_size,
        n_dst_layers=cfg_q.num_hidden_layers,
        n_kv_heads=cfg_q.num_key_value_heads,
        head_dim=cfg_q.hidden_size // cfg_q.num_attention_heads,
        bottleneck=256,
        init_k_norm=init_k_norm,
        init_v_norm=init_v_norm,
    ).to(dev)
    print(f"CrossFamilyKVTranslator: {sum(p.numel() for p in translator.parameters()):,} params (K={args.k_slots} slots, RoPE-aligned).", flush=True)

    # Initial (Step 0) held-out sanity check
    val_hist = []
    v0 = eval_val_continuation_nll(sender, recv, translator, val_pairs, args.k_slots)
    v0["step"] = 0
    val_hist.append(v0)
    print(f"  [Sanity Gate Step    0] {v0}", flush=True)

    opt = torch.optim.AdamW(translator.parameters(), lr=8e-4, weight_decay=0.01)
    sched = make_warmup_cosine_scheduler(opt, warmup_steps=150, total_steps=args.pretrain_steps)
    rng = random.Random(args.seed)
    t_pre = time.time()
    translator.train()
    os.makedirs(os.path.dirname(os.path.abspath(args.ckpt_path)), exist_ok=True)

    pad_id = recv.tokenizer.pad_token_id if recv.tokenizer.pad_token_id is not None else recv.tokenizer.eos_token_id
    running_losses = []

    print(f"\n=== Pretraining RoPE-Aligned KV Translator ({args.pretrain_steps} steps x batch={args.batch_size}) ===", flush=True)
    for step in range(1, args.pretrain_steps + 1):
        batch = [train_pairs[rng.randrange(len(train_pairs))] for _ in range(args.batch_size)]
        ctxs = [c for c, _ in batch]
        conts = [t for _, t in batch]

        # 1. Batched frozen SmolLM2 extraction -> (B, 24, K, 2048)
        src_b = extract_batch_src_pooled(sender, ctxs, args.k_slots, max_len=200)
        # 2. Translate to pre-RoPE (K, V) across all 28 Qwen layers -> apply exact RoPE at [0..K)
        ks, vs = translator(src_b)
        cache, c_len = build_rope_combined_cache(recv, [(ks, vs, True)], dt)

        # 3. Tokenize continuation targets (right-padded) and run frozen Qwen2.5 attending to translated cache!
        cont_toks = [recv.tokenizer.encode(t, add_special_tokens=False)[:48] for t in conts]
        max_l = max(max(len(x) for x in cont_toks), 2)
        c_ids = torch.full((args.batch_size, max_l), pad_id, dtype=torch.long, device=dev)
        c_mask = torch.zeros((args.batch_size, c_len + max_l), dtype=torch.long, device=dev)
        c_mask[:, :c_len] = 1
        labels = torch.full((args.batch_size, max_l), -100, dtype=torch.long, device=dev)
        for b, toks in enumerate(cont_toks):
            L = len(toks)
            if L >= 2:
                c_ids[b, :L] = torch.tensor(toks, dtype=torch.long, device=dev)
                c_mask[b, c_len : c_len + L] = 1
                labels[b, : L - 1] = torch.tensor(toks[1:], dtype=torch.long, device=dev)

        pos = torch.arange(c_len, c_len + max_l, device=dev).unsqueeze(0).expand(args.batch_size, -1)
        out = recv.model(input_ids=c_ids, attention_mask=c_mask, past_key_values=cache, position_ids=pos, use_cache=False)
        loss = F.cross_entropy(out.logits[:, :-1, :].float().reshape(-1, out.logits.shape[-1]), labels[:, :-1].reshape(-1), ignore_index=-100)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(translator.parameters(), 1.0)
        opt.step()
        sched.step()
        running_losses.append(float(loss.item()))

        if step in (100, 300, 500, 1000, 1500, 2000, 2500, 3000, args.pretrain_steps):
            val_s = eval_val_continuation_nll(sender, recv, translator, val_pairs, args.k_slots)
            val_s["step"] = step
            val_s["train_loss_ma100"] = round(float(np.mean(running_losses[-100:])), 4)
            val_s["elapsed_sec"] = round(time.time() - t_pre, 1)
            val_hist.append(val_s)
            print(
                f"  [Pretrain Step {step:4d}/{args.pretrain_steps}] train={val_s['train_loss_ma100']:.3f} | "
                f"val_TransKV={val_s['translated_kv_nll']:.3f} vs ShufKV={val_s['shuffled_kv_nll']:.3f} "
                f"(gain=+{val_s['nll_gain_over_shuffled']:.3f}, TrueQwen={val_s['true_qwen_kv_nll']:.3f}) | "
                f"elapsed={val_s['elapsed_sec']:.1f}s",
                flush=True,
            )
            if step % 500 == 0 or step == args.pretrain_steps:
                torch.save({"translator": translator.state_dict(), "step": step, "val_hist": val_hist}, args.ckpt_path)

    # Evaluate ZERO-SHOT on MBPP-8 Standard & MBPP-8 Stripped (ZERO MBPP training!)
    raw_train, _test4, raw_test8 = prepare_mbpp_splits(seed=args.seed)
    stripped_test8 = [
        {
            "files": [strip_identifiers(c) for c in it["files"]],
            "prompt": it["prompt"],
            "labels": it["labels"],
            "ans_idx": it["ans_idx"],
        }
        for it in raw_test8
    ]

    print("\n=== ZERO-SHOT Evaluation of Pretrained RoPE KV Translator on MBPP-8 (n=257) ===", flush=True)
    zs_std = eval_mbpp8_kv("MBPP-8_Std_ZeroShot", sender, recv, translator, raw_test8, pre_kv, hdr_kvs, args.k_slots, args.seed)
    zs_str = eval_mbpp8_kv("MBPP-8_Str_ZeroShot", sender, recv, translator, stripped_test8, pre_kv, hdr_kvs, args.k_slots, args.seed)

    # Optional light MC calibration on MBPP train+val (strictly disjoint, BOTH LLMs still 100% frozen!)
    print(f"\n=== Light {args.calib_steps}-step MC Calibration on MBPP train+val (163 files) ===", flush=True)
    tr_feats = extract_all_layer_pooled(sender, [c for _, c in raw_train], k_slots=args.k_slots, batch_size=24)
    opt_c = torch.optim.AdamW(translator.parameters(), lr=2e-4, weight_decay=0.01)
    choice_ids_4 = torch.tensor([recv.tokenizer.encode(c, add_special_tokens=False)[0] for c in lbls8[:4]], dtype=torch.long, device=dev)
    translator.train()
    c_losses = []
    for step in range(1, args.calib_steps + 1):
        gold_i = rng.randrange(len(raw_train))
        prompt, _ = raw_train[gold_i]
        pool = [j for j in range(len(raw_train)) if j != gold_i]
        chosen = [gold_i] + rng.sample(pool, 3)
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        doc_idxs = [chosen[o] for o in order]
        ans_idx = order.index(0)

        src4 = torch.stack([tr_feats[i] for i in doc_idxs], dim=0).to(dev)
        ks4, vs4 = translator(src4)
        parts = [(pre_kv[0], pre_kv[1], False)]
        for j in range(4):
            parts.append((hdr_kvs[j][0], hdr_kvs[j][1], True))
            parts.append(([k[j : j + 1] for k in ks4], [v[j : j + 1] for v in vs4], True))
        cache, c_len = build_rope_combined_cache(recv, parts, dt)
        _, suf_ids = split_chat_wrapper(recv, mbpp_user_suffix(prompt, lbls8[:4]))
        q_ids = torch.tensor([suf_ids], dtype=torch.long, device=dev)
        pos = torch.arange(c_len, c_len + q_ids.shape[1], device=dev).unsqueeze(0)
        out = recv.model(input_ids=q_ids, past_key_values=cache, position_ids=pos, use_cache=False)
        loss = F.cross_entropy(out.logits[0, -1, choice_ids_4].float().unsqueeze(0), torch.tensor([ans_idx], dtype=torch.long, device=dev))
        opt_c.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(translator.parameters(), 1.0)
        opt_c.step()
        c_losses.append(float(loss.item()))
        if step in (100, 250, args.calib_steps):
            print(f"  [Calib Step {step:3d}/{args.calib_steps}] mc4_CE={np.mean(c_losses[-50:]):.3f}", flush=True)

    cal_std = eval_mbpp8_kv("MBPP-8_Std_Calib", sender, recv, translator, raw_test8, pre_kv, hdr_kvs, args.k_slots, args.seed)
    cal_str = eval_mbpp8_kv("MBPP-8_Str_Calib", sender, recv, translator, stripped_test8, pre_kv, hdr_kvs, args.k_slots, args.seed)

    out = {
        "config": vars(args),
        "val_continuation_history": val_hist,
        "mbpp8_std_zeroshot": zs_std,
        "mbpp8_str_zeroshot": zs_str,
        "mbpp8_std_calib": cal_std,
        "mbpp8_str_calib": cal_str,
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved RoPE KV pretraining results to {args.out_json} in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
