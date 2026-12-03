"""Cross-Family Layer-Wise KV-Cache Translation (C2C/XKV-style) on MBPP-8 & MBPP-8 Stripped.

Tests whether injecting continuous Neuralese as a **layer-by-layer KV cache across ALL 28 layers**
of frozen Qwen2.5-1.5B (translated from 100% frozen SmolLM2-1.7B's 24 layers) overcomes the
Layer-0 soft-prompt bottleneck we observed earlier (`13.6%` on MBPP-8, `9.3%` on MBPP-Stripped).

Architecture (`CrossFamilyKVTranslator`, ~18.3M params, BOTH LLMs 100% frozen):
  - Frozen SmolLM2-1.7B runs 1 forward pass -> 24 layers of hidden states pooled to K=8 slots.
  - For each of Qwen2.5-1.5B's 28 layers (GQA: 2 KV heads x 128 head_dim = 256 dims):
    a lightweight per-layer MLP translates SmolLM2's matched layer `int(l*24/28)` -> `(K_l, V_l)`.
  - All 8 files' translated 28-layer KV caches are concatenated with Qwen's real header KV caches
    into a single `DynamicCache`, and frozen Qwen2.5 runs ONLY on the short query suffix tokens!

Evaluated on BOTH:
  1. Standard MBPP-8 (n=257 full sanitized test, 0 literal words for code files)
  2. Identifier-Stripped MBPP-8 (`def f0(v0):`, n=257, 0 literal words for code files)
With Shuffled-KV controls, paired bootstrap 95% CIs, exact latency, and exact wire bytes.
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
from transformers import DynamicCache

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_adaptive_showdown import mbpp_user_suffix, split_chat_wrapper
from scripts.run_mbpp_hotpot_swarm import prepare_mbpp_splits
from scripts.run_mbpp_stripped_swarm import strip_identifiers
from src.eval_utils import bootstrap_ci, paired_bootstrap_diff
from src.hub import make_warmup_cosine_scheduler
from src.models import LLMWrapper


class CrossFamilyKVTranslator(nn.Module):
    """Translates frozen SmolLM2-1.7B 24-layer pooled states -> frozen Qwen2.5-1.5B 28-layer KV cache."""

    def __init__(
        self,
        n_src_layers: int = 24,
        d_src: int = 2048,
        n_dst_layers: int = 28,
        n_kv_heads: int = 2,
        head_dim: int = 128,
        bottleneck: int = 256,
        init_k_norm: float = 1.0,
        init_v_norm: float = 0.5,
    ):
        super().__init__()
        self.n_src_layers = n_src_layers
        self.n_dst_layers = n_dst_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.kv_dim = n_kv_heads * head_dim
        self.layer_map = [min(n_src_layers - 1, int(l * n_src_layers / n_dst_layers)) for l in range(n_dst_layers)]

        self.translators = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_src),
                nn.Linear(d_src, bottleneck),
                nn.GELU(),
                nn.Linear(bottleneck, 2 * self.kv_dim),
            )
            for _ in range(n_dst_layers)
        ])
        self.k_scale = nn.Parameter(torch.full((n_dst_layers, 1, 1, 1), init_k_norm, dtype=torch.float32))
        self.v_scale = nn.Parameter(torch.full((n_dst_layers, 1, 1, 1), init_v_norm, dtype=torch.float32))

    def forward(self, pooled_src: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """pooled_src: (B, L_src, K, D_src) -> (ks, vs) each list of L_dst tensors (B, H_kv, K, head_dim)."""
        B, _, K, _ = pooled_src.shape
        ks, vs = [], []
        for l in range(self.n_dst_layers):
            src_h = pooled_src[:, self.layer_map[l], :, :].float()  # (B, K, D_src)
            kv = self.translators[l](src_h)  # (B, K, 2*kv_dim)
            k, v = kv.chunk(2, dim=-1)
            k = F.layer_norm(k, (self.kv_dim,)).view(B, K, self.n_kv_heads, self.head_dim).transpose(1, 2) * self.k_scale[l]
            v = F.layer_norm(v, (self.kv_dim,)).view(B, K, self.n_kv_heads, self.head_dim).transpose(1, 2) * self.v_scale[l]
            ks.append(k)
            vs.append(v)
        return ks, vs


@torch.inference_mode()
def extract_all_layer_pooled(
    sender: LLMWrapper,
    texts: List[str],
    k_slots: int = 8,
    max_len: int = 256,
    batch_size: int = 24,
) -> List[torch.Tensor]:
    """Single forward pass on frozen SmolLM2 -> list of (24, K, 2048) bfloat16 CPU tensors."""
    outs: List[torch.Tensor] = []
    orig_side = sender.tokenizer.padding_side
    sender.tokenizer.padding_side = "right"
    if sender.tokenizer.pad_token_id is None:
        sender.tokenizer.pad_token_id = sender.tokenizer.eos_token_id
    try:
        for s in range(0, len(texts), batch_size):
            sub = ["Code:\n" + t for t in texts[s : s + batch_size]]
            enc = sender.tokenizer(sub, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(sender.device)
            out = sender.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False)
            # hidden_states[1:] has all 24 transformer layer outputs
            n_layers = len(out.hidden_states) - 1
            for i in range(len(sub)):
                L = int(enc["attention_mask"][i].sum().item())
                per_l = []
                for l in range(1, n_layers + 1):
                    h = out.hidden_states[l][i, :L, :].float().transpose(0, 1).unsqueeze(0)  # (1, D, L)
                    hp = F.adaptive_avg_pool1d(h, k_slots).squeeze(0).transpose(0, 1)  # (K, D)
                    per_l.append(hp.to(torch.bfloat16).cpu())
                outs.append(torch.stack(per_l, dim=0))  # (24, K, D)
    finally:
        sender.tokenizer.padding_side = orig_side
    return outs


@torch.inference_mode()
def precompute_text_kv(recv: LLMWrapper, text: str) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Compute frozen Qwen2.5's real 28-layer KV cache for a short fixed prefix/label string."""
    ids = recv.tokenizer.encode(text, add_special_tokens=False)
    inp = torch.tensor([ids], dtype=torch.long, device=recv.device)
    out = recv.model(input_ids=inp, use_cache=True)
    pkv = out.past_key_values
    ks, vs = [], []
    for l in range(recv.model.config.num_hidden_layers):
        k_l = pkv.layers[l].keys
        v_l = pkv.layers[l].values
        ks.append(k_l.detach().clone())
        vs.append(v_l.detach().clone())
    return ks, vs


def build_combined_cache(
    parts_kv: List[Tuple[List[torch.Tensor], List[torch.Tensor]]],
    dtype: torch.dtype,
) -> Tuple[DynamicCache, int]:
    """Concatenate a sequence of (ks, vs) along seq dim into a single DynamicCache."""
    n_layers = len(parts_kv[0][0])
    cache = DynamicCache()
    seq_len = 0
    for l in range(n_layers):
        k_cat = torch.cat([p[0][l].to(dtype) for p in parts_kv], dim=2)
        v_cat = torch.cat([p[1][l].to(dtype) for p in parts_kv], dim=2)
        cache.update(k_cat, v_cat, l)
        if l == 0:
            seq_len = k_cat.shape[2]
    return cache, seq_len


def run_single_experiment(
    name: str,
    sender: LLMWrapper,
    recv: LLMWrapper,
    train_rows: List[Tuple[str, str]],
    test8: List[Dict],
    k_slots: int = 8,
    steps: int = 1000,
    seed: int = 42,
) -> Dict:
    dev, dt = recv.device, recv.dtype
    rng = random.Random(seed)
    t0 = time.time()

    print(f"\n================ [{name}] Extracting SmolLM2 24-layer features ================", flush=True)
    tr_feats = extract_all_layer_pooled(sender, [c for _, c in train_rows], k_slots=k_slots, batch_size=24)
    uniq_te = list(dict.fromkeys(c for it in test8 for c in it["files"]))
    te_c2i = {c: i for i, c in enumerate(uniq_te)}
    te_feats = extract_all_layer_pooled(sender, uniq_te, k_slots=k_slots, batch_size=24)
    print(f"[{name}] Extracted {len(tr_feats)} train + {len(te_feats)} unique test files in {time.time()-t0:.1f}s", flush=True)

    # Measure Qwen's typical KV-cache norms for clean initialization
    pre_ids, _ = split_chat_wrapper(recv, "\nTask: dummy")
    pre_str = recv.tokenizer.decode(pre_ids, skip_special_tokens=False)
    pre_kv = precompute_text_kv(recv, pre_str)
    init_k_norm = float(torch.stack([k.float().std() for k in pre_kv[0]]).mean().item())
    init_v_norm = float(torch.stack([v.float().std() for v in pre_kv[1]]).mean().item())

    lbls8 = ["A", "B", "C", "D", "E", "F", "G", "H"]
    hdr_kvs = [precompute_text_kv(recv, f"File {lbls8[j]}: " if j == 0 else f"\nFile {lbls8[j]}: ") for j in range(8)]
    code_hdr_kv = precompute_text_kv(recv, "Code: ")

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
    n_params = sum(p.numel() for p in translator.parameters())
    print(f"[{name}] Training CrossFamilyKVTranslator ({n_params:,} params, {steps} steps, BOTH LLMs 100% frozen)...", flush=True)

    opt = torch.optim.AdamW(translator.parameters(), lr=6e-4, weight_decay=0.01)
    sched = make_warmup_cosine_scheduler(opt, warmup_steps=60, total_steps=steps)
    choice_ids_4 = torch.tensor([recv.tokenizer.encode(c, add_special_tokens=False)[0] for c in lbls8[:4]], dtype=torch.long, device=dev)
    choice_ids_8 = torch.tensor([recv.tokenizer.encode(c, add_special_tokens=False)[0] for c in lbls8], dtype=torch.long, device=dev)

    _, desc_post_ids = split_chat_wrapper(recv, "\nDescribe concisely what this Python function computes.")
    desc_post_t = torch.tensor([desc_post_ids], dtype=torch.long, device=dev)

    hist_desc, hist_mc = [], []
    t_tr = time.time()
    translator.train()

    for step in range(1, steps + 1):
        if step % 2 == 1:
            # Dense single-file code-to-description NLL through all 28 layers of frozen Qwen2.5
            idx = rng.randrange(len(train_rows))
            src = tr_feats[idx].unsqueeze(0).to(dev)  # (1, 24, K, 2048)
            f_kv = translator(src)
            cache, c_len = build_combined_cache([pre_kv, code_hdr_kv, f_kv], dt)

            tgt_ids = recv.tokenizer.encode(train_rows[idx][0], add_special_tokens=False)[:40]
            q_ids = torch.cat([desc_post_t, torch.tensor([tgt_ids], dtype=torch.long, device=dev)], dim=1)
            q_len = q_ids.shape[1]
            pos = torch.arange(c_len, c_len + q_len, device=dev).unsqueeze(0)
            out = recv.model(input_ids=q_ids, past_key_values=cache, position_ids=pos, use_cache=False)
            p_end = desc_post_t.shape[1]
            lg = out.logits[0, p_end - 1 : p_end - 1 + len(tgt_ids), :].float()
            loss = F.cross_entropy(lg, torch.tensor(tgt_ids, dtype=torch.long, device=dev))
            hist_desc.append(float(loss.item()))
        else:
            # 4-way MC localization from 4 files' 28-layer translated KV caches (0 literal code words!)
            gold_i = rng.randrange(len(train_rows))
            prompt, _ = train_rows[gold_i]
            pool = [j for j in range(len(train_rows)) if j != gold_i]
            chosen = [gold_i] + rng.sample(pool, 3)
            order = [0, 1, 2, 3]
            rng.shuffle(order)
            doc_idxs = [chosen[o] for o in order]
            ans_idx = order.index(0)

            src4 = torch.stack([tr_feats[i] for i in doc_idxs], dim=0).to(dev)  # (4, 24, K, 2048)
            ks4, vs4 = translator(src4)
            parts = [pre_kv]
            for j in range(4):
                parts.append(hdr_kvs[j])
                parts.append(([k[j : j + 1] for k in ks4], [v[j : j + 1] for v in vs4]))
            cache, c_len = build_combined_cache(parts, dt)

            _, suf_ids = split_chat_wrapper(recv, mbpp_user_suffix(prompt, lbls8[:4]))
            q_ids = torch.tensor([suf_ids], dtype=torch.long, device=dev)
            pos = torch.arange(c_len, c_len + q_ids.shape[1], device=dev).unsqueeze(0)
            out = recv.model(input_ids=q_ids, past_key_values=cache, position_ids=pos, use_cache=False)
            c_logits = out.logits[0, -1, choice_ids_4].float()
            loss = F.cross_entropy(c_logits.unsqueeze(0), torch.tensor([ans_idx], dtype=torch.long, device=dev))
            hist_mc.append(float(loss.item()))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(translator.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (1, 150, 400, 700, steps):
            dl = float(np.mean(hist_desc[-50:])) if hist_desc else 0.0
            ml = float(np.mean(hist_mc[-50:])) if hist_mc else 0.0
            print(
                f"  [{name} KV-Trans] Step {step:4d}/{steps} | desc_NLL={dl:.3f} | mc4_CE={ml:.3f} | elapsed={time.time()-t_tr:.1f}s",
                flush=True,
            )

    translator.eval()

    # Precompute translated 28-layer KV caches for all unique test files
    with torch.inference_mode():
        te_kvs: List[Tuple[List[torch.Tensor], List[torch.Tensor]]] = []
        for s in range(0, len(te_feats), 32):
            sub = torch.stack(te_feats[s : s + 32], dim=0).to(dev)
            ks, vs = translator(sub)
            for b in range(sub.shape[0]):
                te_kvs.append(([k[b : b + 1].to(dt).cpu() for k in ks], [v[b : b + 1].to(dt).cpu() for v in vs]))

    # Evaluate on full MBPP-8 test (n=257) + Shuffled-KV control
    hits_kv, hits_shuf = [], []
    rng_shuf = random.Random(seed + 777)

    with torch.inference_mode():
        for it in test8:
            idxs = [te_c2i[c] for c in it["files"]]
            ans = it["ans_idx"]
            _, suf_ids = split_chat_wrapper(recv, mbpp_user_suffix(it["prompt"], lbls8))
            q_ids = torch.tensor([suf_ids], dtype=torch.long, device=dev)

            for is_shuf, h_list in [(False, hits_kv), (True, hits_shuf)]:
                use_idxs = idxs[:]
                if is_shuf:
                    rng_shuf.shuffle(use_idxs)
                parts = [pre_kv]
                for j, idx in enumerate(use_idxs):
                    parts.append(hdr_kvs[j])
                    ks_i, vs_i = te_kvs[idx]
                    parts.append(([k.to(dev) for k in ks_i], [v.to(dev) for v in vs_i]))
                cache, c_len = build_combined_cache(parts, dt)
                pos = torch.arange(c_len, c_len + q_ids.shape[1], device=dev).unsqueeze(0)
                out = recv.model(input_ids=q_ids, past_key_values=cache, position_ids=pos, use_cache=False)
                pred = int(out.logits[0, -1, choice_ids_8].argmax().item())
                h_list.append(1.0 if pred == ans else 0.0)

    # End-to-end latency (n=30: SmolLM2 8-file prefill + KVTranslator + Qwen2.5 query)
    n_lat = 30
    with torch.inference_mode():
        torch.cuda.synchronize()
        t_l0 = time.perf_counter()
        for it in test8[:n_lat]:
            f8 = extract_all_layer_pooled(sender, it["files"], k_slots=k_slots, batch_size=8)
            ks8, vs8 = translator(torch.stack(f8, dim=0).to(dev))
            parts = [pre_kv]
            for j in range(8):
                parts.append(hdr_kvs[j])
                parts.append(([k[j : j + 1].to(dt) for k in ks8], [v[j : j + 1].to(dt) for v in vs8]))
            cache, c_len = build_combined_cache(parts, dt)
            _, suf_ids = split_chat_wrapper(recv, mbpp_user_suffix(it["prompt"], lbls8))
            q_ids = torch.tensor([suf_ids], dtype=torch.long, device=dev)
            pos = torch.arange(c_len, c_len + q_ids.shape[1], device=dev).unsqueeze(0)
            _ = recv.model(input_ids=q_ids, past_key_values=cache, position_ids=pos, use_cache=False)
        torch.cuda.synchronize()
        e2e_ms = round((time.perf_counter() - t_l0) * 1000.0 / n_lat, 1)

    m_kv, lo_kv, hi_kv = bootstrap_ci(hits_kv, seed=seed)
    m_sh, lo_sh, hi_sh = bootstrap_ci(hits_shuf, seed=seed)
    diff_sh = [round(100.0 * x, 2) for x in paired_bootstrap_diff(hits_kv, hits_shuf, seed=seed)]
    bytes_8files = 8 * cfg_q.num_hidden_layers * 2 * k_slots * (cfg_q.num_key_value_heads * (cfg_q.hidden_size // cfg_q.num_attention_heads)) * 2

    print(
        f"  [{name} RESULT] LayerWise_KV_Neuralese: {100*m_kv:5.2f}% [{100*lo_kv:.2f}, {100*hi_kv:.2f}] | "
        f"Shuffled_KV: {100*m_sh:5.2f}% [{100*lo_sh:.2f}, {100*hi_sh:.2f}] | "
        f"diff={diff_sh} | {e2e_ms:.1f} ms | {bytes_8files:,} B",
        flush=True,
    )

    del tr_feats, te_feats, te_kvs, translator
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "n_eval": len(test8),
        "translator_params": n_params,
        "train_desc_nll_ma50": round(float(np.mean(hist_desc[-50:])), 4),
        "train_mc4_ce_ma50": round(float(np.mean(hist_mc[-50:])), 4),
        "layerwise_kv_neuralese": {
            "acc_pct": round(100.0 * m_kv, 2),
            "ci95": [round(100.0 * lo_kv, 2), round(100.0 * hi_kv, 2)],
            "e2e_ms": e2e_ms,
            "bytes_8files": bytes_8files,
        },
        "shuffled_kv_control": {
            "acc_pct": round(100.0 * m_sh, 2),
            "ci95": [round(100.0 * lo_sh, 2), round(100.0 * hi_sh, 2)],
        },
        "paired_diff_vs_shuffled_pct": diff_sh,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k-slots", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="results/kv_cache_mbpp.json")
    args = parser.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("Loading 100% frozen SmolLM2-1.7B (24L) and Qwen2.5-1.5B (28L)...", flush=True)
    sender = LLMWrapper("smollm")
    recv = LLMWrapper("qwen")
    for p in recv.model.parameters():
        p.requires_grad_(False)
    recv.model.eval()

    raw_train, _test4, raw_test8 = prepare_mbpp_splits(seed=args.seed)
    stripped_train = [(p, strip_identifiers(c)) for p, c in raw_train]
    stripped_test8 = [
        {
            "files": [strip_identifiers(c) for c in it["files"]],
            "prompt": it["prompt"],
            "labels": it["labels"],
            "ans_idx": it["ans_idx"],
        }
        for it in raw_test8
    ]

    res_std = run_single_experiment("MBPP-8_Standard", sender, recv, raw_train, raw_test8, args.k_slots, args.steps, args.seed)
    res_str = run_single_experiment("MBPP-8_Stripped", sender, recv, stripped_train, stripped_test8, args.k_slots, args.steps, args.seed)

    out = {
        "config": vars(args),
        "mbpp8_standard": res_std,
        "mbpp8_stripped": res_str,
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Layer-Wise KV-Cache MBPP results to {args.out_json} in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
