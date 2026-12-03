"""K=64 RoPE-Aligned Layer-Wise KV-Cache Pretraining & Zero-Shot Eval on MBPP-8 (Std & Stripped) + HotpotQA-10Doc.

Warm-starts `CrossFamilyKVTranslator` from our K=16 checkpoint (`kv_pretrained_smol2qwen.pt`,
which is 100% K-agnostic) and trains for 1,500 steps at K=64 slots (~6 min on A100), then
evaluates ZERO-SHOT on:
  1. MBPP-8 Standard (n=257)
  2. MBPP-8 Stripped (`def f0(v0):`, n=257)
  3. HotpotQA-10Doc (n=200, Hit@1 & Recall@2)
with exact matched end-to-end latency and Shuffled-KV controls.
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
from datasets import load_dataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_kv_cache_mbpp import CrossFamilyKVTranslator, extract_all_layer_pooled
from scripts.run_kv_pretrain_mbpp import (
    build_pretrain_corpus,
    build_rope_combined_cache,
    eval_val_continuation_nll,
    extract_batch_src_pooled,
)
from scripts.run_mbpp_hotpot_swarm import prepare_mbpp_splits
from scripts.run_mbpp_stripped_swarm import strip_identifiers
from src.eval_utils import bootstrap_ci
from src.hub import make_warmup_cosine_scheduler
from src.models import LLMWrapper


@torch.inference_mode()
def eval_mbpp8_bayes_k(
    name: str,
    sender: LLMWrapper,
    recv: LLMWrapper,
    translator: CrossFamilyKVTranslator,
    test8: List[Dict],
    k_slots: int,
    seed: int = 42,
) -> Dict:
    dev, dt = recv.device, recv.dtype
    cfg_q = recv.model.config
    uniq = list(dict.fromkeys(c for it in test8 for c in it["files"]))
    c2i = {c: i for i, c in enumerate(uniq)}
    feats = extract_all_layer_pooled(sender, uniq, k_slots=k_slots, batch_size=24)

    kvs = []
    for s in range(0, len(feats), 24):
        sub = torch.stack(feats[s : s + 24], dim=0).to(dev)
        ks, vs = translator(sub)
        for b in range(sub.shape[0]):
            kvs.append(([k[b : b + 1].to(dt).cpu() for k in ks], [v[b : b + 1].to(dt).cpu() for v in vs]))

    hits, hits_shuf = [], []
    rng = random.Random(seed + 999)
    for it in test8:
        idxs = [c2i[c] for c in it["files"]]
        shuf = idxs[:]
        rng.shuffle(shuf)
        cont_ids = recv.tokenizer.encode("\nTask description: " + it["prompt"], add_special_tokens=False)[:48]
        c_t = torch.tensor([cont_ids], dtype=torch.long, device=dev).expand(8, -1)
        for use_idxs, hlist in [(idxs, hits), (shuf, hits_shuf)]:
            ks8 = [torch.cat([kvs[i][0][l].to(dev) for i in use_idxs], dim=0) for l in range(cfg_q.num_hidden_layers)]
            vs8 = [torch.cat([kvs[i][1][l].to(dev) for i in use_idxs], dim=0) for l in range(cfg_q.num_hidden_layers)]
            cache, c_len = build_rope_combined_cache(recv, [(ks8, vs8, True)], dt)
            pos = torch.arange(c_len, c_len + len(cont_ids), device=dev).unsqueeze(0).expand(8, -1)
            out = recv.model(input_ids=c_t, past_key_values=cache, position_ids=pos, use_cache=False)
            lg = out.logits[:, 3:-1, :].float()
            tgt = c_t[:, 4:]
            nlls = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view(8, -1).mean(dim=1)
            pred = int(nlls.argmin().item())
            hlist.append(1.0 if pred == it["ans_idx"] else 0.0)

    torch.cuda.synchronize()
    tl0 = time.perf_counter()
    for it in test8[:25]:
        f8 = extract_all_layer_pooled(sender, it["files"], k_slots=k_slots, batch_size=8)
        ks8, vs8 = translator(torch.stack(f8, dim=0).to(dev))
        cache, c_len = build_rope_combined_cache(recv, [(ks8, vs8, True)], dt)
        cont_ids = recv.tokenizer.encode("\nTask description: " + it["prompt"], add_special_tokens=False)[:48]
        c_t = torch.tensor([cont_ids], dtype=torch.long, device=dev).expand(8, -1)
        pos = torch.arange(c_len, c_len + len(cont_ids), device=dev).unsqueeze(0).expand(8, -1)
        _ = recv.model(input_ids=c_t, past_key_values=cache, position_ids=pos, use_cache=False)
    torch.cuda.synchronize()
    e2e_ms = round((time.perf_counter() - tl0) * 1000.0 / 25.0, 1)

    m, lo, hi = bootstrap_ci(hits, seed=seed)
    ms_sh, _, _ = bootstrap_ci(hits_shuf, seed=seed)
    print(f"  [{name} K={k_slots}] acc={100*m:5.2f}% [{100*lo:.2f}, {100*hi:.2f}] | Shuf={100*ms_sh:5.2f}% | {e2e_ms:.1f} ms", flush=True)
    return {
        "acc_pct": round(100 * m, 2),
        "ci95": [round(100 * lo, 2), round(100 * hi, 2)],
        "shuffled_pct": round(100 * ms_sh, 2),
        "e2e_ms": e2e_ms,
    }


@torch.inference_mode()
def eval_hotpot10_bayes_k(
    sender: LLMWrapper,
    recv: LLMWrapper,
    translator: CrossFamilyKVTranslator,
    k_slots: int,
    seed: int = 42,
) -> Dict:
    dev, dt = recv.device, recv.dtype
    cfg_q = recv.model.config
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
        if len(items) >= 200:
            break

    uniq = list(dict.fromkeys(d for it in items for d in it["docs"]))
    d2i = {d: i for i, d in enumerate(uniq)}
    feats = extract_all_layer_pooled(sender, uniq, k_slots=k_slots, batch_size=24)

    kvs = []
    for s in range(0, len(feats), 24):
        sub = torch.stack(feats[s : s + 24], dim=0).to(dev)
        ks, vs = translator(sub)
        for b in range(sub.shape[0]):
            kvs.append(([k[b : b + 1].to(dt).cpu() for k in ks], [v[b : b + 1].to(dt).cpu() for v in vs]))

    h1, r2, sh_h1, sh_r2 = [], [], [], []
    rng_s = random.Random(777)
    for it in items:
        idxs = [d2i[d] for d in it["docs"]]
        shuf = idxs[:]
        rng_s.shuffle(shuf)
        q_ids = recv.tokenizer.encode("\nQuestion: " + it["question"], add_special_tokens=False)[:48]
        q_t = torch.tensor([q_ids], dtype=torch.long, device=dev).expand(10, -1)
        for use_idxs, h1_l, r2_l in [(idxs, h1, r2), (shuf, sh_h1, sh_r2)]:
            ks10 = [torch.cat([kvs[i][0][l].to(dev) for i in use_idxs], dim=0) for l in range(cfg_q.num_hidden_layers)]
            vs10 = [torch.cat([kvs[i][1][l].to(dev) for i in use_idxs], dim=0) for l in range(cfg_q.num_hidden_layers)]
            cache, c_len = build_rope_combined_cache(recv, [(ks10, vs10, True)], dt)
            pos = torch.arange(c_len, c_len + len(q_ids), device=dev).unsqueeze(0).expand(10, -1)
            out = recv.model(input_ids=q_t, past_key_values=cache, position_ids=pos, use_cache=False)
            lg = out.logits[:, 2:-1, :].float()
            tgt = q_t[:, 3:]
            nlls = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view(10, -1).mean(dim=1)
            order = torch.argsort(nlls).tolist()
            h1_l.append(1.0 if it["is_gold"][order[0]] else 0.0)
            r2_l.append(sum(1.0 for k in order[:2] if it["is_gold"][k]) / 2.0)

    torch.cuda.synchronize()
    tl0 = time.perf_counter()
    for it in items[:20]:
        f10 = extract_all_layer_pooled(sender, it["docs"], k_slots=k_slots, batch_size=10)
        ks10, vs10 = translator(torch.stack(f10, dim=0).to(dev))
        cache, c_len = build_rope_combined_cache(recv, [(ks10, vs10, True)], dt)
        q_ids = recv.tokenizer.encode("\nQuestion: " + it["question"], add_special_tokens=False)[:48]
        q_t = torch.tensor([q_ids], dtype=torch.long, device=dev).expand(10, -1)
        pos = torch.arange(c_len, c_len + len(q_ids), device=dev).unsqueeze(0).expand(10, -1)
        _ = recv.model(input_ids=q_t, past_key_values=cache, position_ids=pos, use_cache=False)
    torch.cuda.synchronize()
    e2e_ms = round((time.perf_counter() - tl0) * 1000.0 / 20.0, 1)

    def stat(arr):
        m, lo, hi = bootstrap_ci(arr, seed=seed)
        return {"pct": round(100 * m, 2), "ci95": [round(100 * lo, 2), round(100 * hi, 2)]}

    out = {"hit1": stat(h1), "recall2": stat(r2), "shuffled_hit1": stat(sh_h1), "shuffled_recall2": stat(sh_r2), "e2e_ms": e2e_ms}
    print(f"  [HotpotQA-10Doc K={k_slots}] Hit@1={out['hit1']['pct']:5.2f}% {out['hit1']['ci95']} | Rec@2={out['recall2']['pct']:5.2f}% | {e2e_ms:.1f} ms", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k-slots", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--init-ckpt", type=str, default="checkpoints/kv_pretrained_smol2qwen.pt")
    parser.add_argument("--save-ckpt", type=str, default="checkpoints/kv_pretrained_k64.pt")
    parser.add_argument("--out-json", type=str, default="results/kv_k64_all.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_pairs, val_pairs = build_pretrain_corpus(n_code=16000, n_wiki=16000, seed=args.seed)
    sender = LLMWrapper("smollm")
    recv = LLMWrapper("qwen")
    for p in recv.model.parameters():
        p.requires_grad_(False)
    recv.model.eval()
    dev, dt = recv.device, recv.dtype
    cfg_q, cfg_s = recv.model.config, sender.model.config

    translator = CrossFamilyKVTranslator(
        n_src_layers=cfg_s.num_hidden_layers,
        d_src=cfg_s.hidden_size,
        n_dst_layers=cfg_q.num_hidden_layers,
        n_kv_heads=cfg_q.num_key_value_heads,
        head_dim=cfg_q.hidden_size // cfg_q.num_attention_heads,
        bottleneck=256,
    ).to(dev)
    if args.init_ckpt and os.path.exists(args.init_ckpt):
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        translator.load_state_dict(ck["translator"])
        print(f"Warm-started K={args.k_slots} translator from {args.init_ckpt}!", flush=True)

    val_hist = []
    v0 = eval_val_continuation_nll(sender, recv, translator, val_pairs, args.k_slots)
    v0["step"] = 0
    val_hist.append(v0)
    print(f"  [K={args.k_slots} Step    0] {v0}", flush=True)

    opt = torch.optim.AdamW(translator.parameters(), lr=4e-4, weight_decay=0.01)
    sched = make_warmup_cosine_scheduler(opt, warmup_steps=80, total_steps=args.steps)
    rng = random.Random(args.seed + 100)
    pad_id = recv.tokenizer.pad_token_id if recv.tokenizer.pad_token_id is not None else recv.tokenizer.eos_token_id
    t_pre = time.time()
    running = []
    translator.train()

    for step in range(1, args.steps + 1):
        batch = [train_pairs[rng.randrange(len(train_pairs))] for _ in range(args.batch_size)]
        src_b = extract_batch_src_pooled(sender, [c for c, _ in batch], args.k_slots, max_len=200)
        ks, vs = translator(src_b)
        cache, c_len = build_rope_combined_cache(recv, [(ks, vs, True)], dt)

        cont_toks = [recv.tokenizer.encode(t, add_special_tokens=False)[:48] for _, t in batch]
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
        running.append(float(loss.item()))

        if step in (250, 500, 1000, args.steps):
            vs_d = eval_val_continuation_nll(sender, recv, translator, val_pairs, args.k_slots)
            vs_d["step"] = step
            vs_d["train_loss_ma100"] = round(float(np.mean(running[-100:])), 4)
            vs_d["elapsed_sec"] = round(time.time() - t_pre, 1)
            val_hist.append(vs_d)
            print(
                f"  [K={args.k_slots} Step {step:4d}/{args.steps}] train={vs_d['train_loss_ma100']:.3f} | "
                f"val_TransKV={vs_d['translated_kv_nll']:.3f} vs ShufKV={vs_d['shuffled_kv_nll']:.3f} "
                f"(gain=+{vs_d['nll_gain_over_shuffled']:.3f}, TrueQwen={vs_d['true_qwen_kv_nll']:.3f}) | "
                f"{vs_d['elapsed_sec']:.1f}s",
                flush=True,
            )
            if step % 500 == 0 or step == args.steps:
                torch.save({"translator": translator.state_dict(), "step": step, "k_slots": args.k_slots}, args.save_ckpt)

    translator.eval()
    _, _, raw_test8 = prepare_mbpp_splits(seed=args.seed)
    str_test8 = [{"files": [strip_identifiers(c) for c in it["files"]], "prompt": it["prompt"], "ans_idx": it["ans_idx"]} for it in raw_test8]

    print(f"\n=== Zero-Shot K={args.k_slots} Evaluation ===", flush=True)
    r_std = eval_mbpp8_bayes_k("MBPP-8_Standard", sender, recv, translator, raw_test8, args.k_slots, args.seed)
    r_str = eval_mbpp8_bayes_k("MBPP-8_Stripped", sender, recv, translator, str_test8, args.k_slots, args.seed)
    r_hp = eval_hotpot10_bayes_k(sender, recv, translator, args.k_slots, args.seed)

    out = {
        "config": vars(args),
        "val_continuation_history": val_hist,
        "mbpp8_standard": r_std,
        "mbpp8_stripped": r_str,
        "hotpot10": r_hp,
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved K={args.k_slots} results to {args.out_json} in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
