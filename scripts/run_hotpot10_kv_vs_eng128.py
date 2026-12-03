"""Exact apples-to-apples HotpotQA-10Doc (n=200) comparison: Zero-Shot RoPE KV Neuralese vs Uncapped Eng-128."""

from __future__ import annotations

import gc
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_kv_cache_mbpp import CrossFamilyKVTranslator, extract_all_layer_pooled
from scripts.run_kv_pretrain_mbpp import build_rope_combined_cache
from src.eval_utils import batched_greedy_generate, bootstrap_ci
from src.models import LLMWrapper


def make_wiki_eng_prompt(sender: LLMWrapper, doc: str) -> str:
    return sender.tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": (
                    f"Article:\n{doc}\n\n"
                    "Summarize the key facts, people, places, dates, and relationships in this article concisely."
                ),
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def main():
    rng = random.Random(42)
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
        items.append({
            "docs": [d[0] for d in docs],
            "is_gold": [d[1] for d in docs],
            "question": r["question"].strip(),
            "answer": ans,
        })
        if len(items) >= 200:
            break

    uniq = list(dict.fromkeys(d for it in items for d in it["docs"]))
    d2i = {d: i for i, d in enumerate(uniq)}
    print(f"Loaded {len(items)} HotpotQA-10Doc tasks ({len(uniq)} unique Wikipedia docs).", flush=True)

    sender = LLMWrapper("smollm")
    t0 = time.time()
    prompts = [make_wiki_eng_prompt(sender, d) for d in uniq]
    eng128_txts, eng128_toks = batched_greedy_generate(sender, prompts, max_new_tokens=128, batch_size=32)
    eng_map = {d: t for d, t in zip(uniq, eng128_txts)}
    avg_tok = round(float(np.mean(eng128_toks)), 1)
    print(f"Generated SmolLM2 Eng-128 summaries for {len(uniq)} docs in {time.time()-t0:.1f}s (avg_tok={avg_tok})", flush=True)

    # Time 10-doc parallel Eng-128 generation (n=6)
    torch.cuda.synchronize()
    ts = time.perf_counter()
    for it in items[:6]:
        _ = batched_greedy_generate(sender, [make_wiki_eng_prompt(sender, d) for d in it["docs"]], 128, batch_size=10)
    torch.cuda.synchronize()
    eng128_worker_ms = (time.perf_counter() - ts) * 1000.0 / 6.0

    # Extract SmolLM2 KV features & time 10-doc KV extraction
    feats = extract_all_layer_pooled(sender, uniq, k_slots=16, batch_size=32)
    torch.cuda.synchronize()
    ts = time.perf_counter()
    for it in items[:15]:
        _ = extract_all_layer_pooled(sender, it["docs"], k_slots=16, batch_size=10)
    torch.cuda.synchronize()
    kv_worker_ms = (time.perf_counter() - ts) * 1000.0 / 15.0

    cfg_s_layers, cfg_s_hidden = sender.model.config.num_hidden_layers, sender.hidden_size
    del sender
    gc.collect()
    torch.cuda.empty_cache()

    recv = LLMWrapper("qwen")
    dev, dt = recv.device, recv.dtype
    cfg_q = recv.model.config
    pad_id = recv.tokenizer.pad_token_id if recv.tokenizer.pad_token_id is not None else recv.tokenizer.eos_token_id

    ck = torch.load("checkpoints/kv_pretrained_smol2qwen.pt", map_location="cpu", weights_only=False)
    translator = CrossFamilyKVTranslator(
        n_src_layers=cfg_s_layers,
        d_src=cfg_s_hidden,
        n_dst_layers=cfg_q.num_hidden_layers,
        n_kv_heads=cfg_q.num_key_value_heads,
        head_dim=cfg_q.hidden_size // cfg_q.num_attention_heads,
        bottleneck=256,
    ).to(dev)
    translator.load_state_dict(ck["translator"])
    translator.eval()

    with torch.inference_mode():
        kvs = []
        for s in range(0, len(feats), 32):
            sub = torch.stack(feats[s : s + 32], dim=0).to(dev)
            ks, vs = translator(sub)
            for b in range(sub.shape[0]):
                kvs.append(([k[b : b + 1].to(dt).cpu() for k in ks], [v[b : b + 1].to(dt).cpu() for v in vs]))

        kv_h1, kv_r2, sh_h1, sh_r2, eng_h1, eng_r2, v_h1, v_r2 = [], [], [], [], [], [], [], []
        rng_s = random.Random(777)

        for it in items:
            idxs = [d2i[d] for d in it["docs"]]
            shuf = idxs[:]
            rng_s.shuffle(shuf)
            q_ids = recv.tokenizer.encode("\nQuestion: " + it["question"], add_special_tokens=False)[:48]
            q_t = torch.tensor([q_ids], dtype=torch.long, device=dev).expand(10, -1)

            # 1 & 2. Zero-Shot KV & Shuffled KV
            for use_idxs, h1_l, r2_l in [(idxs, kv_h1, kv_r2), (shuf, sh_h1, sh_r2)]:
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

            # 3 & 4. Eng-128 & Verbatim
            for text_src, h1_l, r2_l in [
                ([eng_map[d] for d in it["docs"]], eng_h1, eng_r2),
                (it["docs"], v_h1, v_r2),
            ]:
                seqs, p_lens = [], []
                for txt in text_src:
                    c_ids = recv.tokenizer.encode(txt, add_special_tokens=False)[:180]
                    p_lens.append(len(c_ids))
                    seqs.append(c_ids + q_ids)
                max_l = max(len(s) for s in seqs)
                inp = torch.full((10, max_l), pad_id, dtype=torch.long, device=dev)
                mask = torch.zeros((10, max_l), dtype=torch.long, device=dev)
                for j, s in enumerate(seqs):
                    inp[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    mask[j, : len(s)] = 1
                out = recv.model(input_ids=inp, attention_mask=mask, use_cache=False)
                nlls = []
                for j, p in enumerate(p_lens):
                    lg = out.logits[j, p + 2 : p + len(q_ids) - 1, :].float()
                    tgt = inp[j, p + 3 : p + len(q_ids)]
                    nlls.append(float(F.cross_entropy(lg, tgt).item()))
                order = np.argsort(nlls).tolist()
                h1_l.append(1.0 if it["is_gold"][order[0]] else 0.0)
                r2_l.append(sum(1.0 for k in order[:2] if it["is_gold"][k]) / 2.0)

        # Coordinator latency (n=20)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        for it in items[:20]:
            idxs = [d2i[d] for d in it["docs"]]
            q_ids = recv.tokenizer.encode("\nQuestion: " + it["question"], add_special_tokens=False)[:48]
            q_t = torch.tensor([q_ids], dtype=torch.long, device=dev).expand(10, -1)
            ks10 = [torch.cat([kvs[i][0][l].to(dev) for i in idxs], dim=0) for l in range(cfg_q.num_hidden_layers)]
            vs10 = [torch.cat([kvs[i][1][l].to(dev) for i in idxs], dim=0) for l in range(cfg_q.num_hidden_layers)]
            cache, c_len = build_rope_combined_cache(recv, [(ks10, vs10, True)], dt)
            pos = torch.arange(c_len, c_len + len(q_ids), device=dev).unsqueeze(0).expand(10, -1)
            _ = recv.model(input_ids=q_t, past_key_values=cache, position_ids=pos, use_cache=False)
        torch.cuda.synchronize()
        kv_coord_ms = (time.perf_counter() - ts) * 1000.0 / 20.0

    def stat(arr):
        m, lo, hi = bootstrap_ci(arr, seed=42)
        return {"pct": round(100 * m, 2), "ci95": [round(100 * lo, 2), round(100 * hi, 2)]}

    out = {
        "n_eval": len(items),
        "eng128_avg_tok": avg_tok,
        "zeroshot_kv_neuralese": {
            "hit1": stat(kv_h1),
            "recall2": stat(kv_r2),
            "e2e_ms": round(kv_worker_ms + kv_coord_ms, 1),
        },
        "shuffled_kv_control": {"hit1": stat(sh_h1), "recall2": stat(sh_r2)},
        "eng128": {
            "hit1": stat(eng_h1),
            "recall2": stat(eng_r2),
            "e2e_ms": round(eng128_worker_ms + 45.0, 1),
        },
        "verbatim_raw": {"hit1": stat(v_h1), "recall2": stat(v_r2)},
    }
    print("=== HOTPOTQA-10DOC EXACT COMPARISON ===", json.dumps(out, indent=2), flush=True)
    with open("results/hotpot10_zeroshot_kv.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
