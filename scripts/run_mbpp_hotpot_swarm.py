"""MBPP (4 & 8 File Agents) + HotpotQA (4 & 10 Doc Agents) Swarm Benchmark.

Evaluates BOTH Hybrid_Frozen (Shared WikiText E0 Hub + K=6 Perceiver Hub) AND
K6_LiteralSelWords across Homogeneous Cross-Family (SmolLM2-1.7B -> Qwen2.5-1.5B)
AND Heterogeneous 4-Family (SmolLM2, TinyLlama, OLMo-2, Qwen2.5 -> Qwen2.5-1.5B)
swarms with 100% FROZEN LLMs, strict train/test separation, negative controls
(Nothing, Shuffled, RandomRot_E0), pairwise bootstrap 95% CIs, and unified
end-to-end latency + payload bytes.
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
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.e0_bridge import (
    align_wiki_to_e0_hub,
    extract_multilayer_units,
    fit_hub_e0_pca_and_decoders,
)
from src.eval_utils import (
    batched_greedy_generate,
    bootstrap_ci,
    load_wiki_paragraphs,
    paired_bootstrap_diff,
    token_f1,
)
from src.hub import HubDecoder, HubEncoder, make_warmup_cosine_scheduler, train_hub_encoder_align
from src.models import LLMWrapper

UNIT_PATTERN = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")

FAMILY_SPECS = {
    "smollm": ("SmolLM2-1.7B", "smollm", [1, 4, 8], 12),
    "qwen": ("Qwen2.5-1.5B", "qwen", [1, 4, 8], 14),
    "tinyllama": ("TinyLlama-1.1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", [1, 4, 7], 11),
    "olmo2": ("OLMo-2-1B", "allenai/OLMo-2-0425-1B-Instruct", [1, 3, 6], 8),
}


def prepare_mbpp_splits(seed: int = 42):
    rng = random.Random(seed)
    tr_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    va_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="validation")
    te_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")

    train_rows = [(r["prompt"].strip(), r["code"].strip()) for r in tr_ds] + [
        (r["prompt"].strip(), r["code"].strip()) for r in va_ds
    ]
    test_rows = [(r["prompt"].strip(), r["code"].strip()) for r in te_ds]

    def build_mc(rows: List[Tuple[str, str]], m_files: int, n_max: int) -> List[Dict]:
        idxs = list(range(len(rows)))
        rng.shuffle(idxs)
        labels = [chr(ord("A") + j) for j in range(m_files)]
        items = []
        for idx in idxs[:n_max]:
            prompt, gold_code = rows[idx]
            pool = [rows[j][1] for j in range(len(rows)) if j != idx]
            dists = rng.sample(pool, m_files - 1)
            files = [gold_code] + dists
            order = list(range(m_files))
            rng.shuffle(order)
            files_shuf = [files[o] for o in order]
            ans_idx = order.index(0)
            items.append({"files": files_shuf, "prompt": prompt, "labels": labels, "ans_idx": ans_idx})
        return items

    test_4 = build_mc(test_rows, 4, len(test_rows))
    test_8 = build_mc(test_rows, 8, len(test_rows))
    return train_rows, test_4, test_8


def prepare_hotpot_splits(n_train: int = 400, n_eval: int = 250, seed: int = 42):
    rng = random.Random(seed)
    tr_ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train[:3500]")
    va_ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation[:2500]")

    def collect(ds, limit: int):
        out = []
        for r in ds:
            ans = r["answer"].strip()
            if not ans or ans.lower() in ("yes", "no") or len(ans) > 35:
                continue
            titles = r["context"]["title"]
            sents = r["context"]["sentences"]
            sup = list(dict.fromkeys(r["supporting_facts"]["title"]))
            if len(sup) < 2 or any(t not in titles for t in sup[:2]) or len(titles) < 10:
                continue
            sup_set = set(sup[:2])
            gold_docs = [f"{t}: " + " ".join(sents[titles.index(t)]) for t in sup[:2]]
            dist_docs = [
                f"{t}: " + " ".join(sents[i])
                for i, t in enumerate(titles)
                if t not in sup_set
            ]
            if len(dist_docs) < 2:
                continue
            docs_4 = gold_docs + rng.sample(dist_docs, 2)
            rng.shuffle(docs_4)
            docs_10 = [f"{t}: " + " ".join(sents[i]) for i, t in enumerate(titles[:10])]
            rng.shuffle(docs_10)
            out.append({
                "docs_4": docs_4,
                "docs_10": docs_10,
                "question": r["question"].strip(),
                "answer": ans,
            })
            if len(out) >= limit:
                break
        return out

    train_items = collect(tr_ds, n_train)
    eval_items = collect(va_ds, n_eval)
    return train_items, eval_items


def build_mbpp_suffix(prompt_text: str, labels: List[str]) -> str:
    opts = ", ".join(labels[:-1]) + f", or {labels[-1]}"
    return f"\nTask: {prompt_text}\nWhich file ({opts}) implements this task? Answer with one letter.\nAnswer:"


def build_hotpot_suffix(question: str) -> str:
    return f"\nQuestion: {question}\nAnswer concisely with only the answer entity or phrase.\nAnswer:"


@torch.inference_mode()
def extract_sender_hybrid_batch(
    sender: LLMWrapper,
    texts: List[str],
    e0_hub_enc: nn.Module,
    e0_layers: List[int],
    lat_mid_layer: int,
    m_surp_words: int = 16,
    max_words: int = 160,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]]:
    """True parallel batched prefill for M worker agents -> list of (z_e0, h_mid, h_last, sel_str)."""
    prefix = "Context: "
    base = len(prefix)
    full_texts = []
    per_doc_spans = []
    per_doc_strs = []

    for txt in texts:
        matches = list(UNIT_PATTERN.finditer(txt))
        if len(matches) > max_words:
            txt_cut = txt[: matches[max_words - 1].end()]
            matches = matches[:max_words]
        else:
            txt_cut = txt
        full_texts.append(prefix + txt_cut)
        per_doc_spans.append([(base + m.start(), base + m.end()) for m in matches])
        per_doc_strs.append([m.group(0) for m in matches])

    orig_side = sender.tokenizer.padding_side
    sender.tokenizer.padding_side = "right"
    if sender.tokenizer.pad_token_id is None:
        sender.tokenizer.pad_token_id = sender.tokenizer.eos_token_id
    try:
        enc = sender.tokenizer(
            full_texts,
            return_tensors="pt",
            padding=True,
            return_offsets_mapping=True,
            add_special_tokens=True,
        )
    finally:
        sender.tokenizer.padding_side = orig_side

    input_ids = enc["input_ids"].to(sender.device)
    attn_mask = enc["attention_mask"].to(sender.device)
    offsets_batch = enc["offset_mapping"]

    out = sender.model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True, use_cache=False)

    results = []
    for i in range(len(texts)):
        seq_len = int(attn_mask[i].sum().item())
        offsets = offsets_batch[i][:seq_len]
        logits_i = out.logits[i, : max(seq_len - 1, 1), :].float()
        log_probs = F.log_softmax(logits_i, dim=-1)
        tok_surp = -log_probs.gather(1, input_ids[i, 1:seq_len].unsqueeze(1)).squeeze(1).cpu().numpy()

        word_spans, word_strs = [], []
        for (ws, we), wstr in zip(per_doc_spans[i], per_doc_strs[i]):
            toks = [ti for ti, (ts, te) in enumerate(offsets) if te > ts and ts < we and te > ws]
            if toks:
                word_spans.append(toks)
                word_strs.append(wstr)

        if not word_spans:
            skip_toks = [min(seq_len - 1, 1)]
            sel_str = ""
        else:
            w_surp = np.array(
                [sum(float(tok_surp[t - 1]) for t in sp if 0 < t < seq_len) for sp in word_spans],
                dtype=np.float32,
            )
            if len(word_spans) > m_surp_words:
                keep_idx = np.sort(np.argsort(w_surp)[-m_surp_words:])
            else:
                keep_idx = np.arange(len(word_spans))
            skip_toks, sel_words = [], []
            for wi in keep_idx:
                sp = word_spans[int(wi)]
                skip_toks.extend([sp[0], sp[-1]])
                sel_words.append(word_strs[int(wi)])
            sel_str = " ".join(sel_words)

        e0_feats = torch.cat([out.hidden_states[l + 1][i, skip_toks, :] for l in e0_layers], dim=-1)
        z_e0 = e0_hub_enc(e0_feats.float()).to(sender.dtype).contiguous()
        h_mid = out.hidden_states[lat_mid_layer][i, :seq_len, :].contiguous()
        h_last = out.hidden_states[-1][i, :seq_len, :].contiguous()
        results.append((z_e0, h_mid, h_last, sel_str))
    return results


def build_prompt_emb_from_segments(
    recv: LLMWrapper,
    segments: List[Tuple[str, torch.Tensor]],
    suffix_text: str,
) -> torch.Tensor:
    embed = recv.model.get_input_embeddings()
    dev, dt = recv.device, recv.dtype
    parts = []
    for idx, (lbl, seg_emb) in enumerate(segments):
        lbl_ids = recv.tokenizer.encode(lbl, add_special_tokens=(idx == 0))
        if lbl_ids:
            parts.append(embed(torch.tensor(lbl_ids, dtype=torch.long, device=dev)))
        if seg_emb.numel() > 0:
            parts.append(seg_emb.to(dtype=dt, device=dev))
    suf_ids = recv.tokenizer.encode(suffix_text, add_special_tokens=(len(segments) == 0))
    parts.append(embed(torch.tensor(suf_ids, dtype=torch.long, device=dev)))
    return torch.cat(parts, dim=0)


def build_text_segments(recv: LLMWrapper, labels: List[str], texts: List[str]) -> List[Tuple[str, torch.Tensor]]:
    embed = recv.model.get_input_embeddings()
    dev = recv.device
    segs = []
    with torch.no_grad():
        for lbl, txt in zip(labels, texts):
            ids = recv.tokenizer.encode(txt, add_special_tokens=False)
            emb = embed(torch.tensor(ids, dtype=torch.long, device=dev)) if ids else torch.zeros((0, recv.hidden_size), dtype=recv.dtype, device=dev)
            segs.append((lbl, emb))
    return segs


@torch.inference_mode()
def score_mc_segments(
    recv: LLMWrapper,
    segments: List[Tuple[str, torch.Tensor]],
    suffix_text: str,
    choices: List[str],
) -> int:
    prompt_emb = build_prompt_emb_from_segments(recv, segments, suffix_text)
    embed = recv.model.get_input_embeddings()
    dev, dt = recv.device, recv.dtype
    p_len = prompt_emb.shape[0]
    cand_toks = [recv.tokenizer.encode(" " + c, add_special_tokens=False) for c in choices]
    max_cand = max(len(ct) for ct in cand_toks)
    batch_emb = torch.zeros((len(choices), p_len + max_cand, recv.hidden_size), dtype=dt, device=dev)
    attn_mask = torch.zeros((len(choices), p_len + max_cand), dtype=torch.long, device=dev)
    for i, ct in enumerate(cand_toks):
        ct_emb = embed(torch.tensor(ct, dtype=torch.long, device=dev))
        batch_emb[i, :p_len] = prompt_emb
        batch_emb[i, p_len : p_len + len(ct)] = ct_emb
        attn_mask[i, : p_len + len(ct)] = 1
    out = recv.model(inputs_embeds=batch_emb, attention_mask=attn_mask, use_cache=False)
    logits = out.logits.float()
    scores = []
    for i, ct in enumerate(cand_toks):
        lp = F.log_softmax(logits[i, p_len - 1 : p_len - 1 + len(ct), :], dim=-1)
        tgt = torch.tensor(ct, dtype=torch.long, device=dev)
        scores.append(float(lp.gather(1, tgt.unsqueeze(1)).squeeze(1).mean().item()))
    return int(np.argmax(scores))


@torch.inference_mode()
def greedy_gen_segments(
    recv: LLMWrapper,
    segments: List[Tuple[str, torch.Tensor]],
    suffix_text: str,
    max_new_tokens: int = 20,
) -> str:
    cur_emb = build_prompt_emb_from_segments(recv, segments, suffix_text).unsqueeze(0)
    embed = recv.model.get_input_embeddings()
    dev, dt = recv.device, recv.dtype
    eos_id = recv.tokenizer.eos_token_id
    nl_id = recv.tokenizer.encode("\n", add_special_tokens=False)
    gen_ids: List[int] = []
    past = None
    for _ in range(max_new_tokens):
        out = recv.model(inputs_embeds=cur_emb, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nid = int(out.logits[0, -1, :].argmax().item())
        if eos_id is not None and nid == eos_id:
            break
        if nl_id and nid == nl_id[0] and len(gen_ids) > 0:
            break
        gen_ids.append(nid)
        cur_emb = embed(torch.tensor([[nid]], dtype=torch.long, device=dev)).to(dt)
    txt = recv.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return txt.split("\n")[0].strip()


def multi_seg_ce_loss(
    recv: LLMWrapper,
    batch_segments: List[List[Tuple[str, torch.Tensor]]],
    suffixes: List[str],
    answers: List[str],
) -> torch.Tensor:
    embed = recv.model.get_input_embeddings()
    dev, dt = recv.device, recv.dtype
    seqs, ans_spans, ans_targets = [], [], []
    for segs, suf, ans in zip(batch_segments, suffixes, answers):
        p_emb = build_prompt_emb_from_segments(recv, segs, suf)
        a_ids = recv.tokenizer.encode(" " + ans, add_special_tokens=False)
        if not a_ids:
            continue
        with torch.no_grad():
            a_emb = embed(torch.tensor(a_ids, dtype=torch.long, device=dev))
        seqs.append(torch.cat([p_emb, a_emb], dim=0))
        ans_spans.append((p_emb.shape[0] - 1, len(a_ids)))
        ans_targets.append(a_ids)

    B = len(seqs)
    max_t = max(s.shape[0] for s in seqs)
    D = recv.hidden_size
    batch_emb = torch.zeros((B, max_t, D), dtype=dt, device=dev)
    attn_mask = torch.zeros((B, max_t), dtype=torch.long, device=dev)
    for b, s in enumerate(seqs):
        batch_emb[b, : s.shape[0]] = s
        attn_mask[b, : s.shape[0]] = 1

    out = recv.model(inputs_embeds=batch_emb, attention_mask=attn_mask, use_cache=False)
    logits = out.logits
    losses = []
    for b, ((p0, alen), tids) in enumerate(zip(ans_spans, ans_targets)):
        sl = logits[b, p0 : p0 + alen, :].float()
        tgt = torch.tensor(tids, dtype=torch.long, device=dev)
        losses.append(F.cross_entropy(sl, tgt))
    return torch.stack(losses).mean()


def truncate_units(text: str, max_words: int = 140) -> str:
    matches = list(UNIT_PATTERN.finditer(text))
    return text[: matches[max_words - 1].end()] if len(matches) > max_words else text


def sliced_recon_loss(
    recv: LLMWrapper,
    msgs: torch.Tensor,
    msg_mask: torch.Tensor,
    passages: List[str],
    pref_emb: torch.Tensor,
    rsuf_emb: torch.Tensor,
) -> torch.Tensor:
    """Autoencoding loss casting ONLY the supervised target logits slice to fp32 (huge VRAM savings on 151k-vocab Qwen)."""
    embed = recv.model.get_input_embeddings()
    dev, dt = recv.device, recv.dtype
    eos_id = recv.tokenizer.eos_token_id
    seqs, spans, targets = [], [], []
    for b, p in enumerate(passages):
        valid_msg = msgs[b][msg_mask[b]].to(dt)
        t_ids = recv.tokenizer.encode(p, add_special_tokens=False) + ([eos_id] if eos_id is not None else [])
        with torch.no_grad():
            t_emb = embed(torch.tensor(t_ids, dtype=torch.long, device=dev))
        prefix = torch.cat([pref_emb.to(dt), valid_msg, rsuf_emb.to(dt)], dim=0)
        seqs.append(torch.cat([prefix, t_emb], dim=0))
        spans.append((prefix.shape[0] - 1, len(t_ids)))
        targets.append(t_ids)

    B = len(seqs)
    max_t = max(s.shape[0] for s in seqs)
    batch_emb = torch.zeros((B, max_t, recv.hidden_size), dtype=dt, device=dev)
    attn_mask = torch.zeros((B, max_t), dtype=torch.long, device=dev)
    for b, s in enumerate(seqs):
        batch_emb[b, : s.shape[0]] = s
        attn_mask[b, : s.shape[0]] = 1

    out = recv.model(inputs_embeds=batch_emb, attention_mask=attn_mask, use_cache=False)
    logits = out.logits
    losses = []
    for b, ((p0, tlen), tids) in enumerate(zip(spans, targets)):
        sl = logits[b, p0 : p0 + tlen, :].float()
        tgt = torch.tensor(tids, dtype=torch.long, device=dev)
        losses.append(F.cross_entropy(sl, tgt))
    return torch.stack(losses).mean()


def run_english_workers(
    worker: LLMWrapper,
    texts: List[str],
    task_kind: str,
    max_toks: int,
    batch_size: int = 32,
) -> Tuple[List[str], List[int]]:
    prompts = []
    for t in texts:
        if task_kind == "mbpp":
            msg = (
                "Summarize this Python code concisely (function name, arguments, and exact behavior):\n"
                + t
            )
        else:
            msg = (
                "Extract the exact title, key people, dates, numbers, and facts from this article concisely:\n"
                + t
            )
        prompts.append(
            worker.tokenizer.apply_chat_template(
                [{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True
            )
        )
    return batched_greedy_generate(worker, prompts, max_new_tokens=max_toks, batch_size=batch_size)


@torch.inference_mode()
def decode_doc_packets(
    items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]],
    enc_lat: HubEncoder,
    dec_lat: HubDecoder,
    e0_dec: nn.Module,
    e0_gate: nn.Parameter,
    recv: LLMWrapper,
    use_literal: bool = False,
    rot_mat: torch.Tensor | None = None,
) -> List[torch.Tensor]:
    """Batched decode worker states -> list of Coordinator embeddings (on GPU)."""
    if not items:
        return []
    dev = recv.device
    embed = recv.model.get_input_embeddings()
    B = len(items)
    max_l = max(x[1].shape[0] for x in items)
    d_src = items[0][1].shape[1]
    hm = torch.zeros((B, max_l, d_src), dtype=torch.float32, device=dev)
    hl = torch.zeros((B, max_l, d_src), dtype=torch.float32, device=dev)
    pm = torch.ones((B, max_l), dtype=torch.bool, device=dev)
    for b, x in enumerate(items):
        L = x[1].shape[0]
        hm[b, :L] = x[1].to(dev).float()
        hl[b, :L] = x[2].to(dev).float()
        pm[b, :L] = False
    lats = dec_lat(enc_lat(hm, hl, pm))
    outs = []
    for b, (ze, _, _, ss) in enumerate(items):
        if use_literal:
            s_ids = recv.tokenizer.encode(" " + ss, add_special_tokens=False)
            if s_ids:
                se = embed(torch.tensor(s_ids, dtype=torch.long, device=dev)).float()
                outs.append(torch.cat([lats[b], se * e0_gate], dim=0))
            else:
                outs.append(lats[b])
        else:
            ze_d = ze.to(dev).float()
            if rot_mat is not None:
                ze_d = ze_d @ rot_mat
            de = e0_dec(ze_d)
            outs.append(torch.cat([lats[b], de * e0_gate], dim=0))
    return outs


@torch.inference_mode()
def predecode_doc_bank(
    items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]],
    enc_lat: HubEncoder,
    dec_lat: HubDecoder,
    e0_dec: nn.Module,
    e0_gate: nn.Parameter,
    recv: LLMWrapper,
    use_literal: bool = False,
    rot_mat: torch.Tensor | None = None,
    batch_size: int = 32,
) -> List[torch.Tensor]:
    """Decode each unique doc once in batched mode and keep in CPU bf16."""
    out_all: List[torch.Tensor] = []
    for s in range(0, len(items), batch_size):
        chunk = decode_doc_packets(items[s : s + batch_size], enc_lat, dec_lat, e0_dec, e0_gate, recv, use_literal=use_literal, rot_mat=rot_mat)
        for t in chunk:
            out_all.append(t.to(torch.bfloat16).cpu())
    return out_all


def encode_items_batched_for_cache(
    sender: LLMWrapper,
    texts: List[str],
    e0_enc: nn.Module,
    e0_layers: List[int],
    mid_l: int,
    m_surp_words: int,
    batch_size: int = 16,
    on_cpu: bool = True,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]]:
    out_all = []
    for s in range(0, len(texts), batch_size):
        chunk = extract_sender_hybrid_batch(
            sender, texts[s : s + batch_size], e0_enc, e0_layers, mid_l, m_surp_words=m_surp_words
        )
        for ze, hm, hl, ss in chunk:
            if on_cpu:
                out_all.append((ze.cpu(), hm.cpu(), hl.cpu(), ss))
            else:
                out_all.append((ze, hm, hl, ss))
    return out_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k-latents", type=int, default=6)
    parser.add_argument("--d-hub", type=int, default=1024)
    parser.add_argument("--n-wiki", type=int, default=600)
    parser.add_argument("--n-hotpot-train", type=int, default=400)
    parser.add_argument("--n-hotpot-eval", type=int, default=200)
    parser.add_argument("--s1-steps", type=int, default=550)
    parser.add_argument("--s2-steps", type=int, default=550)
    parser.add_argument("--align-steps", type=int, default=900)
    parser.add_argument("--n-lat-eval", type=int, default=40)
    parser.add_argument("--ckpt-path", type=str, default=os.path.join(REPO_ROOT, "checkpoints", "mbpp_hp_stage.pt"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    # 1. Load clean disjoint datasets
    wiki_paras = load_wiki_paragraphs(args.n_wiki, seed=args.seed)
    mbpp_train_rows, mbpp_test4, mbpp_test8 = prepare_mbpp_splits(seed=args.seed)
    hp_train, hp_eval = prepare_hotpot_splits(args.n_hotpot_train, args.n_hotpot_eval, seed=args.seed)
    print(
        f"Data ready: wiki={len(wiki_paras)}, mbpp_train={len(mbpp_train_rows)}, "
        f"mbpp_test4={len(mbpp_test4)}, mbpp_test8={len(mbpp_test8)}, "
        f"hotpot_train={len(hp_train)}, hotpot_eval={len(hp_eval)}",
        flush=True,
    )

    # 2. Load Coordinator (Qwen2.5-1.5B) + Anchor Worker (SmolLM2-1.7B)
    qwen = LLMWrapper("qwen")
    smol = LLMWrapper("smollm")
    for p in list(qwen.model.parameters()) + list(smol.model.parameters()):
        p.requires_grad_(False)
    dev = qwen.device

    # 3. Shared WikiText-103 E0 Hub (ZERO MBPP, ZERO HotpotQA)
    t_e = time.time()
    smol_lays = FAMILY_SPECS["smollm"][2]
    qwen_lays = FAMILY_SPECS["qwen"][2]
    s_wx = [extract_multilayer_units(smol, p, smol_lays, two_subwords=True, max_words=65)[0] for p in wiki_paras]
    s_wy = [extract_multilayer_units(smol, p, [1], include_layer0_emb=True, two_subwords=True, max_words=65)[1] for p in wiki_paras]
    q_wy = [extract_multilayer_units(qwen, p, [1], include_layer0_emb=True, two_subwords=True, max_words=65)[1] for p in wiki_paras]

    ref_counts, kept_mask, smol_kept, qwen_kept = [], [], [], []
    for sx, sy, qy in zip(s_wx, s_wy, q_wy):
        ok = (sy is not None) and (qy is not None) and (len(sx) == len(sy)) and (len(qy) == len(sy)) and (len(sy) > 0)
        kept_mask.append(ok)
        ref_counts.append(len(sy) if ok else 0)
        if ok:
            smol_kept.append(sy)
            qwen_kept.append(qy)
    Z_e0_hub_np, smol_e0_dec, qwen_e0_dec = fit_hub_e0_pca_and_decoders(
        np.concatenate(smol_kept, 0), np.concatenate(qwen_kept, 0), d_hub=args.d_hub, seed=args.seed
    )
    smol_e0_enc = align_wiki_to_e0_hub(smol, wiki_paras, smol_lays, ref_counts, Z_e0_hub_np, kept_mask, seed=args.seed, epochs=16)
    qwen_e0_enc = align_wiki_to_e0_hub(qwen, wiki_paras, qwen_lays, ref_counts, Z_e0_hub_np, kept_mask, seed=args.seed, epochs=16)
    print(f"Shared WikiText-103 E0 Hub ({Z_e0_hub_np.shape[0]} tokens, {args.d_hub}-d) ready in {time.time() - t_e:.1f}s!", flush=True)

    # Random orthogonal E0 ablation matrix
    Q_rand, _ = torch.linalg.qr(torch.randn(args.d_hub, args.d_hub, generator=torch.Generator().manual_seed(99)))
    Q_rand = Q_rand.to(dev)

    # 4. Cache SmolLM2 train features for WikiText, MBPP train, HotpotQA train
    with torch.no_grad():
        qwen_norm = float(qwen.model.get_input_embeddings().weight[:2000].float().norm(dim=-1).mean().item())
        qwen_pref = qwen.model.get_input_embeddings()(torch.tensor(qwen.tokenizer.encode("Context: ", add_special_tokens=True), dtype=torch.long, device=dev))
        qwen_rsuf = qwen.model.get_input_embeddings()(torch.tensor(qwen.tokenizer.encode("\nRepeat the context exactly:\n", add_special_tokens=False), dtype=torch.long, device=dev))

    smol_mid = FAMILY_SPECS["smollm"][3]
    s_wiki_c = encode_items_batched_for_cache(smol, wiki_paras, smol_e0_enc, smol_lays, smol_mid, m_surp_words=16, on_cpu=True)
    s_mbpp_tr_c = encode_items_batched_for_cache(smol, [c for _, c in mbpp_train_rows], smol_e0_enc, smol_lays, smol_mid, m_surp_words=16, on_cpu=True)
    hp_tr_flat = [d for it in hp_train for d in it["docs_4"]]
    s_hp_tr_c = encode_items_batched_for_cache(smol, hp_tr_flat, smol_e0_enc, smol_lays, smol_mid, m_surp_words=14, on_cpu=True)

    # 5. Train Anchor Relational Hub (SmolLM2 -> K=6 -> Qwen2.5) in BOTH Hybrid_Frozen and K6_LiteralSelWords
    def train_mode(mode_name: str, use_literal: bool):
        torch.manual_seed(args.seed)
        enc_lat = HubEncoder(args.k_latents, smol.hidden_size, d_hub=args.d_hub, n_layers=2, n_heads=16, max_pos=1024).to(dev)
        dec_lat = HubDecoder(args.d_hub, qwen.hidden_size, qwen_norm).to(dev)
        e0_gate = nn.Parameter(torch.ones(1, dtype=torch.float32, device=dev))
        params = list(enc_lat.parameters()) + list(dec_lat.parameters()) + [e0_gate]
        embed_q = qwen.model.get_input_embeddings()

        def pack_docs(doc_items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]]) -> List[torch.Tensor]:
            B = len(doc_items)
            max_l = max(x[1].shape[0] for x in doc_items)
            hm = torch.zeros((B, max_l, smol.hidden_size), dtype=torch.float32, device=dev)
            hl = torch.zeros((B, max_l, smol.hidden_size), dtype=torch.float32, device=dev)
            pm = torch.ones((B, max_l), dtype=torch.bool, device=dev)
            for b, x in enumerate(doc_items):
                L = x[1].shape[0]
                hm[b, :L] = x[1].to(dev).float()
                hl[b, :L] = x[2].to(dev).float()
                pm[b, :L] = False
            lats = dec_lat(enc_lat(hm, hl, pm))
            out_segs = []
            for b, x in enumerate(doc_items):
                if use_literal:
                    sids = qwen.tokenizer.encode(" " + x[3], add_special_tokens=False)
                    if sids:
                        with torch.no_grad():
                            se = embed_q(torch.tensor(sids, dtype=torch.long, device=dev)).float()
                        out_segs.append(torch.cat([lats[b], se * e0_gate], dim=0))
                    else:
                        out_segs.append(lats[b])
                else:
                    de = qwen_e0_dec(x[0].to(dev).float())
                    out_segs.append(torch.cat([lats[b], de * e0_gate], dim=0))
            return out_segs

        # S1: Autoencoding (WikiText + MBPP train + Hotpot train)
        enc_lat.train(); dec_lat.train()
        opt1 = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.01)
        sch1 = make_warmup_cosine_scheduler(opt1, 25, args.s1_steps)
        recon_pool = [
            (truncate_units(wiki_paras[i], 140), s_wiki_c[i]) for i in range(len(wiki_paras))
        ] + [
            (truncate_units(mbpp_train_rows[i][1], 140), s_mbpp_tr_c[i]) for i in range(len(mbpp_train_rows))
        ] + [
            (truncate_units(hp_tr_flat[i], 140), s_hp_tr_c[i]) for i in range(len(hp_tr_flat))
        ]
        for step in range(1, args.s1_steps + 1):
            batch_r = rng.sample(recon_pool, 8)
            ps = [r[0] for r in batch_r]
            segs = pack_docs([r[1] for r in batch_r])
            max_m = max(s.shape[0] for s in segs)
            mpad = torch.zeros((len(segs), max_m, qwen.hidden_size), dtype=torch.float32, device=dev)
            mmask = torch.zeros((len(segs), max_m), dtype=torch.bool, device=dev)
            for b, s in enumerate(segs):
                mpad[b, : s.shape[0]] = s
                mmask[b, : s.shape[0]] = True
            loss = sliced_recon_loss(qwen, mpad, mmask, ps, qwen_pref, qwen_rsuf)
            opt1.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt1.step(); sch1.step()
            if step in (1, args.s1_steps) or step % 125 == 0:
                print(f"  [{mode_name} S1] Step {step:4d}/{args.s1_steps} | recon={loss.item():.4f}", flush=True)

        # S2: End-to-End 4-Agent Swarm QA & Code Localization (all LLMs 100% frozen!)
        opt2 = torch.optim.AdamW(params, lr=2.5e-4, weight_decay=0.01)
        sch2 = make_warmup_cosine_scheduler(opt2, 25, args.s2_steps)
        lbls_4 = ["A", "B", "C", "D"]
        for step in range(1, args.s2_steps + 1):
            if step % 2 == 0:
                # 4-File MBPP train batch (bs=4 -> 16 code docs)
                flat_docs, meta = [], []
                for _ in range(4):
                    gi = rng.randrange(len(mbpp_train_rows))
                    pool = [j for j in range(len(mbpp_train_rows)) if j != gi]
                    ds = [gi] + rng.sample(pool, 3)
                    order = [0, 1, 2, 3]; rng.shuffle(order)
                    f_idxs = [ds[o] for o in order]
                    ai = order.index(0)
                    flat_docs.extend([s_mbpp_tr_c[idx] for idx in f_idxs])
                    meta.append((build_mbpp_suffix(mbpp_train_rows[gi][0], lbls_4), lbls_4[ai]))
                all_segs = pack_docs(flat_docs)
                b_segs = [[(f"\nFile {lbls_4[j]}:\n", all_segs[b * 4 + j]) for j in range(4)] for b in range(4)]
                loss = multi_seg_ce_loss(qwen, b_segs, [m[0] for m in meta], [m[1] for m in meta])
            else:
                # 4-Doc HotpotQA train batch (bs=4 -> 16 wiki docs)
                h_idxs = rng.sample(range(len(hp_train)), 4)
                flat_docs = [s_hp_tr_c[hi * 4 + j] for hi in h_idxs for j in range(4)]
                all_segs = pack_docs(flat_docs)
                b_segs = [[(f"\nDoc {j+1}:\n", all_segs[b * 4 + j]) for j in range(4)] for b in range(4)]
                sufs = [build_hotpot_suffix(hp_train[hi]["question"]) for hi in h_idxs]
                anss = [hp_train[hi]["answer"] for hi in h_idxs]
                loss = multi_seg_ce_loss(qwen, b_segs, sufs, anss)

            opt2.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt2.step(); sch2.step()
            if step in (1, args.s2_steps) or step % 150 == 0:
                print(f"  [{mode_name} S2] Step {step:4d}/{args.s2_steps} | swarm_loss={loss.item():.4f} | gate={e0_gate.item():.3f}", flush=True)

        enc_lat.eval(); dec_lat.eval()
        for p in params:
            p.requires_grad_(False)
        return enc_lat, dec_lat, e0_gate

    os.makedirs(os.path.dirname(args.ckpt_path), exist_ok=True)
    ckpt = torch.load(args.ckpt_path, map_location=dev, weights_only=False) if os.path.exists(args.ckpt_path) else {}

    def load_or_train_mode(mode_name: str, use_literal: bool):
        if mode_name in ckpt:
            print(f"=== Loaded {mode_name} from checkpoint {args.ckpt_path} ===", flush=True)
            enc_lat = HubEncoder(args.k_latents, smol.hidden_size, d_hub=args.d_hub, n_layers=2, n_heads=16, max_pos=1024).to(dev)
            dec_lat = HubDecoder(args.d_hub, qwen.hidden_size, qwen_norm).to(dev)
            gate = nn.Parameter(ckpt[mode_name]["gate"].to(dev))
            enc_lat.load_state_dict(ckpt[mode_name]["enc_lat"]); dec_lat.load_state_dict(ckpt[mode_name]["dec_lat"])
            enc_lat.eval(); dec_lat.eval()
            for p in list(enc_lat.parameters()) + list(dec_lat.parameters()) + [gate]:
                p.requires_grad_(False)
            return enc_lat, dec_lat, gate
        enc_lat, dec_lat, gate = train_mode(mode_name, use_literal)
        ckpt[mode_name] = {"enc_lat": enc_lat.state_dict(), "dec_lat": dec_lat.state_dict(), "gate": gate.detach().cpu()}
        torch.save(ckpt, args.ckpt_path)
        print(f"  Saved stage checkpoint -> {args.ckpt_path} ({mode_name})", flush=True)
        return enc_lat, dec_lat, gate

    print("\n=== Training Anchor Mode 1: Hybrid_Frozen ===", flush=True)
    smol_enc_h, qwen_dec_h, gate_h = load_or_train_mode("Hybrid_Frozen", False)
    print("\n=== Training Anchor Mode 2: K6_LiteralSelWords ===", flush=True)
    smol_enc_l, qwen_dec_l, gate_l = load_or_train_mode("K6_LiteralSelWords", True)

    # 6. Precompute Frozen SmolLM2 Latent Hub Alignment Targets for Zero-Shot Onboarding
    align_pool = s_wiki_c + s_mbpp_tr_c + s_hp_tr_c[:600]
    align_texts = wiki_paras + [c for _, c in mbpp_train_rows] + hp_tr_flat[:600]
    split_pt = int(0.88 * len(align_texts))
    tr_idx = list(range(split_pt))
    av_idx = list(range(split_pt, len(align_texts)))

    @torch.inference_mode()
    def make_targets(enc_m: HubEncoder, idxs: List[int]) -> torch.Tensor:
        zs = []
        for s in range(0, len(idxs), 64):
            sub = [align_pool[i] for i in idxs[s : s + 64]]
            max_l = max(x[1].shape[0] for x in sub)
            hm = torch.zeros((len(sub), max_l, smol.hidden_size), dtype=torch.float32, device=dev)
            hl = torch.zeros((len(sub), max_l, smol.hidden_size), dtype=torch.float32, device=dev)
            pm = torch.ones((len(sub), max_l), dtype=torch.bool, device=dev)
            for b, x in enumerate(sub):
                L = x[1].shape[0]
                hm[b, :L] = x[1].to(dev).float(); hl[b, :L] = x[2].to(dev).float(); pm[b, :L] = False
            zs.append(enc_m(hm, hl, pm))
        return torch.cat(zs, dim=0)

    z_tr_h = make_targets(smol_enc_h, tr_idx); z_av_h = make_targets(smol_enc_h, av_idx)
    z_tr_l = make_targets(smol_enc_l, tr_idx); z_av_l = make_targets(smol_enc_l, av_idx)

    # 7. Prepare Zero-Shot Onboarded Encoders for Qwen, TinyLlama, OLMo-2
    family_models: Dict[str, LLMWrapper] = {"smollm": smol, "qwen": qwen}
    family_e0_encs: Dict[str, nn.Module] = {"smollm": smol_e0_enc, "qwen": qwen_e0_enc}
    family_enc_h: Dict[str, HubEncoder] = {"smollm": smol_enc_h}
    family_enc_l: Dict[str, HubEncoder] = {"smollm": smol_enc_l}
    align_stats: Dict[str, Dict] = {}

    for fk in ["qwen", "tinyllama", "olmo2"]:
        lbl, hf_id, lays, mid_l = FAMILY_SPECS[fk]
        if fk in family_models:
            mdl = family_models[fk]
        else:
            mdl = LLMWrapper(hf_id)
            for p in mdl.model.parameters():
                p.requires_grad_(False)
            family_models[fk] = mdl
            family_e0_encs[fk] = align_wiki_to_e0_hub(mdl, wiki_paras, lays, ref_counts, Z_e0_hub_np, kept_mask, seed=args.seed, epochs=16)

        print(f"\n=== Zero-Shot Aligning {lbl} -> Frozen Universal Hub ===", flush=True)
        tr_c = encode_items_batched_for_cache(mdl, [align_texts[i] for i in tr_idx], family_e0_encs[fk], lays, mid_l, m_surp_words=16, on_cpu=True)
        av_c = encode_items_batched_for_cache(mdl, [align_texts[i] for i in av_idx], family_e0_encs[fk], lays, mid_l, m_surp_words=16, on_cpu=True)
        tr_lat = [(x[1].to(dev), x[2].to(dev)) for x in tr_c]
        av_lat = [(x[1].to(dev), x[2].to(dev)) for x in av_c]

        torch.manual_seed(args.seed)
        enc_h = HubEncoder(args.k_latents, mdl.hidden_size, d_hub=args.d_hub, n_layers=2, n_heads=16, max_pos=1024).to(dev)
        st_h = train_hub_encoder_align(enc_h, tr_lat, z_tr_h, av_lat, z_av_h, steps=args.align_steps, batch_size=64, lr=8e-4, seed=args.seed, label=f"{lbl}-Hyb")
        enc_h.eval()

        torch.manual_seed(args.seed)
        enc_l = HubEncoder(args.k_latents, mdl.hidden_size, d_hub=args.d_hub, n_layers=2, n_heads=16, max_pos=1024).to(dev)
        st_l = train_hub_encoder_align(enc_l, tr_lat, z_tr_l, av_lat, z_av_l, steps=args.align_steps, batch_size=64, lr=8e-4, seed=args.seed, label=f"{lbl}-Lit")
        enc_l.eval()

        family_enc_h[fk] = enc_h
        family_enc_l[fk] = enc_l
        align_stats[lbl] = {"hybrid": st_h, "k6_literal": st_l}
        del tr_lat, av_lat, tr_c, av_c
        gc.collect(); torch.cuda.empty_cache()

    # 8. Helper to cache eval docs per family (m_surp depends on swarm size M!)
    # Unique docs for MBPP & Hotpot eval
    print("\n=== Generating English Swarm Reports & Caching Neuralese Eval States ===", flush=True)
    # Collect all unique texts needed per task so English generation & feature extraction share exact strings
    uniq_mbpp_code = list({f for it in mbpp_test8 for f in it["files"]})
    mbpp_code_idx = {c: i for i, c in enumerate(uniq_mbpp_code)}

    # English reports from Anchor Worker (SmolLM2) AND Mixed Workers for M=4/8/10
    eng_mbpp = {}
    for cap in (16, 40, 80):
        txts, ntoks = run_english_workers(smol, uniq_mbpp_code, "mbpp", cap, batch_size=32)
        eng_mbpp[f"smol_{cap}"] = (txts, ntoks)

    # Pre-cache Neuralese features per family on unique eval docs
    mbpp_feats_4: Dict[str, List] = {}
    mbpp_feats_8: Dict[str, List] = {}
    for fk, mdl in family_models.items():
        lays, mid_l = FAMILY_SPECS[fk][2], FAMILY_SPECS[fk][3]
        mbpp_feats_4[fk] = encode_items_batched_for_cache(mdl, uniq_mbpp_code, family_e0_encs[fk], lays, mid_l, m_surp_words=16, on_cpu=True)
        mbpp_feats_8[fk] = encode_items_batched_for_cache(mdl, uniq_mbpp_code, family_e0_encs[fk], lays, mid_l, m_surp_words=10, on_cpu=True)

    # Evaluate MBPP-4 & MBPP-8
    het_cycle = ["smollm", "tinyllama", "olmo2", "qwen"]

    def eval_mbpp_suite(items: List[Dict], m_files: int, feats_map: Dict[str, List]) -> Dict:
        lbl_hdr = [f"\nFile {chr(ord('A') + j)}:\n" for j in range(m_files)]
        # Baselines (100% shared across swarm configs)
        none_res = [int(score_mc_segments(qwen, [], build_mbpp_suffix(it["prompt"], it["labels"]), it["labels"]) == it["ans_idx"]) for it in items]
        verb_res = [
            int(score_mc_segments(qwen, build_text_segments(qwen, lbl_hdr, it["files"]), build_mbpp_suffix(it["prompt"], it["labels"]), it["labels"]) == it["ans_idx"])
            for it in items
        ]
        eng_res = {}
        eng_tok_stats = {}
        eng_bytes_stats = {}
        for cap in (16, 40, 80):
            etxts, entoks = eng_mbpp[f"smol_{cap}"]
            scores = []
            for it in items:
                msgs = [etxts[mbpp_code_idx[f]] for f in it["files"]]
                scores.append(int(score_mc_segments(qwen, build_text_segments(qwen, lbl_hdr, msgs), build_mbpp_suffix(it["prompt"], it["labels"]), it["labels"]) == it["ans_idx"]))
            eng_res[f"eng_{cap}"] = scores
            eng_tok_stats[f"eng_{cap}"] = float(np.mean(entoks))
            eng_bytes_stats[f"eng_{cap}"] = int(m_files * np.mean([len(s.encode("utf-8")) for s in etxts]))

        # Neuralese routes: Homogeneous SmolLM2->Qwen AND Heterogeneous 4-Family->Qwen
        out_suite = {
            "nothing": bootstrap_ci(none_res),
            "verbatim": bootstrap_ci(verb_res),
            "english": {k: bootstrap_ci(v) for k, v in eng_res.items()},
            "english_toks_per_worker": eng_tok_stats,
            "english_bytes_per_query": eng_bytes_stats,
            "routes": {},
        }
        # Pre-decode unique docs once per family
        bank_h = {fk: predecode_doc_bank(feats_map[fk], family_enc_h[fk], qwen_dec_h, qwen_e0_dec, gate_h, qwen, False) for fk in feats_map}
        bank_l = {fk: predecode_doc_bank(feats_map[fk], family_enc_l[fk], qwen_dec_l, qwen_e0_dec, gate_l, qwen, True) for fk in feats_map}
        bank_r = {fk: predecode_doc_bank(feats_map[fk], family_enc_h[fk], qwen_dec_h, qwen_e0_dec, gate_h, qwen, False, Q_rand) for fk in feats_map}

        for route_name, fk_list in [
            ("SmolLM2->Qwen", ["smollm"] * m_files),
            ("4FamilyHet->Qwen", [het_cycle[j % 4] for j in range(m_files)]),
        ]:
            hyb_scores, lit_scores, shuf_scores, rrot_scores = [], [], [], []
            lit_str_bytes = []
            for i, it in enumerate(items):
                ni = (i + 1) % len(items)
                segs_h, segs_l, segs_rr, segs_shuf = [], [], [], []
                for j, fcode in enumerate(it["files"]):
                    fk = fk_list[j]
                    cidx = mbpp_code_idx[fcode]
                    segs_h.append((lbl_hdr[j], bank_h[fk][cidx]))
                    segs_l.append((lbl_hdr[j], bank_l[fk][cidx]))
                    segs_rr.append((lbl_hdr[j], bank_r[fk][cidx]))
                    lit_str_bytes.append(len(feats_map[fk][cidx][3].encode("utf-8")))
                    n_cidx = mbpp_code_idx[items[ni]["files"][j]]
                    segs_shuf.append((lbl_hdr[j], bank_h[fk][n_cidx]))

                suf = build_mbpp_suffix(it["prompt"], it["labels"])
                hyb_scores.append(int(score_mc_segments(qwen, segs_h, suf, it["labels"]) == it["ans_idx"]))
                lit_scores.append(int(score_mc_segments(qwen, segs_l, suf, it["labels"]) == it["ans_idx"]))
                rrot_scores.append(int(score_mc_segments(qwen, segs_rr, suf, it["labels"]) == it["ans_idx"]))
                shuf_scores.append(int(score_mc_segments(qwen, segs_shuf, suf, it["labels"]) == it["ans_idx"]))

            m_surp = 16 if m_files == 4 else 10
            out_suite["routes"][route_name] = {
                "hybrid": bootstrap_ci(hyb_scores),
                "k6_literal": bootstrap_ci(lit_scores),
                "shuffled": bootstrap_ci(shuf_scores),
                "random_rot_e0": bootstrap_ci(rrot_scores),
                "diff_hyb_vs_eng16": list(paired_bootstrap_diff(hyb_scores, eng_res["eng_16"])),
                "diff_hyb_vs_eng40": list(paired_bootstrap_diff(hyb_scores, eng_res["eng_40"])),
                "diff_hyb_vs_eng80": list(paired_bootstrap_diff(hyb_scores, eng_res["eng_80"])),
                "diff_lit_vs_eng40": list(paired_bootstrap_diff(lit_scores, eng_res["eng_40"])),
                "bytes_per_query": {
                    "hybrid_fp16": m_files * (args.k_latents + 2 * m_surp) * args.d_hub * 2,
                    "k6_literal_fp16": m_files * (args.k_latents * args.d_hub * 2) + int(m_files * np.mean(lit_str_bytes)),
                },
            }
        return out_suite

    mbpp4_res = eval_mbpp_suite(mbpp_test4, 4, mbpp_feats_4)
    mbpp8_res = eval_mbpp_suite(mbpp_test8, 8, mbpp_feats_8)
    print("\n--- MBPP-4 (n=257) ---", flush=True)
    print(f"  Nothing={mbpp4_res['nothing'][0]:.1%} | Eng16={mbpp4_res['english']['eng_16'][0]:.1%} | Eng40={mbpp4_res['english']['eng_40'][0]:.1%} | Eng80={mbpp4_res['english']['eng_80'][0]:.1%} | Verb={mbpp4_res['verbatim'][0]:.1%}", flush=True)
    for rk, rv in mbpp4_res["routes"].items():
        print(f"  {rk:<18s}: Hybrid={rv['hybrid'][0]:.1%} | K6+Lit={rv['k6_literal'][0]:.1%} | Shuf={rv['shuffled'][0]:.1%} | RandRot={rv['random_rot_e0'][0]:.1%}", flush=True)
    print("--- MBPP-8 (n=257) ---", flush=True)
    print(f"  Nothing={mbpp8_res['nothing'][0]:.1%} | Eng16={mbpp8_res['english']['eng_16'][0]:.1%} | Eng40={mbpp8_res['english']['eng_40'][0]:.1%} | Eng80={mbpp8_res['english']['eng_80'][0]:.1%} | Verb={mbpp8_res['verbatim'][0]:.1%}", flush=True)
    for rk, rv in mbpp8_res["routes"].items():
        print(f"  {rk:<18s}: Hybrid={rv['hybrid'][0]:.1%} | K6+Lit={rv['k6_literal'][0]:.1%} | Shuf={rv['shuffled'][0]:.1%} | RandRot={rv['random_rot_e0'][0]:.1%}", flush=True)

    # Free MBPP eval feature maps before HotpotQA caching
    del mbpp_feats_4, mbpp_feats_8
    gc.collect(); torch.cuda.empty_cache()

    # 9. HotpotQA-4Doc & HotpotQA-10Doc Evaluation
    uniq_hp_docs = list({d for it in hp_eval for d in it["docs_10"]})
    hp_doc_idx = {d: i for i, d in enumerate(uniq_hp_docs)}

    eng_hp = {}
    for cap in (16, 40, 80):
        txts, ntoks = run_english_workers(smol, uniq_hp_docs, "hotpot", cap, batch_size=32)
        eng_hp[f"smol_{cap}"] = (txts, ntoks)

    hp_feats_4: Dict[str, List] = {}
    hp_feats_10: Dict[str, List] = {}
    for fk, mdl in family_models.items():
        lays, mid_l = FAMILY_SPECS[fk][2], FAMILY_SPECS[fk][3]
        hp_feats_4[fk] = encode_items_batched_for_cache(mdl, uniq_hp_docs, family_e0_encs[fk], lays, mid_l, m_surp_words=14, on_cpu=True)
        hp_feats_10[fk] = encode_items_batched_for_cache(mdl, uniq_hp_docs, family_e0_encs[fk], lays, mid_l, m_surp_words=8, on_cpu=True)

    def eval_hotpot_suite(key_docs: str, m_docs: int, feats_map: Dict[str, List]) -> Dict:
        lbl_hdr = [f"\nDoc {j+1}:\n" for j in range(m_docs)]
        none_f1, none_em = [], []
        verb_f1, verb_em = [], []
        for it in hp_eval:
            suf = build_hotpot_suffix(it["question"])
            p0 = greedy_gen_segments(qwen, [], suf)
            f, e = token_f1(p0, [it["answer"]]); none_f1.append(f); none_em.append(e)
            pv = greedy_gen_segments(qwen, build_text_segments(qwen, lbl_hdr, it[key_docs]), suf)
            f, e = token_f1(pv, [it["answer"]]); verb_f1.append(f); verb_em.append(e)

        eng_f1, eng_em, eng_toks, eng_bytes = {}, {}, {}, {}
        for cap in (16, 40, 80):
            etxts, entoks = eng_hp[f"smol_{cap}"]
            f1s, ems = [], []
            for it in hp_eval:
                msgs = [etxts[hp_doc_idx[d]] for d in it[key_docs]]
                p = greedy_gen_segments(qwen, build_text_segments(qwen, lbl_hdr, msgs), build_hotpot_suffix(it["question"]))
                f, e = token_f1(p, [it["answer"]]); f1s.append(f); ems.append(e)
            eng_f1[f"eng_{cap}"] = f1s; eng_em[f"eng_{cap}"] = ems
            eng_toks[f"eng_{cap}"] = float(np.mean(entoks))
            eng_bytes[f"eng_{cap}"] = int(m_docs * np.mean([len(s.encode("utf-8")) for s in etxts]))

        out_suite = {
            "nothing_f1": bootstrap_ci(none_f1), "nothing_em": bootstrap_ci(none_em),
            "verbatim_f1": bootstrap_ci(verb_f1), "verbatim_em": bootstrap_ci(verb_em),
            "english_f1": {k: bootstrap_ci(v) for k, v in eng_f1.items()},
            "english_em": {k: bootstrap_ci(v) for k, v in eng_em.items()},
            "english_toks_per_worker": eng_toks,
            "english_bytes_per_query": eng_bytes,
            "routes": {},
        }

        bank_h = {fk: predecode_doc_bank(feats_map[fk], family_enc_h[fk], qwen_dec_h, qwen_e0_dec, gate_h, qwen, False) for fk in feats_map}
        bank_l = {fk: predecode_doc_bank(feats_map[fk], family_enc_l[fk], qwen_dec_l, qwen_e0_dec, gate_l, qwen, True) for fk in feats_map}
        bank_r = {fk: predecode_doc_bank(feats_map[fk], family_enc_h[fk], qwen_dec_h, qwen_e0_dec, gate_h, qwen, False, Q_rand) for fk in feats_map}

        for route_name, fk_list in [
            ("SmolLM2->Qwen", ["smollm"] * m_docs),
            ("4FamilyHet->Qwen", [het_cycle[j % 4] for j in range(m_docs)]),
        ]:
            hf1, hem, lf1, lem, sf1, rf1 = [], [], [], [], [], []
            lit_str_bytes = []
            for i, it in enumerate(hp_eval):
                ni = (i + 1) % len(hp_eval)
                segs_h, segs_l, segs_rr, segs_sh = [], [], [], []
                for j, dtxt in enumerate(it[key_docs]):
                    fk = fk_list[j]
                    didx = hp_doc_idx[dtxt]
                    segs_h.append((lbl_hdr[j], bank_h[fk][didx]))
                    segs_l.append((lbl_hdr[j], bank_l[fk][didx]))
                    segs_rr.append((lbl_hdr[j], bank_r[fk][didx]))
                    lit_str_bytes.append(len(feats_map[fk][didx][3].encode("utf-8")))
                    ndidx = hp_doc_idx[hp_eval[ni][key_docs][j]]
                    segs_sh.append((lbl_hdr[j], bank_h[fk][ndidx]))

                suf = build_hotpot_suffix(it["question"])
                f, e = token_f1(greedy_gen_segments(qwen, segs_h, suf), [it["answer"]]); hf1.append(f); hem.append(e)
                f, e = token_f1(greedy_gen_segments(qwen, segs_l, suf), [it["answer"]]); lf1.append(f); lem.append(e)
                f, _ = token_f1(greedy_gen_segments(qwen, segs_rr, suf), [it["answer"]]); rf1.append(f)
                f, _ = token_f1(greedy_gen_segments(qwen, segs_sh, suf), [it["answer"]]); sf1.append(f)

            m_surp = 14 if m_docs == 4 else 8
            out_suite["routes"][route_name] = {
                "hybrid_f1": bootstrap_ci(hf1), "hybrid_em": bootstrap_ci(hem),
                "k6lit_f1": bootstrap_ci(lf1), "k6lit_em": bootstrap_ci(lem),
                "shuffled_f1": bootstrap_ci(sf1), "random_rot_e0_f1": bootstrap_ci(rf1),
                "diff_hyb_vs_eng16_f1": list(paired_bootstrap_diff(hf1, eng_f1["eng_16"])),
                "diff_hyb_vs_eng40_f1": list(paired_bootstrap_diff(hf1, eng_f1["eng_40"])),
                "diff_hyb_vs_eng80_f1": list(paired_bootstrap_diff(hf1, eng_f1["eng_80"])),
                "diff_lit_vs_eng40_f1": list(paired_bootstrap_diff(lf1, eng_f1["eng_40"])),
                "bytes_per_query": {
                    "hybrid_fp16": m_docs * (args.k_latents + 2 * m_surp) * args.d_hub * 2,
                    "k6_literal_fp16": m_docs * (args.k_latents * args.d_hub * 2) + int(m_docs * np.mean(lit_str_bytes)),
                },
            }
        return out_suite

    hp4_res = eval_hotpot_suite("docs_4", 4, hp_feats_4)
    hp10_res = eval_hotpot_suite("docs_10", 10, hp_feats_10)
    print("\n--- HotpotQA-4Doc (n=250, Open F1 / EM) ---", flush=True)
    print(f"  Nothing F1={hp4_res['nothing_f1'][0]:.1%} | Eng16 F1={hp4_res['english_f1']['eng_16'][0]:.1%} | Eng40 F1={hp4_res['english_f1']['eng_40'][0]:.1%} | Eng80 F1={hp4_res['english_f1']['eng_80'][0]:.1%} | Verb F1={hp4_res['verbatim_f1'][0]:.1%}", flush=True)
    for rk, rv in hp4_res["routes"].items():
        print(f"  {rk:<18s}: Hybrid F1={rv['hybrid_f1'][0]:.1%} (EM={rv['hybrid_em'][0]:.1%}) | K6+Lit F1={rv['k6lit_f1'][0]:.1%} | Shuf={rv['shuffled_f1'][0]:.1%} | RandRot={rv['random_rot_e0_f1'][0]:.1%}", flush=True)
    print("--- HotpotQA-10Doc (n=250, Open F1 / EM) ---", flush=True)
    print(f"  Nothing F1={hp10_res['nothing_f1'][0]:.1%} | Eng16 F1={hp10_res['english_f1']['eng_16'][0]:.1%} | Eng40 F1={hp10_res['english_f1']['eng_40'][0]:.1%} | Eng80 F1={hp10_res['english_f1']['eng_80'][0]:.1%} | Verb F1={hp10_res['verbatim_f1'][0]:.1%}", flush=True)
    for rk, rv in hp10_res["routes"].items():
        print(f"  {rk:<18s}: Hybrid F1={rv['hybrid_f1'][0]:.1%} (EM={rv['hybrid_em'][0]:.1%}) | K6+Lit F1={rv['k6lit_f1'][0]:.1%} | Shuf={rv['shuffled_f1'][0]:.1%} | RandRot={rv['random_rot_e0_f1'][0]:.1%}", flush=True)

    # 10. Unified Live End-to-End Swarm Wall-Clock Latency (batched parallel workers + Coordinator)
    print("\n=== Measuring Live Parallel Swarm Latency ===", flush=True)
    @torch.inference_mode()
    def time_swarm_live(task_type: str, docs_list: List[List[str]], sufs: List[str], labels: List[str] | None, m_surp: int) -> Dict:
        lbl_hdr = [f"\nFile {chr(ord('A') + j)}:\n" if task_type == "mbpp" else f"\nDoc {j+1}:\n" for j in range(len(docs_list[0]))]
        recs: Dict[str, List[float]] = {k: [] for k in ("hybrid_par", "k6lit_par", "eng16_par", "eng40_par", "eng80_par", "verbatim")}
        for idx, (docs, suf) in enumerate(zip(docs_list[: args.n_lat_eval + 2], sufs[: args.n_lat_eval + 2])):
            # Hybrid_Frozen (batched M SmolLM2 workers + Hub + Qwen Coordinator)
            torch.cuda.synchronize(); ts = time.perf_counter()
            chunk = extract_sender_hybrid_batch(smol, docs, smol_e0_enc, smol_lays, smol_mid, m_surp_words=m_surp)
            segs = [(lbl_hdr[j], d) for j, d in enumerate(decode_doc_packets(chunk, smol_enc_h, qwen_dec_h, qwen_e0_dec, gate_h, qwen, False))]
            if task_type == "mbpp":
                _ = score_mc_segments(qwen, segs, suf, labels)
            else:
                _ = greedy_gen_segments(qwen, segs, suf)
            torch.cuda.synchronize(); t_hyb = 1000.0 * (time.perf_counter() - ts)

            # K6_LiteralSelWords
            torch.cuda.synchronize(); ts = time.perf_counter()
            chunk = extract_sender_hybrid_batch(smol, docs, smol_e0_enc, smol_lays, smol_mid, m_surp_words=m_surp)
            segs = [(lbl_hdr[j], d) for j, d in enumerate(decode_doc_packets(chunk, smol_enc_l, qwen_dec_l, qwen_e0_dec, gate_l, qwen, True))]
            if task_type == "mbpp":
                _ = score_mc_segments(qwen, segs, suf, labels)
            else:
                _ = greedy_gen_segments(qwen, segs, suf)
            torch.cuda.synchronize(); t_lit = 1000.0 * (time.perf_counter() - ts)

            t_eng = {}
            for cap in (16, 40, 80):
                torch.cuda.synchronize(); ts = time.perf_counter()
                etxts, _ = run_english_workers(smol, docs, task_type, cap, batch_size=len(docs))
                segs_e = build_text_segments(qwen, lbl_hdr, etxts)
                if task_type == "mbpp":
                    _ = score_mc_segments(qwen, segs_e, suf, labels)
                else:
                    _ = greedy_gen_segments(qwen, segs_e, suf)
                torch.cuda.synchronize(); t_eng[cap] = 1000.0 * (time.perf_counter() - ts)

            torch.cuda.synchronize(); ts = time.perf_counter()
            segs_v = build_text_segments(qwen, lbl_hdr, docs)
            if task_type == "mbpp":
                _ = score_mc_segments(qwen, segs_v, suf, labels)
            else:
                _ = greedy_gen_segments(qwen, segs_v, suf)
            torch.cuda.synchronize(); t_verb = 1000.0 * (time.perf_counter() - ts)

            if idx >= 2:
                recs["hybrid_par"].append(t_hyb); recs["k6lit_par"].append(t_lit)
                recs["eng16_par"].append(t_eng[16]); recs["eng40_par"].append(t_eng[40]); recs["eng80_par"].append(t_eng[80])
                recs["verbatim"].append(t_verb)
        return {k: {"median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95))} for k, v in recs.items()}

    latency = {
        "mbpp_4": time_swarm_live("mbpp", [it["files"] for it in mbpp_test4], [build_mbpp_suffix(it["prompt"], it["labels"]) for it in mbpp_test4], mbpp_test4[0]["labels"], 16),
        "mbpp_8": time_swarm_live("mbpp", [it["files"] for it in mbpp_test8], [build_mbpp_suffix(it["prompt"], it["labels"]) for it in mbpp_test8], mbpp_test8[0]["labels"], 10),
        "hotpot_4": time_swarm_live("hotpot", [it["docs_4"] for it in hp_eval], [build_hotpot_suffix(it["question"]) for it in hp_eval], None, 14),
        "hotpot_10": time_swarm_live("hotpot", [it["docs_10"] for it in hp_eval], [build_hotpot_suffix(it["question"]) for it in hp_eval], None, 8),
    }
    for lk, lv in latency.items():
        print(
            f"  [Latency {lk}] Hybrid={lv['hybrid_par']['median_ms']:.1f}ms | "
            f"K6+Lit={lv['k6lit_par']['median_ms']:.1f}ms | "
            f"Eng16={lv['eng16_par']['median_ms']:.1f}ms | "
            f"Eng40={lv['eng40_par']['median_ms']:.1f}ms | "
            f"Eng80={lv['eng80_par']['median_ms']:.1f}ms",
            flush=True,
        )

    for mdl in family_models.values():
        mdl.close()

    os.makedirs(os.path.join(REPO_ROOT, "results"), exist_ok=True)
    out_path = os.path.join(REPO_ROOT, "results", "mbpp_hotpot_hybrid_swarm.json")
    with open(out_path, "w") as f:
        json.dump(
            {
                "config": vars(args),
                "elapsed_sec": round(time.time() - t0, 1),
                "align_stats": align_stats,
                "mbpp_4": mbpp4_res,
                "mbpp_8": mbpp8_res,
                "hotpot_4": hp4_res,
                "hotpot_10": hp10_res,
                "latency_ms": latency,
            },
            f,
            indent=2,
        )
    print(f"Saved to {out_path} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
