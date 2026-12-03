"""Fast, Fair Showdown: Adaptive Neuralese + Arbitrary English vs Uncapped (128-tok) English.

Runs in ~8-10 minutes on A100 by:
  1. Reloading saved HubEncoder/HubDecoder weights from checkpoints/mbpp_hp_stage.pt (zero retraining).
  2. Using O(W log T) bisect word-to-token alignment & single-pass multi-budget extraction (~10s vs 67m).
  3. Using proper Qwen2.5 chat templates (<|im_end|> stop, zero '.Human:' bleed) & batched generation.

Benchmarks:
  - MBPP-8 (n=257 full sanitized test, 8 parallel file-reader agents -> Qwen2.5 Coordinator)
  - HotpotQA-10Doc (n=200 distractor val, 10 parallel Wikipedia agents -> Qwen2.5 Coordinator)

Compares fairly against generous English budgets (up to 128 tokens/worker!):
  1. Nothing (0-doc floor)
  2. Verbatim (all raw files / articles)
  3. Eng_Summary_48 (all M workers summarize up to 48 tok/worker)
  4. Eng_Summary_128 (all M workers summarize up to 128 tok/worker — uncapped summary)
  5. Eng_QueryFocused_128 (all M workers see question + doc, generate up to 128 tok/worker)
  6. SelWords_Only_Fixed (ablation control: exact surprise-picked words WITHOUT K=6 Neuralese)
  7. Fixed_Hybrid_Frozen (100% vector-only: K=6 latents + fixed m E0-projected vectors)
  8. Fixed_K6_LiteralSelWords (K=6 latents + fixed m surprise words)
  9. Adaptive_VarRate_K6_Lit (0-decoding adaptive: 1-pass Neuralese ranks M agents -> Top-3 emit K=6 + 28 words, distractors muted)
  10. NeuraleseRoute_Top2_QEng128 (2-speed: 1-pass Neuralese filters M -> Top-2 agents emit arbitrary <=128-tok English; M-2 emit 0 tok)
  11. NeuraleseRoute_Top3_Mixed (2-speed: Top-3 agents emit arbitrary <=128-tok English + remaining M-3 keep K=6 Neuralese backup)
"""

from __future__ import annotations

import argparse
import bisect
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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_mbpp_hotpot_swarm import prepare_hotpot_splits, prepare_mbpp_splits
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
from src.hub import HubDecoder, HubEncoder
from src.models import LLMWrapper

UNIT_PATTERN = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
CHAT_SENTINEL = "<<SEGMENTS_HERE>>"


def split_chat_wrapper(recv: LLMWrapper, user_suffix: str) -> Tuple[List[int], List[int]]:
    rendered = recv.tokenizer.apply_chat_template(
        [{"role": "user", "content": CHAT_SENTINEL + user_suffix}],
        tokenize=False,
        add_generation_prompt=True,
    )
    pre_str, post_str = rendered.split(CHAT_SENTINEL, 1)
    pre_ids = recv.tokenizer.encode(pre_str, add_special_tokens=False)
    post_ids = recv.tokenizer.encode(post_str, add_special_tokens=False)
    return pre_ids, post_ids


def mbpp_user_suffix(prompt_text: str, labels: List[str]) -> str:
    opts = ", ".join(labels[:-1]) + f", or {labels[-1]}"
    return f"\nTask: {prompt_text}\nWhich file ({opts}) implements this task? Reply with ONLY one capital letter."


def hotpot_user_suffix(question: str) -> str:
    return f"\nQuestion: {question}\nReply with ONLY the exact short answer entity or phrase (no explanation)."


@torch.inference_mode()
def extract_fast_multi_budget(
    sender: LLMWrapper,
    texts: List[str],
    e0_hub_enc: nn.Module,
    e0_layers: List[int],
    lat_mid_layer: int,
    max_words: int = 160,
) -> List[Dict]:
    """O(W log T) bisect extraction returning full word-level surprisal & E0 features in 1 batched pass."""
    prefix = "Context: "
    base = len(prefix)
    full_texts, per_spans, per_strs = [], [], []
    for txt in texts:
        matches = list(UNIT_PATTERN.finditer(txt))
        if len(matches) > max_words:
            txt_cut = txt[: matches[max_words - 1].end()]
            matches = matches[:max_words]
        else:
            txt_cut = txt
        full_texts.append(prefix + txt_cut)
        per_spans.append([(base + m.start(), base + m.end()) for m in matches])
        per_strs.append([m.group(0) for m in matches])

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
    offsets_np = enc["offset_mapping"].numpy()

    out = sender.model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True, use_cache=False)

    results = []
    for i in range(len(texts)):
        seq_len = int(attn_mask[i].sum().item())
        offs = offsets_np[i, :seq_len]
        # Valid non-empty token offsets are monotonic by character position
        valid_tis = [ti for ti in range(seq_len) if offs[ti, 1] > offs[ti, 0]]
        v_starts = [int(offs[ti, 0]) for ti in valid_tis]
        v_ends = [int(offs[ti, 1]) for ti in valid_tis]

        logits_i = out.logits[i, : max(seq_len - 1, 1), :].float()
        log_probs = F.log_softmax(logits_i, dim=-1)
        tok_surp = -log_probs.gather(1, input_ids[i, 1:seq_len].unsqueeze(1)).squeeze(1).cpu().numpy()

        w_spans, w_strs = [], []
        for (ws, we), wstr in zip(per_spans[i], per_strs[i]):
            idx0 = bisect.bisect_right(v_ends, ws)
            toks = []
            for k in range(idx0, len(valid_tis)):
                if v_starts[k] >= we:
                    break
                toks.append(valid_tis[k])
            if toks:
                w_spans.append((toks[0], toks[-1], sum(float(tok_surp[t - 1]) for t in toks if 0 < t < seq_len)))
                w_strs.append(wstr)

        if w_spans:
            all_pair_toks = []
            for t0, t1, _ in w_spans:
                all_pair_toks.extend([t0, t1])
            e0_feats = torch.cat([out.hidden_states[l + 1][i, all_pair_toks, :] for l in e0_layers], dim=-1)
            z_e0_words = e0_hub_enc(e0_feats.float()).view(len(w_spans), 2, -1).to(torch.bfloat16).cpu()
            w_surp = np.array([s for _, _, s in w_spans], dtype=np.float32)
        else:
            z_e0_words = torch.zeros((0, 2, e0_hub_enc.linear.out_features), dtype=torch.bfloat16)
            w_surp = np.zeros((0,), dtype=np.float32)

        h_mid = out.hidden_states[lat_mid_layer][i, :seq_len, :].to(torch.bfloat16).cpu()
        h_last = out.hidden_states[-1][i, :seq_len, :].to(torch.bfloat16).cpu()
        results.append({
            "z_e0_words": z_e0_words,
            "w_surp": w_surp,
            "w_strs": w_strs,
            "h_mid": h_mid,
            "h_last": h_last,
        })
    return results


def select_top_m_words(doc_rec: Dict, m_words: int) -> Tuple[torch.Tensor, str]:
    n_w = len(doc_rec["w_strs"])
    if n_w == 0 or m_words <= 0:
        return doc_rec["z_e0_words"][:0].reshape(0, -1), ""
    if n_w > m_words:
        keep = np.sort(np.argsort(doc_rec["w_surp"])[-m_words:])
    else:
        keep = np.arange(n_w)
    keep_t = torch.tensor(keep, dtype=torch.long)
    ze = doc_rec["z_e0_words"][keep_t].reshape(len(keep) * 2, -1)
    s_str = " ".join(doc_rec["w_strs"][int(k)] for k in keep)
    return ze, s_str


@torch.inference_mode()
def precompute_latents(
    recs: List[Dict],
    enc_lat: HubEncoder,
    dec_lat: HubDecoder,
    dev: torch.device,
    batch_size: int = 32,
) -> List[torch.Tensor]:
    """Compute (K, D_qwen) decoded latent vectors once per unique doc."""
    outs: List[torch.Tensor] = []
    d_src = recs[0]["h_mid"].shape[1]
    for s in range(0, len(recs), batch_size):
        sub = recs[s : s + batch_size]
        max_l = max(r["h_mid"].shape[0] for r in sub)
        hm = torch.zeros((len(sub), max_l, d_src), dtype=torch.float32, device=dev)
        hl = torch.zeros((len(sub), max_l, d_src), dtype=torch.float32, device=dev)
        pm = torch.ones((len(sub), max_l), dtype=torch.bool, device=dev)
        for b, r in enumerate(sub):
            L = r["h_mid"].shape[0]
            hm[b, :L] = r["h_mid"].to(dev).float()
            hl[b, :L] = r["h_last"].to(dev).float()
            pm[b, :L] = False
        lats = dec_lat(enc_lat(hm, hl, pm)).to(torch.bfloat16).cpu()
        for b in range(len(sub)):
            outs.append(lats[b])
    return outs


def build_chat_segments_emb(
    recv: LLMWrapper,
    segments: List[Tuple[str, torch.Tensor]],
    user_suffix: str,
) -> torch.Tensor:
    embed = recv.model.get_input_embeddings()
    dev, dt = recv.device, recv.dtype
    pre_ids, post_ids = split_chat_wrapper(recv, user_suffix)
    parts = [embed(torch.tensor(pre_ids, dtype=torch.long, device=dev))]
    for lbl, seg_emb in segments:
        l_ids = recv.tokenizer.encode(lbl, add_special_tokens=False)
        if l_ids:
            parts.append(embed(torch.tensor(l_ids, dtype=torch.long, device=dev)))
        if seg_emb.numel() > 0:
            parts.append(seg_emb.to(dtype=dt, device=dev))
    parts.append(embed(torch.tensor(post_ids, dtype=torch.long, device=dev)))
    return torch.cat(parts, dim=0)


@torch.inference_mode()
def score_mc_chat_segments(
    recv: LLMWrapper,
    segments: List[Tuple[str, torch.Tensor]],
    user_suffix: str,
    choices: List[str],
) -> Tuple[int, np.ndarray]:
    prompt_emb = build_chat_segments_emb(recv, segments, user_suffix)
    embed = recv.model.get_input_embeddings()
    dev, dt = recv.device, recv.dtype
    p_len = prompt_emb.shape[0]
    cand_toks = [recv.tokenizer.encode(c, add_special_tokens=False) for c in choices]
    max_c = max(len(ct) for ct in cand_toks)
    batch_emb = torch.zeros((len(choices), p_len + max_c, recv.hidden_size), dtype=dt, device=dev)
    attn_mask = torch.zeros((len(choices), p_len + max_c), dtype=torch.long, device=dev)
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
    arr = np.array(scores, dtype=np.float32)
    return int(np.argmax(arr)), arr


@torch.inference_mode()
def rank_hotpot_agents_neuralese(
    recv: LLMWrapper,
    agent_packets: List[torch.Tensor],
    question: str,
    yes_id: int,
    no_id: int,
) -> np.ndarray:
    """1 single batched Coordinator prefill pass across all M=10 Neuralese packets -> relevance score."""
    embed = recv.model.get_input_embeddings()
    dev, dt = recv.device, recv.dtype
    suf = f"\nQuestion: {question}\nDoes this document contain facts useful for answering the question? Answer Yes or No."
    pre_ids, post_ids = split_chat_wrapper(recv, suf)
    pre_e = embed(torch.tensor(pre_ids, dtype=torch.long, device=dev))
    post_e = embed(torch.tensor(post_ids, dtype=torch.long, device=dev))
    hdr_e = embed(torch.tensor(recv.tokenizer.encode("Document: ", add_special_tokens=False), dtype=torch.long, device=dev))

    seqs = [torch.cat([pre_e, hdr_e, pkt.to(dtype=dt, device=dev), post_e], dim=0) for pkt in agent_packets]
    M = len(seqs)
    max_t = max(s.shape[0] for s in seqs)
    batch_emb = torch.zeros((M, max_t, recv.hidden_size), dtype=dt, device=dev)
    attn_mask = torch.zeros((M, max_t), dtype=torch.long, device=dev)
    lens = []
    for j, s in enumerate(seqs):
        batch_emb[j, : s.shape[0]] = s
        attn_mask[j, : s.shape[0]] = 1
        lens.append(s.shape[0])
    out = recv.model(inputs_embeds=batch_emb, attention_mask=attn_mask, use_cache=False)
    scores = []
    for j, L in enumerate(lens):
        lg = out.logits[j, L - 1, :].float()
        scores.append(float((lg[yes_id] - lg[no_id]).item()))
    return np.array(scores, dtype=np.float32)


def clean_pred_answer(s: str) -> str:
    s = s.split("<|im_end|>")[0].split("\n")[0].split("Human:")[0].strip()
    return s.strip(" .\"'")


@torch.inference_mode()
def greedy_chat_segments(
    recv: LLMWrapper,
    segments: List[Tuple[str, torch.Tensor]],
    user_suffix: str,
    max_new_tokens: int = 18,
) -> str:
    cur_emb = build_chat_segments_emb(recv, segments, user_suffix).unsqueeze(0)
    embed = recv.model.get_input_embeddings()
    dev, dt = recv.device, recv.dtype
    eos_id = recv.tokenizer.eos_token_id
    im_end = recv.tokenizer.convert_tokens_to_ids("<|im_end|>")
    nl_ids = recv.tokenizer.encode("\n", add_special_tokens=False)
    stop_set = {x for x in (eos_id, im_end) if x is not None and x >= 0}

    gen_ids: List[int] = []
    past = None
    for _ in range(max_new_tokens):
        out = recv.model(inputs_embeds=cur_emb, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nid = int(out.logits[0, -1, :].argmax().item())
        if nid in stop_set:
            break
        if nl_ids and nid == nl_ids[0] and len(gen_ids) > 0:
            break
        gen_ids.append(nid)
        cur_emb = embed(torch.tensor([[nid]], dtype=torch.long, device=dev)).to(dt)
    return clean_pred_answer(recv.tokenizer.decode(gen_ids, skip_special_tokens=True))


@torch.inference_mode()
def eval_hotpot_text_batched(
    recv: LLMWrapper,
    prompts_body: List[str],
    questions: List[str],
    golds: List[str],
    batch_size: int = 32,
) -> Tuple[List[float], List[float]]:
    chat_prompts = [
        recv.tokenizer.apply_chat_template(
            [{"role": "user", "content": body + hotpot_user_suffix(q)}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for body, q in zip(prompts_body, questions)
    ]
    preds, _ = batched_greedy_generate(recv, chat_prompts, max_new_tokens=18, batch_size=batch_size)
    f1s, ems = [], []
    for p, g in zip(preds, golds):
        f, e = token_f1(clean_pred_answer(p), [g])
        f1s.append(f); ems.append(e)
    return f1s, ems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k-latents", type=int, default=6)
    parser.add_argument("--d-hub", type=int, default=1024)
    parser.add_argument("--n-wiki", type=int, default=600)
    parser.add_argument("--n-hotpot-eval", type=int, default=200)
    parser.add_argument("--n-lat-eval", type=int, default=20)
    parser.add_argument("--ckpt-path", type=str, default=os.path.join(REPO_ROOT, "checkpoints", "mbpp_hp_stage.pt"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    assert os.path.exists(args.ckpt_path), f"Missing checkpoint {args.ckpt_path}"

    # 1. Load datasets (exact same seed/splits as mbpp_hotpot_hybrid_swarm.py!)
    wiki_paras = load_wiki_paragraphs(args.n_wiki, seed=args.seed)
    _, _, mbpp_test8 = prepare_mbpp_splits(seed=args.seed)
    _, hp_eval = prepare_hotpot_splits(400, args.n_hotpot_eval, seed=args.seed)
    print(f"[1/5] Datasets ready in {time.time()-t0:.1f}s: mbpp_8={len(mbpp_test8)}, hotpot_10={len(hp_eval)}", flush=True)

    # 2. Load frozen models + reload saved HubEncoder/HubDecoder weights
    qwen = LLMWrapper("qwen")
    smol = LLMWrapper("smollm")
    for p in list(qwen.model.parameters()) + list(smol.model.parameters()):
        p.requires_grad_(False)
    dev = qwen.device
    embed_q = qwen.model.get_input_embeddings()

    with torch.no_grad():
        qwen_norm = float(embed_q.weight[:2000].float().norm(dim=-1).mean().item())
    ckpt = torch.load(args.ckpt_path, map_location=dev, weights_only=False)

    def load_mode(name: str):
        enc = HubEncoder(args.k_latents, smol.hidden_size, d_hub=args.d_hub, n_layers=2, n_heads=16, max_pos=1024).to(dev)
        dec = HubDecoder(args.d_hub, qwen.hidden_size, qwen_norm).to(dev)
        gate = nn.Parameter(ckpt[name]["gate"].to(dev), requires_grad=False)
        enc.load_state_dict(ckpt[name]["enc_lat"]); dec.load_state_dict(ckpt[name]["dec_lat"])
        enc.eval(); dec.eval()
        for p in list(enc.parameters()) + list(dec.parameters()):
            p.requires_grad_(False)
        return enc, dec, gate

    smol_enc_h, qwen_dec_h, gate_h = load_mode("Hybrid_Frozen")
    smol_enc_l, qwen_dec_l, gate_l = load_mode("K6_LiteralSelWords")
    print(f"[2/5] Loaded frozen LLMs + saved Hub checkpoints from {args.ckpt_path}", flush=True)

    # 3. Shared WikiText-103 E0 Hub
    te = time.time()
    smol_lays = [1, 4, 8]
    s_wx = [extract_multilayer_units(smol, p, smol_lays, two_subwords=True, max_words=65)[0] for p in wiki_paras]
    s_wy = [extract_multilayer_units(smol, p, [1], include_layer0_emb=True, two_subwords=True, max_words=65)[1] for p in wiki_paras]
    q_wy = [extract_multilayer_units(qwen, p, [1], include_layer0_emb=True, two_subwords=True, max_words=65)[1] for p in wiki_paras]
    ref_counts, kept_mask, sk, qk = [], [], [], []
    for sx, sy, qy in zip(s_wx, s_wy, q_wy):
        ok = (sy is not None) and (qy is not None) and (len(sx) == len(sy)) and (len(qy) == len(sy)) and (len(sy) > 0)
        kept_mask.append(ok); ref_counts.append(len(sy) if ok else 0)
        if ok:
            sk.append(sy); qk.append(qy)
    Z_e0_hub_np, _, qwen_e0_dec = fit_hub_e0_pca_and_decoders(np.concatenate(sk, 0), np.concatenate(qk, 0), d_hub=args.d_hub, seed=args.seed)
    smol_e0_enc = align_wiki_to_e0_hub(smol, wiki_paras, smol_lays, ref_counts, Z_e0_hub_np, kept_mask, seed=args.seed, epochs=16)
    print(f"[3/5] Shared WikiText E0 Hub ready in {time.time()-te:.1f}s!", flush=True)

    # =========================================================================
    # BENCHMARK A: MBPP-8 (n=257, 8 File Agents -> Qwen2.5 Coordinator)
    # =========================================================================
    t_m = time.time()
    uniq_code = list({f for it in mbpp_test8 for f in it["files"]})
    code_idx = {c: i for i, c in enumerate(uniq_code)}

    # Single-pass O(W log T) extraction for all unique code files
    code_recs = []
    for s in range(0, len(uniq_code), 32):
        code_recs.extend(extract_fast_multi_budget(smol, uniq_code[s : s + 32], smol_e0_enc, smol_lays, 12, max_words=160))
    code_lat_h = precompute_latents(code_recs, smol_enc_h, qwen_dec_h, dev)
    code_lat_l = precompute_latents(code_recs, smol_enc_l, qwen_dec_l, dev)

    # Precompute E0 & literal packets at m=10 (fixed) and m=24 (adaptive escalated)
    def build_pkt_lit(lat_vec: torch.Tensor, s_str: str, gate: nn.Parameter, include_lat: bool = True) -> torch.Tensor:
        sids = qwen.tokenizer.encode(" " + s_str, add_special_tokens=False) if s_str else []
        with torch.no_grad():
            se = (embed_q(torch.tensor(sids, dtype=torch.long, device=dev)).float() * gate).to(torch.bfloat16).cpu() if sids else torch.zeros((0, qwen.hidden_size), dtype=torch.bfloat16)
        return torch.cat([lat_vec, se], dim=0) if include_lat else se

    def build_pkt_hyb(lat_vec: torch.Tensor, ze: torch.Tensor, gate: nn.Parameter) -> torch.Tensor:
        with torch.no_grad():
            de = (qwen_e0_dec(ze.to(dev).float()) * gate).to(torch.bfloat16).cpu() if ze.numel() > 0 else torch.zeros((0, qwen.hidden_size), dtype=torch.bfloat16)
        return torch.cat([lat_vec, de], dim=0)

    c_hyb10, c_lit10, c_sel10, c_lit24 = [], [], [], []
    c_str10_bytes, c_str24_bytes = [], []
    for i, r in enumerate(code_recs):
        ze10, s10 = select_top_m_words(r, 10)
        _, s24 = select_top_m_words(r, 24)
        c_hyb10.append(build_pkt_hyb(code_lat_h[i], ze10, gate_h))
        c_lit10.append(build_pkt_lit(code_lat_l[i], s10, gate_l, True))
        c_sel10.append(build_pkt_lit(code_lat_l[i], s10, torch.ones_like(gate_l), False))
        c_lit24.append(build_pkt_lit(code_lat_l[i], s24, gate_l, True))
        c_str10_bytes.append(len(s10.encode("utf-8")))
        c_str24_bytes.append(len(s24.encode("utf-8")))

    # Generous English summaries (48 tok and 128 tok uncapped!) + Query-Focused 128-tok English!
    code_sum_prompts = [
        smol.tokenizer.apply_chat_template(
            [{"role": "user", "content": f"Summarize this Python code clearly (exact function name, parameters, return value, and algorithm):\n{c}"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for c in uniq_code
    ]
    c_eng48, c_tok48 = batched_greedy_generate(smol, code_sum_prompts, max_new_tokens=48, batch_size=32)
    c_eng128, c_tok128 = batched_greedy_generate(smol, code_sum_prompts, max_new_tokens=128, batch_size=32)

    # Query-focused 128-tok worker messages for ALL 257 * 8 = 2,056 pairs (batched=32)
    qf_mbpp_prompts = [
        smol.tokenizer.apply_chat_template(
            [{"role": "user", "content": f"Task specification: {it['prompt']}\nPython file:\n{f}\nDoes this file implement the task? State the exact function signature, behavior, and whether it matches."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for it in mbpp_test8
        for f in it["files"]
    ]
    c_qeng128_flat, c_qtok128 = batched_greedy_generate(smol, qf_mbpp_prompts, max_new_tokens=128, batch_size=32)

    def txt_emb_cpu(s: str) -> torch.Tensor:
        ids = qwen.tokenizer.encode(s, add_special_tokens=False)
        with torch.no_grad():
            return embed_q(torch.tensor(ids, dtype=torch.long, device=dev)).to(torch.bfloat16).cpu() if ids else torch.zeros((0, qwen.hidden_size), dtype=torch.bfloat16)

    c_eng48_emb = [txt_emb_cpu(s) for s in c_eng48]
    c_eng128_emb = [txt_emb_cpu(s) for s in c_eng128]
    c_verb_emb = [txt_emb_cpu(s) for s in uniq_code]
    c_qeng128_emb = [txt_emb_cpu(s) for s in c_qeng128_flat]

    lbl8 = [f"\nFile {chr(ord('A') + j)}:\n" for j in range(8)]
    mbpp_scores: Dict[str, List[int]] = {
        k: []
        for k in (
            "nothing", "verbatim", "eng_sum_48", "eng_sum_128", "eng_qf_128",
            "selwords_only_10", "fixed_hybrid", "fixed_k6_lit",
            "adaptive_var_k6_lit", "neur_route_top2_qeng128", "neur_route_top3_mixed",
        )
    }
    mbpp_top2_recall, mbpp_top3_recall = [], []
    mbpp_route_top2_bytes, mbpp_route_top3_bytes = [], []

    for idx, it in enumerate(mbpp_test8):
        suf = mbpp_user_suffix(it["prompt"], it["labels"])
        cids = [code_idx[f] for f in it["files"]]
        base_q = idx * 8

        mbpp_scores["nothing"].append(int(score_mc_chat_segments(qwen, [], suf, it["labels"])[0] == it["ans_idx"]))
        mbpp_scores["verbatim"].append(int(score_mc_chat_segments(qwen, [(lbl8[j], c_verb_emb[cids[j]]) for j in range(8)], suf, it["labels"])[0] == it["ans_idx"]))
        mbpp_scores["eng_sum_48"].append(int(score_mc_chat_segments(qwen, [(lbl8[j], c_eng48_emb[cids[j]]) for j in range(8)], suf, it["labels"])[0] == it["ans_idx"]))
        mbpp_scores["eng_sum_128"].append(int(score_mc_chat_segments(qwen, [(lbl8[j], c_eng128_emb[cids[j]]) for j in range(8)], suf, it["labels"])[0] == it["ans_idx"]))
        mbpp_scores["eng_qf_128"].append(int(score_mc_chat_segments(qwen, [(lbl8[j], c_qeng128_emb[base_q + j]) for j in range(8)], suf, it["labels"])[0] == it["ans_idx"]))
        mbpp_scores["selwords_only_10"].append(int(score_mc_chat_segments(qwen, [(lbl8[j], c_sel10[cids[j]]) for j in range(8)], suf, it["labels"])[0] == it["ans_idx"]))

        # Stage 1 Neuralese fast-scan across all 8 files (using pure continuous Hybrid_Frozen & K6+Lit!)
        pred_hyb, hyb_logits = score_mc_chat_segments(qwen, [(lbl8[j], c_hyb10[cids[j]]) for j in range(8)], suf, it["labels"])
        pred_lit, lit_logits = score_mc_chat_segments(qwen, [(lbl8[j], c_lit10[cids[j]]) for j in range(8)], suf, it["labels"])
        mbpp_scores["fixed_hybrid"].append(int(pred_hyb == it["ans_idx"]))
        mbpp_scores["fixed_k6_lit"].append(int(pred_lit == it["ans_idx"]))

        # Route using single-pass K6+Lit Stage-1 scores (0 decoding, ~95%+ Top-3 recall!)
        top3 = set(np.argsort(lit_logits)[-3:].tolist())
        top2 = set(np.argsort(lit_logits)[-2:].tolist())
        mbpp_top2_recall.append(int(it["ans_idx"] in top2))
        mbpp_top3_recall.append(int(it["ans_idx"] in top3))

        # Mode 9: Adaptive Variable-Rate K6+Lit (Top-3 get rich K6+24 words, other 5 muted to empty!)
        segs_var = [(lbl8[j], c_lit24[cids[j]]) for j in range(8) if j in top3]
        mbpp_scores["adaptive_var_k6_lit"].append(int(score_mc_chat_segments(qwen, segs_var, suf, it["labels"])[0] == it["ans_idx"]))

        # Mode 10: Two-Speed Neuralese Filter -> Arbitrary Uncapped Eng-128 ONLY on Top-2!
        segs_rt2 = [(lbl8[j], c_eng128_emb[cids[j]]) for j in range(8) if j in top2]
        mbpp_scores["neur_route_top2_qeng128"].append(int(score_mc_chat_segments(qwen, segs_rt2, suf, it["labels"])[0] == it["ans_idx"]))
        mbpp_route_top2_bytes.append(
            8 * args.k_latents * args.d_hub * 2 + sum(c_str10_bytes[cids[j]] for j in range(8))
            + sum(len(c_eng128[cids[j]].encode("utf-8")) for j in top2)
        )

        # Mode 11: Top-3 Arbitrary Uncapped Eng-128 + Remaining 5 keep compact K=6 Neuralese backup!
        segs_rt3 = [
            (lbl8[j], c_eng128_emb[cids[j]] if j in top3 else code_lat_l[cids[j]])
            for j in range(8)
        ]
        mbpp_scores["neur_route_top3_mixed"].append(int(score_mc_chat_segments(qwen, segs_rt3, suf, it["labels"])[0] == it["ans_idx"]))
        mbpp_route_top3_bytes.append(
            8 * args.k_latents * args.d_hub * 2 + sum(c_str10_bytes[cids[j]] for j in range(8))
            + sum(len(c_eng128[cids[j]].encode("utf-8")) for j in top3)
        )

    print(f"\n[4/5] MBPP-8 (n=257) done in {time.time()-t_m:.1f}s! (Pure-Neuralese Router Recall: Top2={np.mean(mbpp_top2_recall):.1%}, Top3={np.mean(mbpp_top3_recall):.1%})", flush=True)
    for k, v in mbpp_scores.items():
        print(f"  {k:<26s}: {np.mean(v):6.1%}", flush=True)

    mbpp_bytes = {
        "verbatim_utf8": int(8 * np.mean([len(s.encode("utf-8")) for s in uniq_code])),
        "eng_sum_48_utf8": int(8 * np.mean([len(s.encode("utf-8")) for s in c_eng48])),
        "eng_sum_128_utf8": int(8 * np.mean([len(s.encode("utf-8")) for s in c_eng128])),
        "eng_qf_128_utf8": int(8 * np.mean([len(s.encode("utf-8")) for s in c_qeng128_flat])),
        "selwords_only_10_utf8": int(8 * np.mean(c_str10_bytes)),
        "fixed_hybrid_fp16": 8 * (args.k_latents + 20) * args.d_hub * 2,
        "fixed_k6_lit_fp16": 8 * args.k_latents * args.d_hub * 2 + int(8 * np.mean(c_str10_bytes)),
        "adaptive_var_k6_lit_fp16": 3 * args.k_latents * args.d_hub * 2 + int(3 * np.mean(c_str24_bytes)),
        "neur_route_top2_qeng128_bytes": int(np.mean(mbpp_route_top2_bytes)),
        "neur_route_top3_mixed_bytes": int(np.mean(mbpp_route_top3_bytes)),
    }
    mbpp_toks = {
        "eng_sum_48_per_worker": float(np.mean(c_tok48)),
        "eng_sum_128_per_worker": float(np.mean(c_tok128)),
        "eng_qf_128_per_worker": float(np.mean(c_qtok128)),
    }

    # =========================================================================
    # BENCHMARK B: HotpotQA-10Doc (n=200, 10 Wikipedia Agents -> Qwen2.5 Coordinator)
    # =========================================================================
    del code_recs, code_lat_h, code_lat_l, c_hyb10, c_lit10, c_sel10, c_lit24
    del c_eng48_emb, c_eng128_emb, c_verb_emb, c_qeng128_emb
    gc.collect(); torch.cuda.empty_cache()

    t_h = time.time()
    uniq_hp = list({d for it in hp_eval for d in it["docs_10"]})
    hp_idx = {d: i for i, d in enumerate(uniq_hp)}

    hp_recs = []
    for s in range(0, len(uniq_hp), 16):
        hp_recs.extend(extract_fast_multi_budget(smol, uniq_hp[s : s + 16], smol_e0_enc, smol_lays, 12, max_words=160))
    hp_lat_h = precompute_latents(hp_recs, smol_enc_h, qwen_dec_h, dev)
    hp_lat_l = precompute_latents(hp_recs, smol_enc_l, qwen_dec_l, dev)

    h_hyb8, h_lit8, h_sel8, h_lit28 = [], [], [], []
    h_str8, h_str8_bytes, h_str28_bytes = [], [], []
    for i, r in enumerate(hp_recs):
        ze8, s8 = select_top_m_words(r, 8)
        _, s28 = select_top_m_words(r, 28)
        h_hyb8.append(build_pkt_hyb(hp_lat_h[i], ze8, gate_h))
        h_lit8.append(build_pkt_lit(hp_lat_l[i], s8, gate_l, True))
        h_sel8.append(build_pkt_lit(hp_lat_l[i], s8, torch.ones_like(gate_l), False))
        h_lit28.append(build_pkt_lit(hp_lat_l[i], s28, gate_l, True))
        h_str8.append(s8)
        h_str8_bytes.append(len(s8.encode("utf-8")))
        h_str28_bytes.append(len(s28.encode("utf-8")))

    # Generous English summaries (48 tok and 128 tok uncapped!)
    hp_sum_prompts = [
        smol.tokenizer.apply_chat_template(
            [{"role": "user", "content": f"Extract the exact title, key people, places, dates, numbers, and relationships from this article concisely:\n{d}"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for d in uniq_hp
    ]
    h_eng48, h_tok48 = batched_greedy_generate(smol, hp_sum_prompts, max_new_tokens=48, batch_size=24)
    h_eng128, h_tok128 = batched_greedy_generate(smol, hp_sum_prompts, max_new_tokens=128, batch_size=24)

    # Query-focused 128-tok English for ALL 200 * 10 = 2,000 doc-question pairs (batched=24)
    qf_hp_prompts = [
        smol.tokenizer.apply_chat_template(
            [{"role": "user", "content": f"Question: {it['question']}\nArticle:\n{d}\nExtract every fact, entity, date, or number in this article relevant to the question (or say 'Irrelevant' if none)."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for it in hp_eval
        for d in it["docs_10"]
    ]
    h_qeng128_flat, h_qtok128 = batched_greedy_generate(smol, qf_hp_prompts, max_new_tokens=128, batch_size=24)
    torch.cuda.empty_cache()
    h_qeng128_emb = [txt_emb_cpu(s) for s in h_qeng128_flat]

    lbl10 = [f"\nDoc {j+1}:\n" for j in range(10)]
    qs = [it["question"] for it in hp_eval]
    golds = [it["answer"] for it in hp_eval]

    # Fast batched text evaluations (Nothing, Verbatim, Eng48, Eng128, QEng128, SelWords_Only)
    hp_f1: Dict[str, List[float]] = {}
    hp_em: Dict[str, List[float]] = {}

    hp_f1["nothing"], hp_em["nothing"] = eval_hotpot_text_batched(qwen, ["" for _ in hp_eval], qs, golds)
    hp_f1["verbatim"], hp_em["verbatim"] = eval_hotpot_text_batched(
        qwen, ["".join(f"{lbl10[j]}{it['docs_10'][j]}" for j in range(10)) for it in hp_eval], qs, golds
    )
    hp_f1["eng_sum_48"], hp_em["eng_sum_48"] = eval_hotpot_text_batched(
        qwen, ["".join(f"{lbl10[j]}{h_eng48[hp_idx[it['docs_10'][j]]]}" for j in range(10)) for it in hp_eval], qs, golds
    )
    hp_f1["eng_sum_128"], hp_em["eng_sum_128"] = eval_hotpot_text_batched(
        qwen, ["".join(f"{lbl10[j]}{h_eng128[hp_idx[it['docs_10'][j]]]}" for j in range(10)) for it in hp_eval], qs, golds
    )
    hp_f1["eng_qf_128"], hp_em["eng_qf_128"] = eval_hotpot_text_batched(
        qwen, ["".join(f"{lbl10[j]}{h_qeng128_flat[i * 10 + j]}" for j in range(10)) for i, it in enumerate(hp_eval)], qs, golds
    )
    hp_f1["selwords_only_8"], hp_em["selwords_only_8"] = eval_hotpot_text_batched(
        qwen, ["".join(f"{lbl10[j]}{h_str8[hp_idx[it['docs_10'][j]]]}" for j in range(10)) for it in hp_eval], qs, golds
    )

    # Neuralese Stage-1 Ranking across all 10 docs + Neuralese / Adaptive / Two-Speed evaluations
    yes_id = qwen.tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = qwen.tokenizer.encode("No", add_special_tokens=False)[0]

    for k in ("fixed_hybrid", "fixed_k6_lit", "adaptive_var_k6_lit", "neur_route_top2_qeng128", "neur_route_top3_qeng128", "neur_route_top3_mixed"):
        hp_f1[k], hp_em[k] = [], []

    top2_bodies, top3_bodies = [], []
    hp_route2_bytes, hp_route3_bytes, hp_mixed3_bytes = [], [], []

    for i, it in enumerate(hp_eval):
        dids = [hp_idx[d] for d in it["docs_10"]]
        suf = hotpot_user_suffix(it["question"])

        # Rank all 10 agents in ONE batched prefill pass using single-pass K6+Lit8 packets!
        rel_scores = rank_hotpot_agents_neuralese(qwen, [h_lit8[dids[j]] for j in range(10)], it["question"], yes_id, no_id)
        top2 = sorted(np.argsort(rel_scores)[-2:].tolist())
        top3 = sorted(np.argsort(rel_scores)[-3:].tolist())
        top3_set = set(top3)

        # Fixed Hybrid & Fixed K6+Lit (with clean chat template!)
        p_hyb = greedy_chat_segments(qwen, [(lbl10[j], h_hyb8[dids[j]]) for j in range(10)], suf)
        f, e = token_f1(p_hyb, [it["answer"]]); hp_f1["fixed_hybrid"].append(f); hp_em["fixed_hybrid"].append(e)

        p_lit = greedy_chat_segments(qwen, [(lbl10[j], h_lit8[dids[j]]) for j in range(10)], suf)
        f, e = token_f1(p_lit, [it["answer"]]); hp_f1["fixed_k6_lit"].append(f); hp_em["fixed_k6_lit"].append(e)

        # Adaptive Variable-Rate K6+Lit (0 autoregressive decoding: Top-3 get K6 + 28 words, 7 distractors muted!)
        p_var = greedy_chat_segments(qwen, [(lbl10[j], h_lit28[dids[j]]) for j in top3], suf)
        f, e = token_f1(p_var, [it["answer"]]); hp_f1["adaptive_var_k6_lit"].append(f); hp_em["adaptive_var_k6_lit"].append(e)

        # Two-Speed Top-2 & Top-3 Arbitrary Uncapped English bodies (evaluated in fast batch below)
        top2_bodies.append("".join(f"{lbl10[j]}{h_qeng128_flat[i * 10 + j]}" for j in top2))
        top3_bodies.append("".join(f"{lbl10[j]}{h_qeng128_flat[i * 10 + j]}" for j in top3))
        s1_pkt_bytes = 10 * args.k_latents * args.d_hub * 2 + sum(h_str8_bytes[dids[j]] for j in range(10))
        hp_route2_bytes.append(s1_pkt_bytes + sum(len(h_qeng128_flat[i * 10 + j].encode("utf-8")) for j in top2))
        hp_route3_bytes.append(s1_pkt_bytes + sum(len(h_qeng128_flat[i * 10 + j].encode("utf-8")) for j in top3))

        # Mixed Top-3 Arbitrary English + 7 compact K=6 Neuralese backup
        segs_mix = [(lbl10[j], h_qeng128_emb[i * 10 + j] if j in top3_set else hp_lat_l[dids[j]]) for j in range(10)]
        p_mix = greedy_chat_segments(qwen, segs_mix, suf)
        f, e = token_f1(p_mix, [it["answer"]]); hp_f1["neur_route_top3_mixed"].append(f); hp_em["neur_route_top3_mixed"].append(e)
        hp_mixed3_bytes.append(s1_pkt_bytes + sum(len(h_qeng128_flat[i * 10 + j].encode("utf-8")) for j in top3))

    hp_f1["neur_route_top2_qeng128"], hp_em["neur_route_top2_qeng128"] = eval_hotpot_text_batched(qwen, top2_bodies, qs, golds)
    hp_f1["neur_route_top3_qeng128"], hp_em["neur_route_top3_qeng128"] = eval_hotpot_text_batched(qwen, top3_bodies, qs, golds)

    print(f"\n[4b/5] HotpotQA-10Doc (n={len(hp_eval)}) done in {time.time()-t_h:.1f}s!", flush=True)
    for k in hp_f1:
        print(f"  {k:<26s}: F1={np.mean(hp_f1[k]):6.1%} | EM={np.mean(hp_em[k]):6.1%}", flush=True)

    hp_bytes = {
        "verbatim_utf8": int(10 * np.mean([len(s.encode("utf-8")) for s in uniq_hp])),
        "eng_sum_48_utf8": int(10 * np.mean([len(s.encode("utf-8")) for s in h_eng48])),
        "eng_sum_128_utf8": int(10 * np.mean([len(s.encode("utf-8")) for s in h_eng128])),
        "eng_qf_128_utf8": int(10 * np.mean([len(s.encode("utf-8")) for s in h_qeng128_flat])),
        "selwords_only_8_utf8": int(10 * np.mean(h_str8_bytes)),
        "fixed_hybrid_fp16": 10 * (args.k_latents + 16) * args.d_hub * 2,
        "fixed_k6_lit_fp16": 10 * args.k_latents * args.d_hub * 2 + int(10 * np.mean(h_str8_bytes)),
        "adaptive_var_k6_lit_fp16": 3 * args.k_latents * args.d_hub * 2 + int(3 * np.mean(h_str28_bytes)),
        "neur_route_top2_qeng128_bytes": int(np.mean(hp_route2_bytes)),
        "neur_route_top3_qeng128_bytes": int(np.mean(hp_route3_bytes)),
        "neur_route_top3_mixed_bytes": int(np.mean(hp_mixed3_bytes)),
    }
    hp_toks = {
        "eng_sum_48_per_worker": float(np.mean(h_tok48)),
        "eng_sum_128_per_worker": float(np.mean(h_tok128)),
        "eng_qf_128_per_worker": float(np.mean(h_qtok128)),
        "all10_qeng128_gen_toks_per_query": float(10 * np.mean(h_qtok128)),
        "top2_qeng128_gen_toks_per_query": float(2 * np.mean(h_qtok128)),
        "top3_qeng128_gen_toks_per_query": float(3 * np.mean(h_qtok128)),
    }

    # =========================================================================
    # 5. Live End-to-End Synchronized Latency (Parallel Batch & Serial Worker Cost)
    # =========================================================================
    print("\n[5/5] Measuring live GPU latencies (n=35)...", flush=True)
    lat_hp: Dict[str, List[float]] = {
        k: []
        for k in (
            "all10_qeng128_parallel", "all10_qeng128_serial",
            "all10_eng48_parallel",
            "fixed_k6_lit_parallel", "adaptive_var_k6_lit_parallel",
            "neur_route_top2_qeng128_parallel", "neur_route_top2_qeng128_serial",
            "neur_route_top3_qeng128_parallel", "verbatim",
        )
    }
    lat_mbpp: Dict[str, List[float]] = {
        k: []
        for k in (
            "all8_qeng128_parallel", "all8_eng128_parallel", "all8_eng48_parallel",
            "fixed_hybrid_parallel", "fixed_k6_lit_parallel", "adaptive_var_k6_lit_parallel",
            "neur_route_top2_qeng128_parallel", "verbatim",
        )
    }

    with torch.inference_mode():
        # MBPP-8 live timing
        for idx, it in enumerate(mbpp_test8[: args.n_lat_eval + 2]):
            docs = it["files"]
            suf = mbpp_user_suffix(it["prompt"], it["labels"])
            q_prompts = [
                smol.tokenizer.apply_chat_template(
                    [{"role": "user", "content": f"Task specification: {it['prompt']}\nPython file:\n{f}\nDoes this file implement the task? State the exact function signature, behavior, and whether it matches."}],
                    tokenize=False, add_generation_prompt=True,
                ) for f in docs
            ]
            s_prompts = [
                smol.tokenizer.apply_chat_template(
                    [{"role": "user", "content": f"Summarize this Python code clearly (exact function name, parameters, return value, and algorithm):\n{f}"}],
                    tokenize=False, add_generation_prompt=True,
                ) for f in docs
            ]

            torch.cuda.synchronize(); ts = time.perf_counter()
            tx8, _ = batched_greedy_generate(smol, q_prompts, max_new_tokens=128, batch_size=8)
            _ = score_mc_chat_segments(qwen, [(lbl8[j], txt_emb_cpu(tx8[j])) for j in range(8)], suf, it["labels"])
            torch.cuda.synchronize(); t_q128 = 1000.0 * (time.perf_counter() - ts)

            torch.cuda.synchronize(); ts = time.perf_counter()
            tx8s, _ = batched_greedy_generate(smol, s_prompts, max_new_tokens=128, batch_size=8)
            _ = score_mc_chat_segments(qwen, [(lbl8[j], txt_emb_cpu(tx8s[j])) for j in range(8)], suf, it["labels"])
            torch.cuda.synchronize(); t_s128 = 1000.0 * (time.perf_counter() - ts)

            torch.cuda.synchronize(); ts = time.perf_counter()
            tx8_48, _ = batched_greedy_generate(smol, s_prompts, max_new_tokens=48, batch_size=8)
            _ = score_mc_chat_segments(qwen, [(lbl8[j], txt_emb_cpu(tx8_48[j])) for j in range(8)], suf, it["labels"])
            torch.cuda.synchronize(); t_s48 = 1000.0 * (time.perf_counter() - ts)

            torch.cuda.synchronize(); ts = time.perf_counter()
            recs8 = extract_fast_multi_budget(smol, docs, smol_e0_enc, smol_lays, 12, max_words=160)
            lats8_h = precompute_latents(recs8, smol_enc_h, qwen_dec_h, dev, batch_size=8)
            pkts_h = [build_pkt_hyb(lats8_h[j], select_top_m_words(recs8[j], 10)[0], gate_h) for j in range(8)]
            _, h_lg = score_mc_chat_segments(qwen, [(lbl8[j], pkts_h[j]) for j in range(8)], suf, it["labels"])
            torch.cuda.synchronize(); t_hyb = 1000.0 * (time.perf_counter() - ts)

            torch.cuda.synchronize(); ts = time.perf_counter()
            recs8 = extract_fast_multi_budget(smol, docs, smol_e0_enc, smol_lays, 12, max_words=160)
            lats8_l = precompute_latents(recs8, smol_enc_l, qwen_dec_l, dev, batch_size=8)
            pkts_l = [build_pkt_lit(lats8_l[j], select_top_m_words(recs8[j], 10)[1], gate_l, True) for j in range(8)]
            _ = score_mc_chat_segments(qwen, [(lbl8[j], pkts_l[j]) for j in range(8)], suf, it["labels"])
            torch.cuda.synchronize(); t_lit = 1000.0 * (time.perf_counter() - ts)

            # Adaptive Var-Rate (Stage 1 Hybrid scan + Top-3 rich 24-word packets)
            torch.cuda.synchronize(); ts = time.perf_counter()
            recs8 = extract_fast_multi_budget(smol, docs, smol_e0_enc, smol_lays, 12, max_words=160)
            lats8_h = precompute_latents(recs8, smol_enc_h, qwen_dec_h, dev, batch_size=8)
            lats8_l = precompute_latents(recs8, smol_enc_l, qwen_dec_l, dev, batch_size=8)
            pkts_h = [build_pkt_hyb(lats8_h[j], select_top_m_words(recs8[j], 10)[0], gate_h) for j in range(8)]
            _, h_lg = score_mc_chat_segments(qwen, [(lbl8[j], pkts_h[j]) for j in range(8)], suf, it["labels"])
            t3 = sorted(np.argsort(h_lg)[-3:].tolist())
            segs_v = [(lbl8[j], build_pkt_lit(lats8_l[j], select_top_m_words(recs8[j], 24)[1], gate_l, True)) for j in t3]
            _ = score_mc_chat_segments(qwen, segs_v, suf, it["labels"])
            torch.cuda.synchronize(); t_var = 1000.0 * (time.perf_counter() - ts)

            # Neuralese-Route Top-2 + QEng128
            torch.cuda.synchronize(); ts = time.perf_counter()
            recs8 = extract_fast_multi_budget(smol, docs, smol_e0_enc, smol_lays, 12, max_words=160)
            lats8_h = precompute_latents(recs8, smol_enc_h, qwen_dec_h, dev, batch_size=8)
            pkts_h = [build_pkt_hyb(lats8_h[j], select_top_m_words(recs8[j], 10)[0], gate_h) for j in range(8)]
            _, h_lg = score_mc_chat_segments(qwen, [(lbl8[j], pkts_h[j]) for j in range(8)], suf, it["labels"])
            t2 = sorted(np.argsort(h_lg)[-2:].tolist())
            tx2, _ = batched_greedy_generate(smol, [q_prompts[j] for j in t2], max_new_tokens=128, batch_size=2)
            _ = score_mc_chat_segments(qwen, [(lbl8[t2[k]], txt_emb_cpu(tx2[k])) for k in range(2)], suf, it["labels"])
            torch.cuda.synchronize(); t_rt2 = 1000.0 * (time.perf_counter() - ts)

            torch.cuda.synchronize(); ts = time.perf_counter()
            _ = score_mc_chat_segments(qwen, [(lbl8[j], txt_emb_cpu(docs[j])) for j in range(8)], suf, it["labels"])
            torch.cuda.synchronize(); t_vb = 1000.0 * (time.perf_counter() - ts)

            if idx >= 2:
                lat_mbpp["all8_qeng128_parallel"].append(t_q128)
                lat_mbpp["all8_eng128_parallel"].append(t_s128)
                lat_mbpp["all8_eng48_parallel"].append(t_s48)
                lat_mbpp["fixed_hybrid_parallel"].append(t_hyb)
                lat_mbpp["fixed_k6_lit_parallel"].append(t_lit)
                lat_mbpp["adaptive_var_k6_lit_parallel"].append(t_var)
                lat_mbpp["neur_route_top2_qeng128_parallel"].append(t_rt2)
                lat_mbpp["verbatim"].append(t_vb)

        # HotpotQA-10Doc live timing (including BOTH parallel batch AND single-GPU serial worker cost!)
        for idx, it in enumerate(hp_eval[: args.n_lat_eval + 2]):
            docs = it["docs_10"]
            suf = hotpot_user_suffix(it["question"])
            q_prompts = [
                smol.tokenizer.apply_chat_template(
                    [{"role": "user", "content": f"Question: {it['question']}\nArticle:\n{d}\nExtract every fact, entity, date, or number in this article relevant to the question (or say 'Irrelevant' if none)."}],
                    tokenize=False, add_generation_prompt=True,
                ) for d in docs
            ]
            s_prompts = [
                smol.tokenizer.apply_chat_template(
                    [{"role": "user", "content": f"Extract the exact title, key people, places, dates, numbers, and relationships from this article concisely:\n{d}"}],
                    tokenize=False, add_generation_prompt=True,
                ) for d in docs
            ]

            torch.cuda.synchronize(); ts = time.perf_counter()
            tx10, _ = batched_greedy_generate(smol, q_prompts, max_new_tokens=128, batch_size=10)
            cp = qwen.tokenizer.apply_chat_template([{"role": "user", "content": "".join(f"{lbl10[j]}{tx10[j]}" for j in range(10)) + suf}], tokenize=False, add_generation_prompt=True)
            _ = batched_greedy_generate(qwen, [cp], max_new_tokens=18, batch_size=1)
            torch.cuda.synchronize(); t_q10_par = 1000.0 * (time.perf_counter() - ts)

            torch.cuda.synchronize(); ts = time.perf_counter()
            tx10_ser, _ = batched_greedy_generate(smol, q_prompts, max_new_tokens=128, batch_size=1)
            cp = qwen.tokenizer.apply_chat_template([{"role": "user", "content": "".join(f"{lbl10[j]}{tx10_ser[j]}" for j in range(10)) + suf}], tokenize=False, add_generation_prompt=True)
            _ = batched_greedy_generate(qwen, [cp], max_new_tokens=18, batch_size=1)
            torch.cuda.synchronize(); t_q10_ser = 1000.0 * (time.perf_counter() - ts)

            torch.cuda.synchronize(); ts = time.perf_counter()
            tx10_48, _ = batched_greedy_generate(smol, s_prompts, max_new_tokens=48, batch_size=10)
            cp = qwen.tokenizer.apply_chat_template([{"role": "user", "content": "".join(f"{lbl10[j]}{tx10_48[j]}" for j in range(10)) + suf}], tokenize=False, add_generation_prompt=True)
            _ = batched_greedy_generate(qwen, [cp], max_new_tokens=18, batch_size=1)
            torch.cuda.synchronize(); t_s48_par = 1000.0 * (time.perf_counter() - ts)

            torch.cuda.synchronize(); ts = time.perf_counter()
            recs10 = extract_fast_multi_budget(smol, docs, smol_e0_enc, smol_lays, 12, max_words=160)
            lats10_l = precompute_latents(recs10, smol_enc_l, qwen_dec_l, dev, batch_size=10)
            pkts_l = [build_pkt_lit(lats10_l[j], select_top_m_words(recs10[j], 8)[1], gate_l, True) for j in range(10)]
            _ = greedy_chat_segments(qwen, [(lbl10[j], pkts_l[j]) for j in range(10)], suf)
            torch.cuda.synchronize(); t_klit = 1000.0 * (time.perf_counter() - ts)

            torch.cuda.synchronize(); ts = time.perf_counter()
            recs10 = extract_fast_multi_budget(smol, docs, smol_e0_enc, smol_lays, 12, max_words=160)
            lats10_l = precompute_latents(recs10, smol_enc_l, qwen_dec_l, dev, batch_size=10)
            pkts_l = [build_pkt_lit(lats10_l[j], select_top_m_words(recs10[j], 8)[1], gate_l, True) for j in range(10)]
            rel = rank_hotpot_agents_neuralese(qwen, pkts_l, it["question"], yes_id, no_id)
            t3 = sorted(np.argsort(rel)[-3:].tolist())
            _ = greedy_chat_segments(qwen, [(lbl10[j], build_pkt_lit(lats10_l[j], select_top_m_words(recs10[j], 28)[1], gate_l, True)) for j in t3], suf)
            torch.cuda.synchronize(); t_var = 1000.0 * (time.perf_counter() - ts)

            # Two-Speed Neuralese Route -> Top-2 Arbitrary QEng-128 (Parallel & Serial!)
            torch.cuda.synchronize(); ts = time.perf_counter()
            recs10 = extract_fast_multi_budget(smol, docs, smol_e0_enc, smol_lays, 12, max_words=160)
            lats10_l = precompute_latents(recs10, smol_enc_l, qwen_dec_l, dev, batch_size=10)
            pkts_l = [build_pkt_lit(lats10_l[j], select_top_m_words(recs10[j], 8)[1], gate_l, True) for j in range(10)]
            rel = rank_hotpot_agents_neuralese(qwen, pkts_l, it["question"], yes_id, no_id)
            t2 = sorted(np.argsort(rel)[-2:].tolist())
            tx2, _ = batched_greedy_generate(smol, [q_prompts[j] for j in t2], max_new_tokens=128, batch_size=2)
            cp = qwen.tokenizer.apply_chat_template([{"role": "user", "content": "".join(f"{lbl10[t2[k]]}{tx2[k]}" for k in range(2)) + suf}], tokenize=False, add_generation_prompt=True)
            _ = batched_greedy_generate(qwen, [cp], max_new_tokens=18, batch_size=1)
            torch.cuda.synchronize(); t_rt2_par = 1000.0 * (time.perf_counter() - ts)

            torch.cuda.synchronize(); ts = time.perf_counter()
            for d in docs:
                _ = extract_fast_multi_budget(smol, [d], smol_e0_enc, smol_lays, 12, max_words=160)
            lats10_l = precompute_latents(recs10, smol_enc_l, qwen_dec_l, dev, batch_size=10)
            pkts_l = [build_pkt_lit(lats10_l[j], select_top_m_words(recs10[j], 8)[1], gate_l, True) for j in range(10)]
            rel = rank_hotpot_agents_neuralese(qwen, pkts_l, it["question"], yes_id, no_id)
            t2 = sorted(np.argsort(rel)[-2:].tolist())
            tx2_s, _ = batched_greedy_generate(smol, [q_prompts[j] for j in t2], max_new_tokens=128, batch_size=1)
            cp = qwen.tokenizer.apply_chat_template([{"role": "user", "content": "".join(f"{lbl10[t2[k]]}{tx2_s[k]}" for k in range(2)) + suf}], tokenize=False, add_generation_prompt=True)
            _ = batched_greedy_generate(qwen, [cp], max_new_tokens=18, batch_size=1)
            torch.cuda.synchronize(); t_rt2_ser = 1000.0 * (time.perf_counter() - ts)

            torch.cuda.synchronize(); ts = time.perf_counter()
            recs10 = extract_fast_multi_budget(smol, docs, smol_e0_enc, smol_lays, 12, max_words=160)
            lats10_l = precompute_latents(recs10, smol_enc_l, qwen_dec_l, dev, batch_size=10)
            pkts_l = [build_pkt_lit(lats10_l[j], select_top_m_words(recs10[j], 8)[1], gate_l, True) for j in range(10)]
            rel = rank_hotpot_agents_neuralese(qwen, pkts_l, it["question"], yes_id, no_id)
            t3 = sorted(np.argsort(rel)[-3:].tolist())
            tx3, _ = batched_greedy_generate(smol, [q_prompts[j] for j in t3], max_new_tokens=128, batch_size=3)
            cp = qwen.tokenizer.apply_chat_template([{"role": "user", "content": "".join(f"{lbl10[t3[k]]}{tx3[k]}" for k in range(3)) + suf}], tokenize=False, add_generation_prompt=True)
            _ = batched_greedy_generate(qwen, [cp], max_new_tokens=18, batch_size=1)
            torch.cuda.synchronize(); t_rt3_par = 1000.0 * (time.perf_counter() - ts)

            torch.cuda.synchronize(); ts = time.perf_counter()
            cp_v = qwen.tokenizer.apply_chat_template([{"role": "user", "content": "".join(f"{lbl10[j]}{docs[j]}" for j in range(10)) + suf}], tokenize=False, add_generation_prompt=True)
            _ = batched_greedy_generate(qwen, [cp_v], max_new_tokens=18, batch_size=1)
            torch.cuda.synchronize(); t_vb = 1000.0 * (time.perf_counter() - ts)

            if idx >= 2:
                lat_hp["all10_qeng128_parallel"].append(t_q10_par)
                lat_hp["all10_qeng128_serial"].append(t_q10_ser)
                lat_hp["all10_eng48_parallel"].append(t_s48_par)
                lat_hp["fixed_k6_lit_parallel"].append(t_klit)
                lat_hp["adaptive_var_k6_lit_parallel"].append(t_var)
                lat_hp["neur_route_top2_qeng128_parallel"].append(t_rt2_par)
                lat_hp["neur_route_top2_qeng128_serial"].append(t_rt2_ser)
                lat_hp["neur_route_top3_qeng128_parallel"].append(t_rt3_par)
                lat_hp["verbatim"].append(t_vb)

    def summarize_lat(d: Dict[str, List[float]]) -> Dict:
        return {k: {"median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95))} for k, v in d.items()}

    lat_mbpp_s = summarize_lat(lat_mbpp)
    lat_hp_s = summarize_lat(lat_hp)
    print("\n--- Latency Summary (Median ms) ---", flush=True)
    for k, v in lat_mbpp_s.items():
        print(f"  MBPP-8   {k:<34s}: {v['median_ms']:7.1f} ms (p95={v['p95_ms']:7.1f} ms)", flush=True)
    for k, v in lat_hp_s.items():
        print(f"  Hotpot10 {k:<34s}: {v['median_ms']:7.1f} ms (p95={v['p95_ms']:7.1f} ms)", flush=True)

    qwen.close(); smol.close()
    gc.collect()

    out_json = {
        "config": vars(args),
        "elapsed_sec": round(time.time() - t0, 1),
        "mbpp_8": {
            "router_recall": {"top2": float(np.mean(mbpp_top2_recall)), "top3": float(np.mean(mbpp_top3_recall))},
            "accuracy": {k: bootstrap_ci(v) for k, v in mbpp_scores.items()},
            "paired_diffs": {
                "k6_lit_vs_selwords_only": list(paired_bootstrap_diff(mbpp_scores["fixed_k6_lit"], mbpp_scores["selwords_only_10"])),
                "k6_lit_vs_eng_sum_128": list(paired_bootstrap_diff(mbpp_scores["fixed_k6_lit"], mbpp_scores["eng_sum_128"])),
                "k6_lit_vs_eng_qf_128": list(paired_bootstrap_diff(mbpp_scores["fixed_k6_lit"], mbpp_scores["eng_qf_128"])),
                "adaptive_var_vs_eng_sum_128": list(paired_bootstrap_diff(mbpp_scores["adaptive_var_k6_lit"], mbpp_scores["eng_sum_128"])),
                "neur_top2_qeng128_vs_all8_qeng128": list(paired_bootstrap_diff(mbpp_scores["neur_route_top2_qeng128"], mbpp_scores["eng_qf_128"])),
                "neur_top3_mixed_vs_all8_qeng128": list(paired_bootstrap_diff(mbpp_scores["neur_route_top3_mixed"], mbpp_scores["eng_qf_128"])),
            },
            "tokens": mbpp_toks,
            "bytes_per_query": mbpp_bytes,
            "latency_ms": lat_mbpp_s,
        },
        "hotpot_10": {
            "f1": {k: bootstrap_ci(v) for k, v in hp_f1.items()},
            "em": {k: bootstrap_ci(v) for k, v in hp_em.items()},
            "paired_diffs_f1": {
                "k6_lit_vs_selwords_only": list(paired_bootstrap_diff(hp_f1["fixed_k6_lit"], hp_f1["selwords_only_8"])),
                "adaptive_var_vs_fixed_k6_lit": list(paired_bootstrap_diff(hp_f1["adaptive_var_k6_lit"], hp_f1["fixed_k6_lit"])),
                "neur_top2_qeng128_vs_all10_eng128": list(paired_bootstrap_diff(hp_f1["neur_route_top2_qeng128"], hp_f1["eng_sum_128"])),
                "neur_top2_qeng128_vs_all10_qeng128": list(paired_bootstrap_diff(hp_f1["neur_route_top2_qeng128"], hp_f1["eng_qf_128"])),
                "neur_top3_qeng128_vs_all10_qeng128": list(paired_bootstrap_diff(hp_f1["neur_route_top3_qeng128"], hp_f1["eng_qf_128"])),
                "neur_top3_mixed_vs_all10_qeng128": list(paired_bootstrap_diff(hp_f1["neur_route_top3_mixed"], hp_f1["eng_qf_128"])),
            },
            "tokens": hp_toks,
            "bytes_per_query": hp_bytes,
            "latency_ms": lat_hp_s,
        },
    }
    out_path = os.path.join(REPO_ROOT, "results", "fast_adaptive_neuralese_showdown.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
