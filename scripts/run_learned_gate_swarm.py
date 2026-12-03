"""End-to-End Differentiable Token/Latent Gate (TokenGateNet) via Soft Attention Masking.

Replaces the hand-crafted `top-M` surprisal heuristic with a learned ~1.2M-param `TokenGateNet`
over the frozen worker's internal activations `[h_mid, h_last]` (same single forward pass as
the Perceiver `HubEncoder`).

Key mechanism (100% differentiable, zero REINFORCE variance, both LLMs 100% frozen):
  - For each word j in a worker's document, `TokenGateNet` outputs keep probability `p_j in (0, 1)`.
  - During training, we pass the document's `K=6` Neuralese latents + all candidate words into
    frozen `Qwen2.5-1.5B`, adding `log(p_j + eps)` to the 4D causal attention mask on every key
    column belonging to word j (`p_j -> 1` => 0 bias / fully visible; `p_j -> 0` => -11.5 bias /
    masked out of softmax attention, matching hard token omission at inference).
  - Exact task gradients `dL_task / dp_j` flow directly through frozen Qwen2.5 attention into
    `TokenGateNet`, jointly with a smooth budget regularizer `lambda * (mean(p) - target_keep)^2`
    and binary sharpness regularizer `beta * mean(p * (1 - p))`.
  - Trained strictly on disjoint splits (`MBPP train+val` + `HotpotQA train`), evaluated on
    `MBPP-8` (n=257) and `HotpotQA-10Doc` (n=200) against the old surprisal heuristic.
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
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_adaptive_showdown import (
    build_chat_segments_emb,
    greedy_chat_segments,
    hotpot_user_suffix,
    mbpp_user_suffix,
    precompute_latents,
    rank_hotpot_agents_neuralese,
    score_mc_chat_segments,
    split_chat_wrapper,
)
from scripts.run_mbpp_hotpot_swarm import prepare_hotpot_splits, prepare_mbpp_splits
from src.eval_utils import bootstrap_ci, paired_bootstrap_diff, token_f1
from src.hub import HubDecoder, HubEncoder
from src.models import LLMWrapper

UNIT_PATTERN = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


class TokenGateNet(nn.Module):
    """Lightweight learned rate-distortion gate over frozen worker activations [h_mid, h_last]."""

    def __init__(self, d_src: int, hidden: int = 256, init_bias: float = -1.2):
        super().__init__()
        self.ln_mid = nn.LayerNorm(d_src)
        self.ln_last = nn.LayerNorm(d_src)
        self.fc1 = nn.Linear(2 * d_src, hidden)
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.ln_h = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, 1)
        nn.init.constant_(self.fc2.bias, init_bias)

    def forward(self, w_mid: torch.Tensor, w_last: torch.Tensor) -> torch.Tensor:
        if w_mid.shape[0] == 0:
            return torch.zeros((0,), dtype=torch.float32, device=w_mid.device)
        x = torch.cat([self.ln_mid(w_mid.float()), self.ln_last(w_last.float())], dim=-1)
        h = F.gelu(self.fc1(x))
        h = h + F.gelu(self.conv(h.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1))
        return self.fc2(self.ln_h(h)).squeeze(-1)


@torch.inference_mode()
def extract_worker_word_features(
    sender: LLMWrapper,
    texts: List[str],
    lat_mid_layer: int,
    max_words: int = 160,
    batch_size: int = 24,
) -> List[Dict]:
    """Single-pass worker extraction returning [h_mid, h_last] per doc AND per word + baseline surprisal."""
    results: List[Dict] = []
    prefix = "Context: "
    base = len(prefix)

    orig_side = sender.tokenizer.padding_side
    if sender.tokenizer.pad_token_id is None:
        sender.tokenizer.pad_token_id = sender.tokenizer.eos_token_id

    for s in range(0, len(texts), batch_size):
        sub = texts[s : s + batch_size]
        full_texts, per_spans, per_strs = [], [], []
        for txt in sub:
            matches = list(UNIT_PATTERN.finditer(txt))
            if len(matches) > max_words:
                txt_cut = txt[: matches[max_words - 1].end()]
                matches = matches[:max_words]
            else:
                txt_cut = txt
            full_texts.append(prefix + txt_cut)
            per_spans.append([(base + m.start(), base + m.end()) for m in matches])
            per_strs.append([m.group(0) for m in matches])

        sender.tokenizer.padding_side = "right"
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

        for i in range(len(sub)):
            seq_len = int(attn_mask[i].sum().item())
            offs = offsets_np[i, :seq_len]
            valid_tis = [ti for ti in range(seq_len) if offs[ti, 1] > offs[ti, 0]]
            v_starts = [int(offs[ti, 0]) for ti in valid_tis]
            v_ends = [int(offs[ti, 1]) for ti in valid_tis]

            logits_i = out.logits[i, : max(seq_len - 1, 1), :].float()
            log_probs = F.log_softmax(logits_i, dim=-1)
            tok_surp = -log_probs.gather(1, input_ids[i, 1:seq_len].unsqueeze(1)).squeeze(1).cpu().numpy()

            w_first_toks, w_last_toks, w_surps, w_strs = [], [], [], []
            for (ws, we), wstr in zip(per_spans[i], per_strs[i]):
                idx0 = bisect.bisect_right(v_ends, ws)
                toks = []
                for k in range(idx0, len(valid_tis)):
                    if v_starts[k] >= we:
                        break
                    toks.append(valid_tis[k])
                if toks:
                    w_first_toks.append(toks[0])
                    w_last_toks.append(toks[-1])
                    w_surps.append(sum(float(tok_surp[t - 1]) for t in toks if 0 < t < seq_len))
                    w_strs.append(wstr)

            h_mid_seq = out.hidden_states[lat_mid_layer][i, :seq_len, :]
            h_last_seq = out.hidden_states[-1][i, :seq_len, :]
            if w_first_toks:
                w_mid = h_mid_seq[w_first_toks, :].to(torch.bfloat16).cpu()
                w_last = h_last_seq[w_last_toks, :].to(torch.bfloat16).cpu()
                w_surp = np.array(w_surps, dtype=np.float32)
            else:
                w_mid = torch.zeros((0, sender.hidden_size), dtype=torch.bfloat16)
                w_last = torch.zeros((0, sender.hidden_size), dtype=torch.bfloat16)
                w_surp = np.zeros((0,), dtype=np.float32)

            results.append({
                "w_mid": w_mid,
                "w_last": w_last,
                "w_surp": w_surp,
                "w_strs": w_strs,
                "h_mid": h_mid_seq.to(torch.bfloat16).cpu(),
                "h_last": h_last_seq.to(torch.bfloat16).cpu(),
            })
    return results


def precompute_qwen_word_tokens(recv: LLMWrapper, recs: List[Dict]) -> None:
    """Attach per-word Qwen2.5 subword token IDs to each rec for differentiable attention gating."""
    for rec in recs:
        rec["q_word_toks"] = [recv.tokenizer.encode(" " + w, add_special_tokens=False) for w in rec["w_strs"]]


def text_to_emb(recv: LLMWrapper, text: str, gate_scale: torch.Tensor | None = None) -> torch.Tensor:
    if not text:
        return torch.zeros((0, recv.hidden_size), dtype=recv.dtype, device=recv.device)
    ids = recv.tokenizer.encode(" " + text, add_special_tokens=False)
    if not ids:
        return torch.zeros((0, recv.hidden_size), dtype=recv.dtype, device=recv.device)
    emb = recv.model.get_input_embeddings()(torch.tensor(ids, dtype=torch.long, device=recv.device)).float()
    if gate_scale is not None:
        emb = emb * gate_scale
    return emb.to(recv.dtype)


def select_surprisal_words(rec: Dict, m_words: int) -> str:
    n_w = len(rec["w_strs"])
    if n_w == 0 or m_words <= 0:
        return ""
    if n_w > m_words:
        keep = np.sort(np.argsort(rec["w_surp"])[-m_words:])
    else:
        keep = np.arange(n_w)
    return " ".join(rec["w_strs"][int(k)] for k in keep)


def build_diff_gated_prompt(
    recv: LLMWrapper,
    recs: List[Dict],
    lats: List[torch.Tensor],
    probs_per_doc: List[torch.Tensor],
    labels: List[str],
    user_suffix: str,
    gate_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build (prompt_emb [T, D], key_bias [T]) where key_bias[t] = log(p_j) for gated word tokens, 0 elsewhere."""
    embed = recv.model.get_input_embeddings()
    dev, dt = recv.device, recv.dtype
    pre_ids, post_ids = split_chat_wrapper(recv, user_suffix)

    emb_parts: List[torch.Tensor] = []
    bias_parts: List[torch.Tensor] = []

    def add_fixed_ids(tok_ids: List[int]):
        if not tok_ids:
            return
        with torch.no_grad():
            e = embed(torch.tensor(tok_ids, dtype=torch.long, device=dev)).to(dt)
        emb_parts.append(e)
        bias_parts.append(torch.zeros((len(tok_ids),), dtype=torch.float32, device=dev))

    add_fixed_ids(pre_ids)
    for d_i, (rec, lat, probs) in enumerate(zip(recs, lats, probs_per_doc)):
        add_fixed_ids(recv.tokenizer.encode(labels[d_i], add_special_tokens=False))
        # K=6 Neuralese latents (always visible -> bias 0)
        emb_parts.append(lat.to(dtype=dt, device=dev))
        bias_parts.append(torch.zeros((lat.shape[0],), dtype=torch.float32, device=dev))

        # Gated words: each word's subwords inherit log(p_j) key bias
        all_w_ids: List[int] = []
        w_tok_biases: List[torch.Tensor] = []
        log_p = torch.log(probs.clamp(1e-5, 1.0))
        for w_j, qtoks in enumerate(rec["q_word_toks"]):
            if not qtoks:
                continue
            all_w_ids.extend(qtoks)
            w_tok_biases.append(log_p[w_j].expand(len(qtoks)))
        if all_w_ids:
            with torch.no_grad():
                we = (embed(torch.tensor(all_w_ids, dtype=torch.long, device=dev)).float() * gate_scale).to(dt)
            emb_parts.append(we)
            bias_parts.append(torch.cat(w_tok_biases, dim=0))

    add_fixed_ids(post_ids)
    return torch.cat(emb_parts, dim=0), torch.cat(bias_parts, dim=0)


def make_4d_attn_mask(key_bias: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Create (1, 1, T, T) causal + differentiable key_bias mask (diagonal stays 0 so self-attention never NaNs)."""
    T = key_bias.shape[0]
    dev = key_bias.device
    causal = torch.triu(torch.full((T, T), -1e4, dtype=torch.float32, device=dev), diagonal=1)
    # Apply key_bias to strictly past keys (j < i) so token i can always attend to itself
    strict_lower = torch.tril(torch.ones((T, T), dtype=torch.float32, device=dev), diagonal=-1)
    mask = causal + strict_lower * key_bias.unsqueeze(0)
    return mask.unsqueeze(0).unsqueeze(0).to(dtype)


def train_token_gate_diff_attn(
    gate: TokenGateNet,
    recv: LLMWrapper,
    gate_scale: torch.Tensor,
    mbpp_train_rows: List[Tuple[str, str]],
    mbpp_train_recs: List[Dict],
    mbpp_train_lats: List[torch.Tensor],
    hp_train_items: List[Dict],
    hp_train_doc_to_idx: Dict[str, int],
    hp_train_recs: List[Dict],
    hp_train_lats: List[torch.Tensor],
    steps: int = 600,
    target_keep: float = 0.16,
    lambda_budget: float = 10.0,
    beta_sharp: float = 0.08,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict:
    """Train TokenGateNet end-to-end via exact differentiable 4D attention masking through frozen Qwen2.5."""
    dev, dt = recv.device, recv.dtype
    for p in recv.model.parameters():
        p.requires_grad_(False)
    recv.model.eval()

    gate.to(dev).train()
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    rng = random.Random(seed)
    t0 = time.time()

    mbpp_labels = ["A", "B", "C", "D"]
    mbpp_choice_ids = torch.tensor(
        [recv.tokenizer.encode(c, add_special_tokens=False)[0] for c in mbpp_labels],
        dtype=torch.long,
        device=dev,
    )
    embed = recv.model.get_input_embeddings()

    hist_mbpp_ce, hist_hp_nll, hist_keep_mbpp, hist_keep_hp = [], [], [], []

    for step in range(1, steps + 1):
        is_mbpp = (step % 2 == 1)

        if is_mbpp:
            gold_i = rng.randrange(len(mbpp_train_rows))
            prompt, _ = mbpp_train_rows[gold_i]
            pool = [j for j in range(len(mbpp_train_rows)) if j != gold_i]
            chosen = [gold_i] + rng.sample(pool, 3)
            order = [0, 1, 2, 3]
            rng.shuffle(order)
            doc_idxs = [chosen[o] for o in order]
            ans_idx = order.index(0)
            recs = [mbpp_train_recs[idx] for idx in doc_idxs]
            lats = [mbpp_train_lats[idx] for idx in doc_idxs]
            lbls = [f"File {mbpp_labels[j]}: " if j == 0 else f"\nFile {mbpp_labels[j]}: " for j in range(4)]
            suf = mbpp_user_suffix(prompt, mbpp_labels)
        else:
            item = hp_train_items[rng.randrange(len(hp_train_items))]
            docs = item["docs_4"]
            doc_idxs = [hp_train_doc_to_idx[d] for d in docs]
            recs = [hp_train_recs[idx] for idx in doc_idxs]
            lats = [hp_train_lats[idx] for idx in doc_idxs]
            lbls = [f"Document {j+1}: " if j == 0 else f"\nDocument {j+1}: " for j in range(4)]
            suf = hotpot_user_suffix(item["question"])

        # Anneal sharpness weight slightly over training so gate first learns salience then binarizes
        sharp_w = beta_sharp * min(1.0, step / max(1.0, steps * 0.4))

        probs_per_doc = [torch.sigmoid(gate(r["w_mid"].to(dev), r["w_last"].to(dev))) for r in recs]
        all_p = torch.cat([p for p in probs_per_doc if p.numel() > 0], dim=0)
        mean_p = all_p.mean()
        loss_budget = lambda_budget * (mean_p - target_keep) ** 2
        loss_sharp = sharp_w * (all_p * (1.0 - all_p)).mean()

        p_emb, key_bias = build_diff_gated_prompt(recv, recs, lats, probs_per_doc, lbls, suf, gate_scale)

        with sdpa_kernel(SDPBackend.MATH):
            if is_mbpp:
                mask = make_4d_attn_mask(key_bias, dt)
                out = recv.model(inputs_embeds=p_emb.unsqueeze(0), attention_mask=mask, use_cache=False)
                # Next-token logits over the 4 single-token choice letters A/B/C/D
                choice_logits = out.logits[0, -1, mbpp_choice_ids].float()
                loss_task = F.cross_entropy(
                    choice_logits.unsqueeze(0),
                    torch.tensor([ans_idx], dtype=torch.long, device=dev),
                )
                hist_mbpp_ce.append(float(loss_task.item()))
                hist_keep_mbpp.append(float(mean_p.item()))
            else:
                ans_toks = recv.tokenizer.encode(item["answer"], add_special_tokens=False)
                if not ans_toks:
                    continue
                with torch.no_grad():
                    ans_emb = embed(torch.tensor(ans_toks, dtype=torch.long, device=dev)).to(dt)
                full_emb = torch.cat([p_emb, ans_emb], dim=0)
                full_bias = torch.cat([key_bias, torch.zeros((len(ans_toks),), dtype=torch.float32, device=dev)], dim=0)
                mask = make_4d_attn_mask(full_bias, dt)
                out = recv.model(inputs_embeds=full_emb.unsqueeze(0), attention_mask=mask, use_cache=False)
                p_len = p_emb.shape[0]
                ans_logits = out.logits[0, p_len - 1 : p_len - 1 + len(ans_toks), :].float()
                ans_tgt = torch.tensor(ans_toks, dtype=torch.long, device=dev)
                loss_task = F.cross_entropy(ans_logits, ans_tgt)
                hist_hp_nll.append(float(loss_task.item()))
                hist_keep_hp.append(float(mean_p.item()))

            loss = loss_task + loss_budget + loss_sharp
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            opt.step()
            sched.step()

        if step in (1, 50, 150, 300, 450, steps):
            m_l = float(np.mean(hist_mbpp_ce[-40:])) if hist_mbpp_ce else 0.0
            h_l = float(np.mean(hist_hp_nll[-40:])) if hist_hp_nll else 0.0
            m_k = float(np.mean(hist_keep_mbpp[-40:])) if hist_keep_mbpp else 0.0
            h_k = float(np.mean(hist_keep_hp[-40:])) if hist_keep_hp else 0.0
            frac_hi = float((all_p > 0.5).float().mean().item())
            print(
                f"  [GateNet DiffAttn] Step {step:4d}/{steps} | MBPP_CE={m_l:.3f} (mean_p={100*m_k:.1f}%) | "
                f"HP_NLL={h_l:.3f} (mean_p={100*h_k:.1f}%) | p>0.5={100*frac_hi:.1f}% | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    gate.eval()
    return {
        "steps": steps,
        "target_keep": target_keep,
        "lambda_budget": lambda_budget,
        "beta_sharp": beta_sharp,
        "final_mbpp_ce_ma40": round(float(np.mean(hist_mbpp_ce[-40:])), 4),
        "final_hp_nll_ma40": round(float(np.mean(hist_hp_nll[-40:])), 4),
        "final_mbpp_keep_pct_ma40": round(100.0 * float(np.mean(hist_keep_mbpp[-40:])), 2),
        "final_hp_keep_pct_ma40": round(100.0 * float(np.mean(hist_keep_hp[-40:])), 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }


@torch.inference_mode()
def score_gate_probs(gate: TokenGateNet, recs: List[Dict], dev: torch.device) -> List[np.ndarray]:
    out = []
    for rec in recs:
        logits = gate(rec["w_mid"].to(dev), rec["w_last"].to(dev))
        out.append(torch.sigmoid(logits).cpu().numpy())
    return out


def select_gate_words(rec: Dict, probs: np.ndarray, threshold: float = 0.5, min_words: int = 1) -> str:
    n_w = len(rec["w_strs"])
    if n_w == 0:
        return ""
    keep = np.where(probs >= threshold)[0]
    if len(keep) < min_words:
        keep = np.sort(np.argsort(probs)[-min(min_words, n_w):])
    return " ".join(rec["w_strs"][int(k)] for k in keep)


def run_mbpp8_eval(
    recv: LLMWrapper,
    sender: LLMWrapper,
    enc_lat: HubEncoder,
    dec_lat: HubDecoder,
    gate: TokenGateNet,
    gate_scale: torch.Tensor,
    mbpp_test8: List[Dict],
    lat_mid_layer: int,
    seed: int = 42,
) -> Dict:
    dev, dt = recv.device, recv.dtype
    uniq_code = list(dict.fromkeys(c for it in mbpp_test8 for c in it["files"]))
    c_to_idx = {c: i for i, c in enumerate(uniq_code)}

    t0 = time.time()
    recs = extract_worker_word_features(sender, uniq_code, lat_mid_layer, max_words=160, batch_size=24)
    lats = precompute_latents(recs, enc_lat, dec_lat, dev, batch_size=32)
    probs_list = score_gate_probs(gate, recs, dev)
    print(f"[MBPP-8] Precomputed {len(uniq_code)} unique files in {time.time()-t0:.1f}s", flush=True)

    qual_examples = []
    for idx in range(min(3, len(uniq_code))):
        r = recs[idx]
        p = probs_list[idx]
        g_str = select_gate_words(r, p, threshold=0.5, min_words=1)
        s_str = select_surprisal_words(r, 10)
        qual_examples.append({
            "raw_words": len(r["w_strs"]),
            "raw_preview": uniq_code[idx][:240],
            "learned_gate_kept_words": len(g_str.split()),
            "learned_gate_text": g_str,
            "surprisal_top10_text": s_str,
        })

    gate05_strs = [select_gate_words(r, p, 0.50, 1) for r, p in zip(recs, probs_list)]
    gate20_strs = [select_gate_words(r, p, 0.20, 4) for r, p in zip(recs, probs_list)]
    surp10_strs = [select_surprisal_words(r, 10) for r in recs]
    surp28_strs = [select_surprisal_words(r, 28) for r in recs]

    gate05_embs = [text_to_emb(recv, s, gate_scale) for s in gate05_strs]
    gate20_embs = [text_to_emb(recv, s, gate_scale) for s in gate20_strs]
    surp10_embs = [text_to_emb(recv, s, gate_scale) for s in surp10_strs]
    surp28_embs = [text_to_emb(recv, s, gate_scale) for s in surp28_strs]

    gate05_wc = [len(s.split()) for s in gate05_strs]
    gate20_wc = [len(s.split()) for s in gate20_strs]
    raw_wc = [len(r["w_strs"]) for r in recs]

    gate05_bytes = [len(s.encode("utf-8")) for s in gate05_strs]
    gate20_bytes = [len(s.encode("utf-8")) for s in gate20_strs]
    surp10_bytes = [len(s.encode("utf-8")) for s in surp10_strs]
    surp28_bytes = [len(s.encode("utf-8")) for s in surp28_strs]

    methods = [
        "learned_gate_tokens_only",
        "learned_gate_plus_k6",
        "heuristic_surprisal_k6",
        "adaptive_learned_gate_k6",
        "adaptive_surprisal_k6",
    ]
    hits: Dict[str, List[float]] = {m: [] for m in methods}
    byte_acc: Dict[str, List[int]] = {m: [] for m in methods}
    word_acc: Dict[str, List[float]] = {m: [] for m in methods}
    top3_gate_rec, top3_surp_rec = [], []

    k6_bytes_per_doc = 6 * 1024 * 2  # K=6 x d_hub=1024 x fp16 = 12,288 B

    for it in mbpp_test8:
        labels = it["labels"]
        suf = mbpp_user_suffix(it["prompt"], labels)
        idxs = [c_to_idx[c] for c in it["files"]]
        ans = it["ans_idx"]

        def make_segs(mode: str, top3: set | None = None):
            segs = []
            for j, idx in enumerate(idxs):
                lbl = f"File {labels[j]}: " if j == 0 else f"\nFile {labels[j]}: "
                lat = lats[idx].to(dtype=dt, device=dev)
                if mode == "learned_gate_tokens_only":
                    e = gate05_embs[idx]
                elif mode == "learned_gate_plus_k6":
                    e = torch.cat([lat, gate05_embs[idx]], dim=0)
                elif mode == "heuristic_surprisal_k6":
                    e = torch.cat([lat, surp10_embs[idx]], dim=0)
                elif mode == "adaptive_learned_gate_k6":
                    e = torch.cat([lat, gate20_embs[idx]], dim=0) if j in top3 else lat
                elif mode == "adaptive_surprisal_k6":
                    e = torch.cat([lat, surp28_embs[idx]], dim=0) if j in top3 else lat
                segs.append((lbl, e))
            return segs

        # 1. LearnedGate Tokens Only (ablation)
        pred, _ = score_mc_chat_segments(recv, make_segs("learned_gate_tokens_only"), suf, labels)
        hits["learned_gate_tokens_only"].append(1.0 if pred == ans else 0.0)
        byte_acc["learned_gate_tokens_only"].append(sum(gate05_bytes[i] for i in idxs))
        word_acc["learned_gate_tokens_only"].append(float(np.mean([gate05_wc[i] for i in idxs])))

        # 2. LearnedGate + K=6 (also provides Round-1 routing logits!)
        pred_lg, logits_lg = score_mc_chat_segments(recv, make_segs("learned_gate_plus_k6"), suf, labels)
        hits["learned_gate_plus_k6"].append(1.0 if pred_lg == ans else 0.0)
        byte_acc["learned_gate_plus_k6"].append(len(idxs) * k6_bytes_per_doc + sum(gate05_bytes[i] for i in idxs))
        word_acc["learned_gate_plus_k6"].append(float(np.mean([gate05_wc[i] for i in idxs])))
        top3_lg = set(int(x) for x in np.argsort(logits_lg)[-3:])
        top3_gate_rec.append(1.0 if ans in top3_lg else 0.0)

        # 3. Heuristic Surprisal Top-10 + K=6 (also provides Round-1 routing logits!)
        pred_hs, logits_hs = score_mc_chat_segments(recv, make_segs("heuristic_surprisal_k6"), suf, labels)
        hits["heuristic_surprisal_k6"].append(1.0 if pred_hs == ans else 0.0)
        byte_acc["heuristic_surprisal_k6"].append(len(idxs) * k6_bytes_per_doc + sum(surp10_bytes[i] for i in idxs))
        word_acc["heuristic_surprisal_k6"].append(10.0)
        top3_hs = set(int(x) for x in np.argsort(logits_hs)[-3:])
        top3_surp_rec.append(1.0 if ans in top3_hs else 0.0)

        # 4. Adaptive LearnedGate (Round-1 Gate0.5+K6 -> Top-3 escalate to Gate0.2+K6, distractors muted)
        pred, _ = score_mc_chat_segments(recv, make_segs("adaptive_learned_gate_k6", top3_lg), suf, labels)
        hits["adaptive_learned_gate_k6"].append(1.0 if pred == ans else 0.0)
        byte_acc["adaptive_learned_gate_k6"].append(
            len(idxs) * k6_bytes_per_doc + sum(gate05_bytes[i] for i in idxs) + sum(gate20_bytes[idxs[j]] for j in top3_lg)
        )
        word_acc["adaptive_learned_gate_k6"].append(float(np.mean([gate20_wc[idxs[j]] for j in top3_lg])))

        # 5. Adaptive Surprisal (Round-1 Top10+K6 -> Top-3 escalate to Top28+K6, distractors muted)
        pred, _ = score_mc_chat_segments(recv, make_segs("adaptive_surprisal_k6", top3_hs), suf, labels)
        hits["adaptive_surprisal_k6"].append(1.0 if pred == ans else 0.0)
        byte_acc["adaptive_surprisal_k6"].append(
            len(idxs) * k6_bytes_per_doc + sum(surp10_bytes[i] for i in idxs) + sum(surp28_bytes[idxs[j]] for j in top3_hs)
        )
        word_acc["adaptive_surprisal_k6"].append(28.0)

    # End-to-end latency measurement (n=40, exact matched code paths!)
    n_lat = 40
    lat_ms: Dict[str, float] = {}
    torch.cuda.synchronize()
    t_w0 = time.perf_counter()
    for it in mbpp_test8[:n_lat]:
        _r = extract_worker_word_features(sender, it["files"], lat_mid_layer, max_words=160, batch_size=8)
        _l = precompute_latents(_r, enc_lat, dec_lat, dev, batch_size=8)
        _p = score_gate_probs(gate, _r, dev)
    torch.cuda.synchronize()
    worker_ms = (time.perf_counter() - t_w0) * 1000.0 / n_lat

    for m in methods:
        torch.cuda.synchronize()
        t_c0 = time.perf_counter()
        for it in mbpp_test8[:n_lat]:
            labels = it["labels"]
            suf = mbpp_user_suffix(it["prompt"], labels)
            idxs = [c_to_idx[c] for c in it["files"]]
            if m.startswith("adaptive_"):
                is_lg = (m == "adaptive_learned_gate_k6")
                r1_embs = gate05_embs if is_lg else surp10_embs
                r2_embs = gate20_embs if is_lg else surp28_embs
                segs1 = [
                    ((f"File {labels[j]}: " if j == 0 else f"\nFile {labels[j]}: "),
                     torch.cat([lats[idx].to(dtype=dt, device=dev), r1_embs[idx]], dim=0))
                    for j, idx in enumerate(idxs)
                ]
                _, lg1 = score_mc_chat_segments(recv, segs1, suf, labels)
                top3 = set(int(x) for x in np.argsort(lg1)[-3:])
                segs2 = [
                    ((f"File {labels[j]}: " if j == 0 else f"\nFile {labels[j]}: "),
                     torch.cat([lats[idx].to(dtype=dt, device=dev), r2_embs[idx]], dim=0) if j in top3
                     else lats[idx].to(dtype=dt, device=dev))
                    for j, idx in enumerate(idxs)
                ]
                score_mc_chat_segments(recv, segs2, suf, labels)
            else:
                segs = []
                for j, idx in enumerate(idxs):
                    lbl = f"File {labels[j]}: " if j == 0 else f"\nFile {labels[j]}: "
                    lat = lats[idx].to(dtype=dt, device=dev)
                    if m == "learned_gate_tokens_only":
                        e = gate05_embs[idx]
                    elif m == "learned_gate_plus_k6":
                        e = torch.cat([lat, gate05_embs[idx]], dim=0)
                    elif m == "heuristic_surprisal_k6":
                        e = torch.cat([lat, surp10_embs[idx]], dim=0)
                    segs.append((lbl, e))
                score_mc_chat_segments(recv, segs, suf, labels)
        torch.cuda.synchronize()
        coord_ms = (time.perf_counter() - t_c0) * 1000.0 / n_lat
        lat_ms[m] = round(worker_ms + coord_ms, 1)

    summary = {}
    for m in methods:
        mean, lo, hi = bootstrap_ci(hits[m], seed=seed)
        summary[m] = {
            "acc_pct": round(100.0 * mean, 2),
            "ci95": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
            "avg_words_per_active_doc": round(float(np.mean(word_acc[m])), 2),
            "avg_raw_words_per_doc": round(float(np.mean(raw_wc)), 2),
            "avg_bytes": round(float(np.mean(byte_acc[m])), 1),
            "e2e_ms": lat_ms[m],
        }
        print(
            f"  [MBPP-8] {m:28s} | acc={summary[m]['acc_pct']:5.2f}% {summary[m]['ci95']} | "
            f"words={summary[m]['avg_words_per_active_doc']:4.1f} | {summary[m]['e2e_ms']:5.1f} ms | "
            f"{summary[m]['avg_bytes']:.0f} B",
            flush=True,
        )

    diffs = {
        "learned_gate_plus_k6_vs_heuristic_surprisal_k6": [
            round(100.0 * x, 2)
            for x in paired_bootstrap_diff(hits["learned_gate_plus_k6"], hits["heuristic_surprisal_k6"], seed=seed)
        ],
        "learned_gate_plus_k6_vs_learned_gate_tokens_only": [
            round(100.0 * x, 2)
            for x in paired_bootstrap_diff(hits["learned_gate_plus_k6"], hits["learned_gate_tokens_only"], seed=seed)
        ],
        "adaptive_learned_gate_k6_vs_adaptive_surprisal_k6": [
            round(100.0 * x, 2)
            for x in paired_bootstrap_diff(hits["adaptive_learned_gate_k6"], hits["adaptive_surprisal_k6"], seed=seed)
        ],
    }

    return {
        "n_eval": len(mbpp_test8),
        "worker_extract_ms": round(worker_ms, 1),
        "round1_gate_top3_recall_pct": round(100.0 * float(np.mean(top3_gate_rec)), 2),
        "round1_surp_top3_recall_pct": round(100.0 * float(np.mean(top3_surp_rec)), 2),
        "methods": summary,
        "paired_diffs_pct": diffs,
        "qualitative_examples": qual_examples,
    }


def run_hotpot10_eval(
    recv: LLMWrapper,
    sender: LLMWrapper,
    enc_lat: HubEncoder,
    dec_lat: HubDecoder,
    gate: TokenGateNet,
    gate_scale: torch.Tensor,
    hp_eval: List[Dict],
    lat_mid_layer: int,
    seed: int = 42,
) -> Dict:
    dev, dt = recv.device, recv.dtype
    uniq_docs = list(dict.fromkeys(d for it in hp_eval for d in it["docs_10"]))
    d_to_idx = {d: i for i, d in enumerate(uniq_docs)}

    t0 = time.time()
    recs = extract_worker_word_features(sender, uniq_docs, lat_mid_layer, max_words=160, batch_size=24)
    lats = precompute_latents(recs, enc_lat, dec_lat, dev, batch_size=32)
    probs_list = score_gate_probs(gate, recs, dev)
    print(f"[HotpotQA-10Doc] Precomputed {len(uniq_docs)} unique docs in {time.time()-t0:.1f}s", flush=True)

    qual_examples = []
    for idx in range(min(2, len(uniq_docs))):
        r = recs[idx]
        p = probs_list[idx]
        g_str = select_gate_words(r, p, threshold=0.5, min_words=1)
        g25_str = select_gate_words(r, p, threshold=0.25, min_words=3)
        s_str = select_surprisal_words(r, 8)
        qual_examples.append({
            "raw_words": len(r["w_strs"]),
            "raw_preview": uniq_docs[idx][:260],
            "learned_gate_p50_text": g_str,
            "learned_gate_p25_kept_words": len(g25_str.split()),
            "learned_gate_p25_text": g25_str,
            "surprisal_top8_text": s_str,
        })

    gate05_strs = [select_gate_words(r, p, 0.50, 1) for r, p in zip(recs, probs_list)]
    gate25_strs = [select_gate_words(r, p, 0.25, 3) for r, p in zip(recs, probs_list)]
    gate15_strs = [select_gate_words(r, p, 0.15, 6) for r, p in zip(recs, probs_list)]
    surp8_strs = [select_surprisal_words(r, 8) for r in recs]
    surp28_strs = [select_surprisal_words(r, 28) for r in recs]

    gate05_embs = [text_to_emb(recv, s, gate_scale) for s in gate05_strs]
    gate25_embs = [text_to_emb(recv, s, gate_scale) for s in gate25_strs]
    gate15_embs = [text_to_emb(recv, s, gate_scale) for s in gate15_strs]
    surp8_embs = [text_to_emb(recv, s, gate_scale) for s in surp8_strs]
    surp28_embs = [text_to_emb(recv, s, gate_scale) for s in surp28_strs]

    gate05_wc = [len(s.split()) for s in gate05_strs]
    gate25_wc = [len(s.split()) for s in gate25_strs]
    gate15_wc = [len(s.split()) for s in gate15_strs]
    raw_wc = [len(r["w_strs"]) for r in recs]

    gate05_bytes = [len(s.encode("utf-8")) for s in gate05_strs]
    gate25_bytes = [len(s.encode("utf-8")) for s in gate25_strs]
    gate15_bytes = [len(s.encode("utf-8")) for s in gate15_strs]
    surp8_bytes = [len(s.encode("utf-8")) for s in surp8_strs]
    surp28_bytes = [len(s.encode("utf-8")) for s in surp28_strs]

    yes_id = recv.tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = recv.tokenizer.encode("No", add_special_tokens=False)[0]

    methods = [
        "learned_gate_tokens_only",
        "learned_gate_plus_k6",
        "learned_gate_p25_tokens_only",
        "learned_gate_p25_plus_k6",
        "heuristic_surprisal_k6",
        "adaptive_learned_gate_k6",
        "adaptive_surprisal_k6",
    ]
    f1s: Dict[str, List[float]] = {m: [] for m in methods}
    ems: Dict[str, List[float]] = {m: [] for m in methods}
    byte_acc: Dict[str, List[int]] = {m: [] for m in methods}
    word_acc: Dict[str, List[float]] = {m: [] for m in methods}

    k6_bytes_per_doc = 6 * 1024 * 2

    for it in hp_eval:
        q = it["question"]
        gold = it["answer"]
        suf = hotpot_user_suffix(q)
        idxs = [d_to_idx[d] for d in it["docs_10"]]

        # Round-1 ranking packets (matched to fast_adaptive_neuralese_showdown.py: K=6 + compact words)
        pkts_lg = [torch.cat([lats[i].to(dtype=dt, device=dev), gate25_embs[i]], dim=0) for i in idxs]
        pkts_hs = [torch.cat([lats[i].to(dtype=dt, device=dev), surp8_embs[i]], dim=0) for i in idxs]
        top3_lg = set(int(x) for x in np.argsort(rank_hotpot_agents_neuralese(recv, pkts_lg, q, yes_id, no_id))[-3:])
        top3_hs = set(int(x) for x in np.argsort(rank_hotpot_agents_neuralese(recv, pkts_hs, q, yes_id, no_id))[-3:])

        for m in methods:
            segs = []
            for j, idx in enumerate(idxs):
                lbl = f"Document {j+1}: " if j == 0 else f"\nDocument {j+1}: "
                lat = lats[idx].to(dtype=dt, device=dev)
                if m == "learned_gate_tokens_only":
                    e = gate05_embs[idx]
                elif m == "learned_gate_plus_k6":
                    e = torch.cat([lat, gate05_embs[idx]], dim=0)
                elif m == "learned_gate_p25_tokens_only":
                    e = gate25_embs[idx]
                elif m == "learned_gate_p25_plus_k6":
                    e = torch.cat([lat, gate25_embs[idx]], dim=0)
                elif m == "heuristic_surprisal_k6":
                    e = torch.cat([lat, surp8_embs[idx]], dim=0)
                elif m == "adaptive_learned_gate_k6":
                    e = torch.cat([lat, gate15_embs[idx]], dim=0) if j in top3_lg else lat
                elif m == "adaptive_surprisal_k6":
                    e = torch.cat([lat, surp28_embs[idx]], dim=0) if j in top3_hs else lat
                segs.append((lbl, e))
            pred = greedy_chat_segments(recv, segs, suf, max_new_tokens=18)
            f1, em = token_f1(pred, [gold])
            f1s[m].append(f1)
            ems[m].append(em)

        byte_acc["learned_gate_tokens_only"].append(sum(gate05_bytes[i] for i in idxs))
        word_acc["learned_gate_tokens_only"].append(float(np.mean([gate05_wc[i] for i in idxs])))

        byte_acc["learned_gate_plus_k6"].append(len(idxs) * k6_bytes_per_doc + sum(gate05_bytes[i] for i in idxs))
        word_acc["learned_gate_plus_k6"].append(float(np.mean([gate05_wc[i] for i in idxs])))

        byte_acc["learned_gate_p25_tokens_only"].append(sum(gate25_bytes[i] for i in idxs))
        word_acc["learned_gate_p25_tokens_only"].append(float(np.mean([gate25_wc[i] for i in idxs])))

        byte_acc["learned_gate_p25_plus_k6"].append(len(idxs) * k6_bytes_per_doc + sum(gate25_bytes[i] for i in idxs))
        word_acc["learned_gate_p25_plus_k6"].append(float(np.mean([gate25_wc[i] for i in idxs])))

        byte_acc["heuristic_surprisal_k6"].append(len(idxs) * k6_bytes_per_doc + sum(surp8_bytes[i] for i in idxs))
        word_acc["heuristic_surprisal_k6"].append(8.0)

        byte_acc["adaptive_learned_gate_k6"].append(
            len(idxs) * k6_bytes_per_doc + sum(gate25_bytes[i] for i in idxs) + sum(gate15_bytes[idxs[j]] for j in top3_lg)
        )
        word_acc["adaptive_learned_gate_k6"].append(float(np.mean([gate15_wc[idxs[j]] for j in top3_lg])))

        byte_acc["adaptive_surprisal_k6"].append(
            len(idxs) * k6_bytes_per_doc + sum(surp8_bytes[i] for i in idxs) + sum(surp28_bytes[idxs[j]] for j in top3_hs)
        )
        word_acc["adaptive_surprisal_k6"].append(28.0)

    # End-to-end latency measurement (n=30, exact matched code paths!)
    n_lat = 30
    lat_ms: Dict[str, float] = {}
    torch.cuda.synchronize()
    t_w0 = time.perf_counter()
    for it in hp_eval[:n_lat]:
        _r = extract_worker_word_features(sender, it["docs_10"], lat_mid_layer, max_words=160, batch_size=10)
        _l = precompute_latents(_r, enc_lat, dec_lat, dev, batch_size=10)
        _p = score_gate_probs(gate, _r, dev)
    torch.cuda.synchronize()
    worker_ms = (time.perf_counter() - t_w0) * 1000.0 / n_lat

    for m in methods:
        torch.cuda.synchronize()
        t_c0 = time.perf_counter()
        for it in hp_eval[:n_lat]:
            q = it["question"]
            suf = hotpot_user_suffix(q)
            idxs = [d_to_idx[d] for d in it["docs_10"]]
            if m.startswith("adaptive_"):
                is_lg = (m == "adaptive_learned_gate_k6")
                r1_embs = gate25_embs if is_lg else surp8_embs
                r2_embs = gate15_embs if is_lg else surp28_embs
                pkts = [torch.cat([lats[i].to(dtype=dt, device=dev), r1_embs[i]], dim=0) for i in idxs]
                r_sc = rank_hotpot_agents_neuralese(recv, pkts, q, yes_id, no_id)
                top3 = set(int(x) for x in np.argsort(r_sc)[-3:])
                segs = [
                    ((f"Document {j+1}: " if j == 0 else f"\nDocument {j+1}: "),
                     torch.cat([lats[idx].to(dtype=dt, device=dev), r2_embs[idx]], dim=0) if j in top3
                     else lats[idx].to(dtype=dt, device=dev))
                    for j, idx in enumerate(idxs)
                ]
                greedy_chat_segments(recv, segs, suf, max_new_tokens=18)
            else:
                segs = []
                for j, idx in enumerate(idxs):
                    lbl = f"Document {j+1}: " if j == 0 else f"\nDocument {j+1}: "
                    lat = lats[idx].to(dtype=dt, device=dev)
                    if m == "learned_gate_tokens_only":
                        e = gate05_embs[idx]
                    elif m == "learned_gate_plus_k6":
                        e = torch.cat([lat, gate05_embs[idx]], dim=0)
                    elif m == "learned_gate_p25_tokens_only":
                        e = gate25_embs[idx]
                    elif m == "learned_gate_p25_plus_k6":
                        e = torch.cat([lat, gate25_embs[idx]], dim=0)
                    elif m == "heuristic_surprisal_k6":
                        e = torch.cat([lat, surp8_embs[idx]], dim=0)
                    segs.append((lbl, e))
                greedy_chat_segments(recv, segs, suf, max_new_tokens=18)
        torch.cuda.synchronize()
        coord_ms = (time.perf_counter() - t_c0) * 1000.0 / n_lat
        lat_ms[m] = round(worker_ms + coord_ms, 1)

    summary = {}
    for m in methods:
        mean, lo, hi = bootstrap_ci(f1s[m], seed=seed)
        em_m, _, _ = bootstrap_ci(ems[m], seed=seed)
        summary[m] = {
            "f1_pct": round(100.0 * mean, 2),
            "ci95": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
            "em_pct": round(100.0 * em_m, 2),
            "avg_words_per_active_doc": round(float(np.mean(word_acc[m])), 2),
            "avg_raw_words_per_doc": round(float(np.mean(raw_wc)), 2),
            "avg_bytes": round(float(np.mean(byte_acc[m])), 1),
            "e2e_ms": lat_ms[m],
        }
        print(
            f"  [HotpotQA-10Doc] {m:28s} | F1={summary[m]['f1_pct']:5.2f}% {summary[m]['ci95']} | "
            f"EM={summary[m]['em_pct']:5.2f}% | words={summary[m]['avg_words_per_active_doc']:4.1f} | "
            f"{summary[m]['e2e_ms']:5.1f} ms | {summary[m]['avg_bytes']:.0f} B",
            flush=True,
        )

    diffs = {
        "learned_gate_p25_plus_k6_vs_heuristic_surprisal_k6": [
            round(100.0 * x, 2)
            for x in paired_bootstrap_diff(f1s["learned_gate_p25_plus_k6"], f1s["heuristic_surprisal_k6"], seed=seed)
        ],
        "learned_gate_p25_plus_k6_vs_learned_gate_p25_tokens_only": [
            round(100.0 * x, 2)
            for x in paired_bootstrap_diff(f1s["learned_gate_p25_plus_k6"], f1s["learned_gate_p25_tokens_only"], seed=seed)
        ],
        "adaptive_learned_gate_k6_vs_adaptive_surprisal_k6": [
            round(100.0 * x, 2)
            for x in paired_bootstrap_diff(f1s["adaptive_learned_gate_k6"], f1s["adaptive_surprisal_k6"], seed=seed)
        ],
    }

    return {
        "n_eval": len(hp_eval),
        "worker_extract_ms": round(worker_ms, 1),
        "methods": summary,
        "paired_diffs_f1_pct": diffs,
        "qualitative_examples": qual_examples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-path", type=str, required=True)
    parser.add_argument("--gate-steps", type=int, default=600)
    parser.add_argument("--target-keep", type=float, default=0.16)
    parser.add_argument("--lambda-budget", type=float, default=10.0)
    parser.add_argument("--beta-sharp", type=float, default=0.08)
    parser.add_argument("--n-hp-eval", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="results/learned_gate_swarm.json")
    args = parser.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("Loading frozen models (SmolLM2-1.7B worker, Qwen2.5-1.5B coordinator)...", flush=True)
    sender = LLMWrapper("smollm")
    recv = LLMWrapper("qwen")
    dev = recv.device
    lat_mid_layer = 12

    print(f"Loading HubEncoder & HubDecoder from {args.ckpt_path}...", flush=True)
    ckpt = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    enc_lat = HubEncoder(k_thoughts=6, d_src=sender.hidden_size, d_hub=1024, n_layers=2, n_heads=16, max_pos=1024).to(dev)
    enc_lat.load_state_dict(ckpt["K6_LiteralSelWords"]["enc_lat"])
    enc_lat.eval()

    dst_emb_norm = float(recv.model.get_input_embeddings().weight.float().norm(dim=-1).mean().item())
    dec_lat = HubDecoder(d_hub=1024, d_dst=recv.hidden_size, dst_emb_norm=dst_emb_norm).to(dev)
    dec_lat.load_state_dict(ckpt["K6_LiteralSelWords"]["dec_lat"])
    dec_lat.eval()
    gate_scale = ckpt["K6_LiteralSelWords"]["gate"].to(dev).float()

    print("Preparing disjoint train & eval splits for MBPP and HotpotQA...", flush=True)
    mbpp_train_rows, _mbpp_test4, mbpp_test8 = prepare_mbpp_splits(seed=args.seed)
    hp_train_items, hp_eval_items = prepare_hotpot_splits(n_train=400, n_eval=args.n_hp_eval, seed=args.seed)

    print(f"Pre-extracting worker features for MBPP train ({len(mbpp_train_rows)} files)...", flush=True)
    mbpp_train_codes = [c for _, c in mbpp_train_rows]
    mbpp_train_recs = extract_worker_word_features(sender, mbpp_train_codes, lat_mid_layer, max_words=160, batch_size=24)
    precompute_qwen_word_tokens(recv, mbpp_train_recs)
    mbpp_train_lats = precompute_latents(mbpp_train_recs, enc_lat, dec_lat, dev, batch_size=32)

    uniq_hp_train = list(dict.fromkeys(d for it in hp_train_items for d in it["docs_4"]))
    hp_train_d2i = {d: i for i, d in enumerate(uniq_hp_train)}
    print(f"Pre-extracting worker features for HotpotQA train ({len(uniq_hp_train)} docs)...", flush=True)
    hp_train_recs = extract_worker_word_features(sender, uniq_hp_train, lat_mid_layer, max_words=160, batch_size=24)
    precompute_qwen_word_tokens(recv, hp_train_recs)
    hp_train_lats = precompute_latents(hp_train_recs, enc_lat, dec_lat, dev, batch_size=32)

    gate = TokenGateNet(d_src=sender.hidden_size, hidden=256, init_bias=-1.2).to(dev)
    print(f"Training TokenGateNet ({sum(p.numel() for p in gate.parameters()):,} params) via DiffAttn...", flush=True)
    train_stats = train_token_gate_diff_attn(
        gate=gate,
        recv=recv,
        gate_scale=gate_scale,
        mbpp_train_rows=mbpp_train_rows,
        mbpp_train_recs=mbpp_train_recs,
        mbpp_train_lats=mbpp_train_lats,
        hp_train_items=hp_train_items,
        hp_train_doc_to_idx=hp_train_d2i,
        hp_train_recs=hp_train_recs,
        hp_train_lats=hp_train_lats,
        steps=args.gate_steps,
        target_keep=args.target_keep,
        lambda_budget=args.lambda_budget,
        beta_sharp=args.beta_sharp,
        seed=args.seed,
    )

    del mbpp_train_recs, mbpp_train_lats, hp_train_recs, hp_train_lats
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Evaluating Learned TokenGateNet on MBPP-8 (n=257) ===", flush=True)
    mbpp8_res = run_mbpp8_eval(recv, sender, enc_lat, dec_lat, gate, gate_scale, mbpp_test8, lat_mid_layer, seed=args.seed)

    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Evaluating Learned TokenGateNet on HotpotQA-10Doc (n=200) ===", flush=True)
    hp10_res = run_hotpot10_eval(recv, sender, enc_lat, dec_lat, gate, gate_scale, hp_eval_items, lat_mid_layer, seed=args.seed)

    out = {
        "config": vars(args),
        "gate_params": sum(p.numel() for p in gate.parameters()),
        "train_stats": train_stats,
        "mbpp8": mbpp8_res,
        "hotpot10": hp10_res,
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved learned gate results to {args.out_json} in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
