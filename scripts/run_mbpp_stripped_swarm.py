"""Non-Extractive Multi-Agent Showdown: Identifier-Stripped MBPP-8 (`def f0(v0, v1):`).

When function and variable names are stripped via Python AST, no 3-word extractive
signature cheat exists — agents must understand what the algorithm actually computes.

Compares on the full sanitized MBPP-8 test set (n=257, 8 parallel SmolLM2-1.7B workers ->
frozen Qwen2.5-1.5B coordinator, BOTH LLMs 100% frozen):
  1. Nothing (0-doc floor, chance = 12.5%)
  2. Verbatim_Stripped (all 8 full stripped files)
  3. Eng_Summary_48 (all 8 workers autoregressively explain stripped code, <=48 tok/worker)
  4. Eng_Summary_128 (all 8 workers autoregressively explain stripped code, <=128 tok/worker)
  5. LearnedGate_TokensOnly (1-pass learned extractive token pruner, 0 Neuralese vectors)
  6. Pure_K6_Neuralese (0 literal words — 100% continuous K=6 latent vectors!)
  7. Pure_K6_Shuffled (control: permuted K=6 vectors -> should drop to ~12.5% chance)
  8. Joint_K6_Plus_LearnedGate (Hybrid: K=6 Neuralese + learned gated tokens)
"""

from __future__ import annotations

import argparse
import ast
import builtins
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
    mbpp_user_suffix,
    precompute_latents,
    score_mc_chat_segments,
    split_chat_wrapper,
)
from scripts.run_learned_gate_swarm import (
    TokenGateNet,
    build_diff_gated_prompt,
    extract_worker_word_features,
    make_4d_attn_mask,
    precompute_qwen_word_tokens,
    score_gate_probs,
    select_gate_words,
    text_to_emb,
)
from scripts.run_mbpp_hotpot_swarm import prepare_mbpp_splits
from src.eval_utils import batched_greedy_generate, bootstrap_ci, paired_bootstrap_diff
from src.hub import HubDecoder, HubEncoder, collate_cached_states, make_warmup_cosine_scheduler
from src.models import LLMWrapper

BUILTIN_NAMES = set(dir(builtins)) | {"True", "False", "None"}


class IdentifierStripper(ast.NodeTransformer):
    """Deterministically rename user-defined functions (f0, f1, ...) and variables (v0, v1, ...)."""

    def __init__(self):
        self.func_map: Dict[str, str] = {}
        self.var_map: Dict[str, str] = {}
        self.imported: set[str] = set()

    def _collect_imports_and_defs(self, tree: ast.AST):
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.imported.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    self.imported.add(alias.asname or alias.name)
            elif isinstance(node, ast.FunctionDef):
                if node.name not in self.func_map and node.name not in BUILTIN_NAMES:
                    self.func_map[node.name] = f"f{len(self.func_map)}"

    def _get_var(self, name: str) -> str:
        if name in self.func_map:
            return self.func_map[name]
        if name in BUILTIN_NAMES or name in self.imported:
            return name
        if name not in self.var_map:
            self.var_map[name] = f"v{len(self.var_map)}"
        return self.var_map[name]

    def strip(self, code: str) -> str:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return code
        self._collect_imports_and_defs(tree)
        # Collect all bound local variable names first so Load references are renamed consistently
        for node in ast.walk(tree):
            if isinstance(node, ast.arg):
                self._get_var(node.arg)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                self._get_var(node.id)
        new_tree = self.visit(tree)
        ast.fix_missing_locations(new_tree)
        return ast.unparse(new_tree)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        if node.name in self.func_map:
            node.name = self.func_map[node.name]
        # Strip docstring if present
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:] or [ast.Pass()]
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg):
        node.arg = self._get_var(node.arg)
        node.annotation = None
        return node

    def visit_Name(self, node: ast.Name):
        if node.id in self.func_map:
            node.id = self.func_map[node.id]
        elif node.id in self.var_map:
            node.id = self.var_map[node.id]
        return node


def strip_identifiers(code: str) -> str:
    return IdentifierStripper().strip(code)


def train_pure_neuralese_on_stripped(
    enc_lat: HubEncoder,
    dec_lat: HubDecoder,
    recv: LLMWrapper,
    train_rows: List[Tuple[str, str]],
    train_recs: List[Dict],
    steps: int = 700,
    lr: float = 5e-4,
    seed: int = 42,
) -> Dict:
    """Train HubEncoder + HubDecoder on stripped MBPP train+val via dense description NLL + 4-way MC CE.

    Both LLMs remain 100% frozen; only HubEncoder + HubDecoder weights are updated.
    """
    dev, dt = recv.device, recv.dtype
    for p in recv.model.parameters():
        p.requires_grad_(False)
    recv.model.eval()

    enc_lat.to(dev).train()
    dec_lat.to(dev).train()
    params = list(enc_lat.parameters()) + list(dec_lat.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = make_warmup_cosine_scheduler(opt, warmup_steps=50, total_steps=steps)
    rng = random.Random(seed)
    t0 = time.time()

    embed = recv.model.get_input_embeddings()
    mbpp_labels = ["A", "B", "C", "D"]
    mbpp_choice_ids = torch.tensor(
        [recv.tokenizer.encode(c, add_special_tokens=False)[0] for c in mbpp_labels],
        dtype=torch.long,
        device=dev,
    )

    # Pre-encode description prompts
    desc_pre, desc_post = split_chat_wrapper(
        recv, "\nDescribe concisely in one sentence what this Python function computes."
    )
    with torch.no_grad():
        desc_pre_e = embed(torch.tensor(desc_pre, dtype=torch.long, device=dev)).to(dt)
        desc_post_e = embed(torch.tensor(desc_post, dtype=torch.long, device=dev)).to(dt)
        code_hdr_e = embed(
            torch.tensor(recv.tokenizer.encode("Code: ", add_special_tokens=False), dtype=torch.long, device=dev)
        ).to(dt)

    hist_desc, hist_mc = [], []

    for step in range(1, steps + 1):
        # Alternate dense description reconstruction (odd) and 4-way MC localization (even)
        is_desc = (step % 2 == 1)

        if is_desc:
            # Batch of 4 stripped functions -> predict their English task prompts from K=6 latents alone
            idxs = rng.sample(range(len(train_rows)), 4)
            hm, hl, pm = collate_cached_states([(train_recs[i]["h_mid"], train_recs[i]["h_last"]) for i in idxs], dev)
            z_lat = dec_lat(enc_lat(hm, hl, pm)).to(dt)  # (4, K, D_qwen)

            seqs, p_lens, tgt_list = [], [], []
            for b, idx in enumerate(idxs):
                tgt_ids = recv.tokenizer.encode(train_rows[idx][0], add_special_tokens=False)[:48]
                with torch.no_grad():
                    tgt_e = embed(torch.tensor(tgt_ids, dtype=torch.long, device=dev)).to(dt)
                p_e = torch.cat([desc_pre_e, code_hdr_e, z_lat[b], desc_post_e], dim=0)
                p_lens.append(p_e.shape[0])
                seqs.append(torch.cat([p_e, tgt_e], dim=0))
                tgt_list.append(tgt_ids)

            max_t = max(s.shape[0] for s in seqs)
            batch_emb = torch.zeros((len(seqs), max_t, recv.hidden_size), dtype=dt, device=dev)
            attn_mask = torch.zeros((len(seqs), max_t), dtype=torch.long, device=dev)
            for b, s in enumerate(seqs):
                batch_emb[b, : s.shape[0]] = s
                attn_mask[b, : s.shape[0]] = 1

            out = recv.model(inputs_embeds=batch_emb, attention_mask=attn_mask, use_cache=False)
            loss_terms = []
            for b, (p_len, tgt_ids) in enumerate(zip(p_lens, tgt_list)):
                lg = out.logits[b, p_len - 1 : p_len - 1 + len(tgt_ids), :].float()
                tgt = torch.tensor(tgt_ids, dtype=torch.long, device=dev)
                loss_terms.append(F.cross_entropy(lg, tgt))
            loss = torch.stack(loss_terms).mean()
            hist_desc.append(float(loss.item()))
        else:
            # 4-way MC localization from K=6 latents alone
            gold_i = rng.randrange(len(train_rows))
            prompt, _ = train_rows[gold_i]
            pool = [j for j in range(len(train_rows)) if j != gold_i]
            chosen = [gold_i] + rng.sample(pool, 3)
            order = [0, 1, 2, 3]
            rng.shuffle(order)
            doc_idxs = [chosen[o] for o in order]
            ans_idx = order.index(0)

            hm, hl, pm = collate_cached_states([(train_recs[i]["h_mid"], train_recs[i]["h_last"]) for i in doc_idxs], dev)
            z_lat = dec_lat(enc_lat(hm, hl, pm)).to(dt)  # (4, K, D_qwen)

            segs = [
                ((f"File {mbpp_labels[j]}: " if j == 0 else f"\nFile {mbpp_labels[j]}: "), z_lat[j])
                for j in range(4)
            ]
            suf = mbpp_user_suffix(prompt, mbpp_labels)
            p_emb = build_chat_segments_emb(recv, segs, suf).unsqueeze(0)
            out = recv.model(inputs_embeds=p_emb, use_cache=False)
            choice_logits = out.logits[0, -1, mbpp_choice_ids].float()
            loss = F.cross_entropy(
                choice_logits.unsqueeze(0),
                torch.tensor([ans_idx], dtype=torch.long, device=dev),
            )
            hist_mc.append(float(loss.item()))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        if step in (1, 100, 300, 500, steps):
            dl = float(np.mean(hist_desc[-40:])) if hist_desc else 0.0
            ml = float(np.mean(hist_mc[-40:])) if hist_mc else 0.0
            print(
                f"  [PureNeuralese] Step {step:4d}/{steps} | desc_NLL={dl:.3f} | mc4_CE={ml:.3f} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    enc_lat.eval()
    dec_lat.eval()
    return {
        "steps": steps,
        "final_desc_nll_ma40": round(float(np.mean(hist_desc[-40:])), 4),
        "final_mc4_ce_ma40": round(float(np.mean(hist_mc[-40:])), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def train_gate_on_stripped(
    gate: TokenGateNet,
    recv: LLMWrapper,
    train_rows: List[Tuple[str, str]],
    train_recs: List[Dict],
    train_lats: List[torch.Tensor],
    steps: int = 400,
    target_keep: float = 0.16,
    lambda_budget: float = 10.0,
    beta_sharp: float = 0.08,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict:
    """Train TokenGateNet via DiffAttn on stripped MBPP train+val (with K=6 latents present)."""
    dev, dt = recv.device, recv.dtype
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
    gate_scale = torch.ones((1,), dtype=torch.float32, device=dev)
    hist_ce, hist_keep = [], []

    for step in range(1, steps + 1):
        gold_i = rng.randrange(len(train_rows))
        prompt, _ = train_rows[gold_i]
        pool = [j for j in range(len(train_rows)) if j != gold_i]
        chosen = [gold_i] + rng.sample(pool, 3)
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        doc_idxs = [chosen[o] for o in order]
        ans_idx = order.index(0)
        recs = [train_recs[i] for i in doc_idxs]
        lats = [train_lats[i] for i in doc_idxs]
        lbls = [f"File {mbpp_labels[j]}: " if j == 0 else f"\nFile {mbpp_labels[j]}: " for j in range(4)]
        suf = mbpp_user_suffix(prompt, mbpp_labels)

        sharp_w = beta_sharp * min(1.0, step / max(1.0, steps * 0.4))
        probs_per_doc = [torch.sigmoid(gate(r["w_mid"].to(dev), r["w_last"].to(dev))) for r in recs]
        all_p = torch.cat([p for p in probs_per_doc if p.numel() > 0], dim=0)
        mean_p = all_p.mean()
        loss_budget = lambda_budget * (mean_p - target_keep) ** 2
        loss_sharp = sharp_w * (all_p * (1.0 - all_p)).mean()

        p_emb, key_bias = build_diff_gated_prompt(recv, recs, lats, probs_per_doc, lbls, suf, gate_scale)
        with sdpa_kernel(SDPBackend.MATH):
            mask = make_4d_attn_mask(key_bias, dt)
            out = recv.model(inputs_embeds=p_emb.unsqueeze(0), attention_mask=mask, use_cache=False)
            choice_logits = out.logits[0, -1, mbpp_choice_ids].float()
            loss_task = F.cross_entropy(
                choice_logits.unsqueeze(0),
                torch.tensor([ans_idx], dtype=torch.long, device=dev),
            )
            loss = loss_task + loss_budget + loss_sharp
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            opt.step()
            sched.step()

        hist_ce.append(float(loss_task.item()))
        hist_keep.append(float(mean_p.item()))
        if step in (1, 100, 200, 300, steps):
            print(
                f"  [Stripped GateNet] Step {step:4d}/{steps} | CE={np.mean(hist_ce[-40:]):.3f} | "
                f"mean_p={100*np.mean(hist_keep[-40:]):.1f}% | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    gate.eval()
    return {
        "steps": steps,
        "final_ce_ma40": round(float(np.mean(hist_ce[-40:])), 4),
        "final_keep_pct_ma40": round(100.0 * float(np.mean(hist_keep[-40:])), 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def make_eng_summary_prompt(sender: LLMWrapper, code: str) -> str:
    return sender.tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": (
                    f"Code:\n{code}\n\n"
                    "Explain concisely in plain English what this Python function computes (inputs, logic, output)."
                ),
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-path", type=str, required=True)
    parser.add_argument("--neuralese-steps", type=int, default=700)
    parser.add_argument("--gate-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="results/mbpp_stripped_swarm.json")
    args = parser.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("Loading frozen models (SmolLM2-1.7B worker, Qwen2.5-1.5B coordinator)...", flush=True)
    sender = LLMWrapper("smollm")
    recv = LLMWrapper("qwen")
    dev, dt = recv.device, recv.dtype
    lat_mid_layer = 12

    print("Preparing identifier-stripped MBPP train+val (163) and MBPP-8 test (257)...", flush=True)
    raw_train_rows, _raw_test4, raw_test8 = prepare_mbpp_splits(seed=args.seed)
    train_rows = [(p, strip_identifiers(c)) for p, c in raw_train_rows]
    test8 = [
        {
            "files": [strip_identifiers(c) for c in it["files"]],
            "prompt": it["prompt"],
            "labels": it["labels"],
            "ans_idx": it["ans_idx"],
        }
        for it in raw_test8
    ]

    strip_examples = [
        {"prompt": raw_train_rows[i][0], "raw": raw_train_rows[i][1][:220], "stripped": train_rows[i][1][:220]}
        for i in range(3)
    ]
    print("Sample identifier-stripped function:\n", strip_examples[0]["stripped"], "\n", flush=True)

    # Warm-start HubEncoder & HubDecoder from existing checkpoint, then train on stripped code
    ckpt = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    enc_lat = HubEncoder(k_thoughts=6, d_src=sender.hidden_size, d_hub=1024, n_layers=2, n_heads=16, max_pos=1024).to(dev)
    enc_lat.load_state_dict(ckpt["Hybrid_Frozen"]["enc_lat"])
    dst_emb_norm = float(recv.model.get_input_embeddings().weight.float().norm(dim=-1).mean().item())
    dec_lat = HubDecoder(d_hub=1024, d_dst=recv.hidden_size, dst_emb_norm=dst_emb_norm).to(dev)
    dec_lat.load_state_dict(ckpt["Hybrid_Frozen"]["dec_lat"])

    print("Extracting worker features for stripped MBPP train (163 files)...", flush=True)
    train_recs = extract_worker_word_features(sender, [c for _, c in train_rows], lat_mid_layer, max_words=160, batch_size=24)
    precompute_qwen_word_tokens(recv, train_recs)

    print(f"Training Pure K=6 Neuralese ({args.neuralese_steps} steps) on stripped MBPP train...", flush=True)
    neur_train_stats = train_pure_neuralese_on_stripped(
        enc_lat, dec_lat, recv, train_rows, train_recs, steps=args.neuralese_steps, seed=args.seed
    )

    train_lats = precompute_latents(train_recs, enc_lat, dec_lat, dev, batch_size=32)

    gate = TokenGateNet(d_src=sender.hidden_size, hidden=256, init_bias=-1.2).to(dev)
    print(f"Training TokenGateNet ({args.gate_steps} steps) on stripped MBPP train...", flush=True)
    gate_train_stats = train_gate_on_stripped(
        gate, recv, train_rows, train_recs, train_lats, steps=args.gate_steps, seed=args.seed
    )

    del train_recs, train_lats
    gc.collect()
    torch.cuda.empty_cache()

    # Precompute test features, latents, gate scores, and English summaries
    uniq_code = list(dict.fromkeys(c for it in test8 for c in it["files"]))
    c_to_idx = {c: i for i, c in enumerate(uniq_code)}
    print(f"\nPrecomputing test features for {len(uniq_code)} unique stripped files...", flush=True)
    test_recs = extract_worker_word_features(sender, uniq_code, lat_mid_layer, max_words=160, batch_size=24)
    test_lats = precompute_latents(test_recs, enc_lat, dec_lat, dev, batch_size=32)
    test_probs = score_gate_probs(gate, test_recs, dev)

    gate05_strs = [select_gate_words(r, p, 0.50, 1) for r, p in zip(test_recs, test_probs)]
    gate25_strs = [select_gate_words(r, p, 0.25, 3) for r, p in zip(test_recs, test_probs)]
    gate05_embs = [text_to_emb(recv, s) for s in gate05_strs]
    gate25_embs = [text_to_emb(recv, s) for s in gate25_strs]
    verb_embs = [text_to_emb(recv, c) for c in uniq_code]

    print("Generating English worker explanations (Eng-48 and Eng-128) for 257 stripped files...", flush=True)
    eng_prompts = [make_eng_summary_prompt(sender, c) for c in uniq_code]
    eng48_txts, eng48_toks = batched_greedy_generate(sender, eng_prompts, max_new_tokens=48, batch_size=32)
    eng128_txts, eng128_toks = batched_greedy_generate(sender, eng_prompts, max_new_tokens=128, batch_size=32)
    eng48_embs = [text_to_emb(recv, s) for s in eng48_txts]
    eng128_embs = [text_to_emb(recv, s) for s in eng128_txts]

    # Qualitative examples
    qual_examples = []
    for idx in range(min(3, len(uniq_code))):
        qual_examples.append({
            "stripped_code": uniq_code[idx][:240],
            "gate_p50_words": gate05_strs[idx],
            "gate_p25_words": gate25_strs[idx],
            "eng48_summary": eng48_txts[idx][:200],
        })

    # Evaluate all methods on MBPP-8 stripped (n=257)
    methods = [
        "nothing",
        "pure_k6_shuffled",
        "learned_gate_p50_tokens_only",
        "learned_gate_p25_tokens_only",
        "pure_k6_neuralese",
        "joint_k6_plus_gate_p50",
        "joint_k6_plus_gate_p25",
        "eng_summary_48",
        "eng_summary_128",
        "verbatim_stripped",
    ]
    hits: Dict[str, List[float]] = {m: [] for m in methods}
    byte_acc: Dict[str, List[int]] = {m: [] for m in methods}
    word_acc: Dict[str, List[float]] = {m: [] for m in methods}

    k6_bytes_per_doc = 6 * 1024 * 2
    rng_shuf = random.Random(args.seed + 999)
    empty_e = torch.zeros((0, recv.hidden_size), dtype=dt, device=dev)

    print("\n=== Evaluating Identifier-Stripped MBPP-8 (n=257) ===", flush=True)
    for it in test8:
        labels = it["labels"]
        suf = mbpp_user_suffix(it["prompt"], labels)
        idxs = [c_to_idx[c] for c in it["files"]]
        ans = it["ans_idx"]
        shuf_idxs = idxs[:]
        rng_shuf.shuffle(shuf_idxs)

        for m in methods:
            segs = []
            for j, idx in enumerate(idxs):
                lbl = f"File {labels[j]}: " if j == 0 else f"\nFile {labels[j]}: "
                lat = test_lats[idx].to(dtype=dt, device=dev)
                if m == "nothing":
                    e = empty_e
                elif m == "pure_k6_shuffled":
                    e = test_lats[shuf_idxs[j]].to(dtype=dt, device=dev)
                elif m == "learned_gate_p50_tokens_only":
                    e = gate05_embs[idx]
                elif m == "learned_gate_p25_tokens_only":
                    e = gate25_embs[idx]
                elif m == "pure_k6_neuralese":
                    e = lat
                elif m == "joint_k6_plus_gate_p50":
                    e = torch.cat([lat, gate05_embs[idx]], dim=0)
                elif m == "joint_k6_plus_gate_p25":
                    e = torch.cat([lat, gate25_embs[idx]], dim=0)
                elif m == "eng_summary_48":
                    e = eng48_embs[idx]
                elif m == "eng_summary_128":
                    e = eng128_embs[idx]
                elif m == "verbatim_stripped":
                    e = verb_embs[idx]
                segs.append((lbl, e))
            pred, _ = score_mc_chat_segments(recv, segs, suf, labels)
            hits[m].append(1.0 if pred == ans else 0.0)

        byte_acc["nothing"].append(0)
        word_acc["nothing"].append(0.0)

        byte_acc["pure_k6_shuffled"].append(8 * k6_bytes_per_doc)
        word_acc["pure_k6_shuffled"].append(0.0)

        byte_acc["learned_gate_p50_tokens_only"].append(sum(len(gate05_strs[i].encode()) for i in idxs))
        word_acc["learned_gate_p50_tokens_only"].append(float(np.mean([len(gate05_strs[i].split()) for i in idxs])))

        byte_acc["learned_gate_p25_tokens_only"].append(sum(len(gate25_strs[i].encode()) for i in idxs))
        word_acc["learned_gate_p25_tokens_only"].append(float(np.mean([len(gate25_strs[i].split()) for i in idxs])))

        byte_acc["pure_k6_neuralese"].append(8 * k6_bytes_per_doc)
        word_acc["pure_k6_neuralese"].append(0.0)

        byte_acc["joint_k6_plus_gate_p50"].append(8 * k6_bytes_per_doc + sum(len(gate05_strs[i].encode()) for i in idxs))
        word_acc["joint_k6_plus_gate_p50"].append(float(np.mean([len(gate05_strs[i].split()) for i in idxs])))

        byte_acc["joint_k6_plus_gate_p25"].append(8 * k6_bytes_per_doc + sum(len(gate25_strs[i].encode()) for i in idxs))
        word_acc["joint_k6_plus_gate_p25"].append(float(np.mean([len(gate25_strs[i].split()) for i in idxs])))

        byte_acc["eng_summary_48"].append(sum(len(eng48_txts[i].encode()) for i in idxs))
        word_acc["eng_summary_48"].append(float(np.mean([eng48_toks[i] for i in idxs])))

        byte_acc["eng_summary_128"].append(sum(len(eng128_txts[i].encode()) for i in idxs))
        word_acc["eng_summary_128"].append(float(np.mean([eng128_toks[i] for i in idxs])))

        byte_acc["verbatim_stripped"].append(sum(len(uniq_code[i].encode()) for i in idxs))
        word_acc["verbatim_stripped"].append(float(np.mean([len(test_recs[i]["w_strs"]) for i in idxs])))

    # End-to-end latency measurement (n=25 for Eng-128 / n=40 for fast methods)
    n_lat = 30
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for it in test8[:n_lat]:
        _r = extract_worker_word_features(sender, it["files"], lat_mid_layer, max_words=160, batch_size=8)
        _l = precompute_latents(_r, enc_lat, dec_lat, dev, batch_size=8)
    torch.cuda.synchronize()
    neur_worker_ms = (time.perf_counter() - t0) * 1000.0 / n_lat

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for it in test8[:12]:
        _ = batched_greedy_generate(sender, [make_eng_summary_prompt(sender, c) for c in it["files"]], 48, batch_size=8)
    torch.cuda.synchronize()
    eng48_worker_ms = (time.perf_counter() - t0) * 1000.0 / 12

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for it in test8[:10]:
        _ = batched_greedy_generate(sender, [make_eng_summary_prompt(sender, c) for c in it["files"]], 128, batch_size=8)
    torch.cuda.synchronize()
    eng128_worker_ms = (time.perf_counter() - t0) * 1000.0 / 10

    lat_ms: Dict[str, float] = {}
    for m in methods:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for it in test8[:n_lat]:
            labels = it["labels"]
            suf = mbpp_user_suffix(it["prompt"], labels)
            idxs = [c_to_idx[c] for c in it["files"]]
            segs = []
            for j, idx in enumerate(idxs):
                lbl = f"File {labels[j]}: " if j == 0 else f"\nFile {labels[j]}: "
                lat = test_lats[idx].to(dtype=dt, device=dev)
                if m == "nothing":
                    e = empty_e
                elif m in ("pure_k6_neuralese", "pure_k6_shuffled"):
                    e = lat
                elif m == "learned_gate_p50_tokens_only":
                    e = gate05_embs[idx]
                elif m == "learned_gate_p25_tokens_only":
                    e = gate25_embs[idx]
                elif m == "joint_k6_plus_gate_p50":
                    e = torch.cat([lat, gate05_embs[idx]], dim=0)
                elif m == "joint_k6_plus_gate_p25":
                    e = torch.cat([lat, gate25_embs[idx]], dim=0)
                elif m == "eng_summary_48":
                    e = eng48_embs[idx]
                elif m == "eng_summary_128":
                    e = eng128_embs[idx]
                elif m == "verbatim_stripped":
                    e = verb_embs[idx]
                segs.append((lbl, e))
            score_mc_chat_segments(recv, segs, suf, labels)
        torch.cuda.synchronize()
        coord_ms = (time.perf_counter() - t0) * 1000.0 / n_lat
        if m in ("nothing", "verbatim_stripped"):
            lat_ms[m] = round(coord_ms, 1)
        elif m == "eng_summary_48":
            lat_ms[m] = round(eng48_worker_ms + coord_ms, 1)
        elif m == "eng_summary_128":
            lat_ms[m] = round(eng128_worker_ms + coord_ms, 1)
        else:
            lat_ms[m] = round(neur_worker_ms + coord_ms, 1)

    summary = {}
    for m in methods:
        mean, lo, hi = bootstrap_ci(hits[m], seed=args.seed)
        summary[m] = {
            "acc_pct": round(100.0 * mean, 2),
            "ci95": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
            "avg_units_per_doc": round(float(np.mean(word_acc[m])), 2),
            "avg_bytes": round(float(np.mean(byte_acc[m])), 1),
            "e2e_ms": lat_ms[m],
        }
        print(
            f"  [Stripped MBPP-8] {m:30s} | acc={summary[m]['acc_pct']:5.2f}% {summary[m]['ci95']} | "
            f"units={summary[m]['avg_units_per_doc']:5.1f} | {summary[m]['e2e_ms']:6.1f} ms | "
            f"{summary[m]['avg_bytes']:.0f} B",
            flush=True,
        )

    diffs = {
        "pure_k6_vs_gate_p50_tokens_only": [
            round(100.0 * x, 2)
            for x in paired_bootstrap_diff(hits["pure_k6_neuralese"], hits["learned_gate_p50_tokens_only"], seed=args.seed)
        ],
        "pure_k6_vs_gate_p25_tokens_only": [
            round(100.0 * x, 2)
            for x in paired_bootstrap_diff(hits["pure_k6_neuralese"], hits["learned_gate_p25_tokens_only"], seed=args.seed)
        ],
        "joint_k6_gate_p25_vs_gate_p25_tokens_only": [
            round(100.0 * x, 2)
            for x in paired_bootstrap_diff(hits["joint_k6_plus_gate_p25"], hits["learned_gate_p25_tokens_only"], seed=args.seed)
        ],
        "pure_k6_vs_eng48": [
            round(100.0 * x, 2)
            for x in paired_bootstrap_diff(hits["pure_k6_neuralese"], hits["eng_summary_48"], seed=args.seed)
        ],
        "pure_k6_vs_eng128": [
            round(100.0 * x, 2)
            for x in paired_bootstrap_diff(hits["pure_k6_neuralese"], hits["eng_summary_128"], seed=args.seed)
        ],
        "joint_k6_gate_p25_vs_eng128": [
            round(100.0 * x, 2)
            for x in paired_bootstrap_diff(hits["joint_k6_plus_gate_p25"], hits["eng_summary_128"], seed=args.seed)
        ],
    }
    print("\nPaired Bootstrap 95% CIs:", json.dumps(diffs, indent=2), flush=True)

    out = {
        "config": vars(args),
        "neur_train_stats": neur_train_stats,
        "gate_train_stats": gate_train_stats,
        "strip_examples": strip_examples,
        "qualitative_examples": qual_examples,
        "methods": summary,
        "paired_diffs_pct": diffs,
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved stripped MBPP-8 results to {args.out_json} in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
