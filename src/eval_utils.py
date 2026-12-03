"""Shared evaluation utilities: WikiText loader, batched generation, F1/EM, and bootstrap CIs."""

from __future__ import annotations

import collections
import random
import re
import string
from typing import List, Tuple

import numpy as np
import torch
from datasets import load_dataset

from src.models import LLMWrapper

WORD_PATTERN = re.compile(r"[A-Za-z0-9']+|[.,!?;:]")


def load_wiki_paragraphs(n_paragraphs: int = 600, max_words: int = 70, seed: int = 42) -> List[str]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:15000]")
    paras: List[str] = []
    for row in ds:
        text = row["text"].strip()
        if not text or text.startswith("=") or len(text) < 120:
            continue
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        text = re.sub(r"\s+", " ", text)
        if not all(32 <= ord(c) < 127 for c in text):
            continue
        words = list(WORD_PATTERN.finditer(text))
        if len(words) < 20:
            continue
        if len(words) > max_words:
            text = text[: words[max_words - 1].end()]
        paras.append(text)
        if len(paras) >= n_paragraphs * 2:
            break
    rng = random.Random(seed)
    rng.shuffle(paras)
    return paras[:n_paragraphs]


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, golds: List[str]) -> Tuple[float, float]:
    p_norm = normalize_answer(pred)
    p_toks = p_norm.split()
    best_f1, best_em = 0.0, 0.0
    for g in golds:
        g_norm = normalize_answer(g)
        if p_norm == g_norm:
            best_em = 1.0
        g_toks = g_norm.split()
        if not p_toks and not g_toks:
            best_f1 = max(best_f1, 1.0)
            continue
        if not p_toks or not g_toks:
            continue
        common = collections.Counter(p_toks) & collections.Counter(g_toks)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        prec, rec = num_same / len(p_toks), num_same / len(g_toks)
        best_f1 = max(best_f1, 2 * prec * rec / (prec + rec))
    return best_f1, best_em


@torch.inference_mode()
def batched_greedy_generate(
    wrapper: LLMWrapper, prompts: List[str], max_new_tokens: int, batch_size: int = 32
) -> Tuple[List[str], List[int]]:
    orig_side = wrapper.tokenizer.padding_side
    wrapper.tokenizer.padding_side = "left"
    if wrapper.tokenizer.pad_token_id is None:
        wrapper.tokenizer.pad_token_id = wrapper.tokenizer.eos_token_id
    eos_id = wrapper.tokenizer.eos_token_id
    texts, n_toks = [], []
    try:
        for s in range(0, len(prompts), batch_size):
            chunk = prompts[s : s + batch_size]
            enc = wrapper.tokenizer(chunk, return_tensors="pt", padding=True).to(wrapper.device)
            p_len = enc["input_ids"].shape[1]
            out = wrapper.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=wrapper.tokenizer.pad_token_id,
            )
            for i in range(len(chunk)):
                new_ids = out[i, p_len:]
                if eos_id is not None:
                    eos_pos = (new_ids == eos_id).nonzero(as_tuple=False)
                    if len(eos_pos) > 0:
                        new_ids = new_ids[: int(eos_pos[0].item()) + 1]
                txt = wrapper.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                texts.append(" ".join(txt.split()))
                n_toks.append(int(new_ids.shape[0]))
    finally:
        wrapper.tokenizer.padding_side = orig_side
    return texts, n_toks


def bootstrap_ci(values: List[float] | List[int], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def paired_bootstrap_diff(
    flags_a: List[float] | List[int], flags_b: List[float] | List[int], n_boot: int = 2000, seed: int = 42
) -> Tuple[float, float, float]:
    diff = np.asarray(flags_a, dtype=np.float64) - np.asarray(flags_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)
