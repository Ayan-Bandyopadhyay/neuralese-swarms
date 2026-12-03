"""Matched Uncapped English-128 baseline for all 3 worker families + Mixed 4-Family Swarm."""

from __future__ import annotations

import gc
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_mbpp_hotpot_swarm import prepare_mbpp_splits
from scripts.run_mbpp_stripped_swarm import make_eng_summary_prompt, strip_identifiers
from src.eval_utils import batched_greedy_generate, bootstrap_ci
from src.models import LLMWrapper


def main():
    _, _, raw_test8 = prepare_mbpp_splits(seed=42)
    str_test8 = [
        {"files": [strip_identifiers(c) for c in it["files"]], "prompt": it["prompt"], "ans_idx": it["ans_idx"]}
        for it in raw_test8
    ]
    uniq_std = list(dict.fromkeys(c for it in raw_test8 for c in it["files"]))
    uniq_str = list(dict.fromkeys(c for it in str_test8 for c in it["files"]))

    fam_caps = {"std": {}, "str": {}}
    avg_toks = {"std": {}, "str": {}}
    for fam_key, model_id in [
        ("smollm", "smollm"),
        ("tinyllama", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
        ("olmo2", "allenai/OLMo-2-0425-1B-Instruct"),
    ]:
        t0 = time.time()
        w = LLMWrapper(model_id)
        p_std = [make_eng_summary_prompt(w, c) for c in uniq_std]
        p_str = [make_eng_summary_prompt(w, c) for c in uniq_str]
        e_std, t_std = batched_greedy_generate(w, p_std, max_new_tokens=128, batch_size=32)
        e_str, t_str = batched_greedy_generate(w, p_str, max_new_tokens=128, batch_size=32)
        fam_caps["std"][fam_key] = {c: t for c, t in zip(uniq_std, e_std)}
        fam_caps["str"][fam_key] = {c: t for c, t in zip(uniq_str, e_str)}
        avg_toks["std"][fam_key] = round(float(np.mean(t_std)), 1)
        avg_toks["str"][fam_key] = round(float(np.mean(t_str)), 1)
        print(
            f"[Eng-128 Gen] {fam_key} done in {time.time()-t0:.1f}s "
            f"(avg tok std={avg_toks['std'][fam_key]}, str={avg_toks['str'][fam_key]})",
            flush=True,
        )
        del w
        gc.collect()
        torch.cuda.empty_cache()

    recv = LLMWrapper("qwen")
    dev = recv.device
    pad_id = recv.tokenizer.pad_token_id if recv.tokenizer.pad_token_id is not None else recv.tokenizer.eos_token_id
    het_assign = ["smollm", "tinyllama", "olmo2", "smollm", "tinyllama", "olmo2", "smollm", "tinyllama"]

    @torch.inference_mode()
    def score_eng_modes_batched(test8, caps_dict):
        modes = ["smollm_eng128", "tinyllama_eng128", "olmo2_eng128", "het_3family_eng128"]
        hits = {m: [] for m in modes}
        for it in test8:
            cont_ids = recv.tokenizer.encode("\nTask description: " + it["prompt"], add_special_tokens=False)[:48]
            for m in modes:
                seqs, p_lens = [], []
                for j, c in enumerate(it["files"]):
                    fk = het_assign[j] if m == "het_3family_eng128" else m.split("_")[0]
                    ctx_ids = recv.tokenizer.encode("Summary:\n" + caps_dict[fk][c], add_special_tokens=False)[:220]
                    p_lens.append(len(ctx_ids))
                    seqs.append(ctx_ids + cont_ids)
                max_l = max(len(s) for s in seqs)
                inp = torch.full((8, max_l), pad_id, dtype=torch.long, device=dev)
                mask = torch.zeros((8, max_l), dtype=torch.long, device=dev)
                for j, s in enumerate(seqs):
                    inp[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    mask[j, : len(s)] = 1
                out = recv.model(input_ids=inp, attention_mask=mask, use_cache=False)
                nlls = []
                for j, p in enumerate(p_lens):
                    lg = out.logits[j, p + 3 : p + len(cont_ids) - 1, :].float()
                    tgt = inp[j, p + 4 : p + len(cont_ids)]
                    nlls.append(float(F.cross_entropy(lg, tgt).item()))
                pred = int(min(range(8), key=lambda k: nlls[k]))
                hits[m].append(1.0 if pred == it["ans_idx"] else 0.0)
        out = {}
        for m in modes:
            mean, lo, hi = bootstrap_ci(hits[m], seed=42)
            out[m] = {"acc_pct": round(100 * mean, 2), "ci95": [round(100 * lo, 2), round(100 * hi, 2)]}
        return out

    res = {
        "avg_generated_tokens": avg_toks,
        "mbpp8_standard": score_eng_modes_batched(raw_test8, fam_caps["std"]),
        "mbpp8_stripped": score_eng_modes_batched(str_test8, fam_caps["str"]),
    }
    print("=== MIXED 4-FAMILY ENGLISH-128 RESULTS ===", json.dumps(res, indent=2), flush=True)
    os.makedirs("results", exist_ok=True)
    with open("results/het_3family_english128.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
