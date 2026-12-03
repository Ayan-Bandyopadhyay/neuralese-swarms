# Neuralese Swarms: Hybrid Neuralese vs. Pure Vector Neuralese vs. English

An empirical study comparing **three inter-agent communication protocols** across heterogeneous, **100% frozen** LLM swarms (`SmolLM2-1.7B`, `TinyLlama-1.1B`, `OLMo-2-1B`, and `Qwen2.5-1.5B`) on two public multi-agent benchmarks:

1. **MBPP Multi-File Code Localization** (`google-research-datasets/mbpp`, `sanitized` full test split, `n=257` — `4` and `8` parallel file-reader agents → `Qwen2.5-1.5B` coordinator)
2. **HotpotQA Multi-Document Open-Ended QA** (`hotpotqa/hotpot_qa`, `distractor` validation split, `n=200` — `4` and `10` parallel Wikipedia reader agents → `Qwen2.5-1.5B` coordinator)

---

## Protocols Compared

All LLM backbones remain **100% frozen** (zero LoRA / weight updates). Only lightweight Perceiver Hub adapters (`K=6`, `d_hub=1024`) and a WikiText-103 `E0` bridge are fitted.

- **Pure Vector Neuralese (`Hybrid_Frozen`):** `0` text tokens sent. Each worker runs **1 single prefill pass**, compressing its file/article into `K=6` shared Perceiver latent vectors plus `E0`-projected salient token vectors mapped through a WikiText-103 `1024-d` hub.
- **Hybrid Neuralese (`K6+LiteralSelWords` & `Adaptive Var-Rate`):** `0` autoregressive decoding. Each worker runs **1 prefill pass**, emitting `K=6` shared latent vectors plus top-`M` **surprise-picked words** (`-log P(token)` from the same prefill pass). In the **Adaptive Variable-Rate** variant, a fast single-pass Neuralese scan ranks all `M` agents, mutes irrelevant distractors (`0` tokens), and grants rich `K=6 + 24–28` word packets only to the Top-3 agents.
- **English Swarms (`Eng-16 / 40 / 48 / 80 / 128`):** Each worker autoregressively generates concise or uncapped summaries (`<= 16` to `<= 128` tokens/worker) before forwarding to the coordinator.
- **Controls:** `Verbatim` (raw full files/articles), `Nothing` (0-doc floor), `SelWords-Only` (surprise-picked words *without* `K=6` latents), `Shuffled` (wrong problem's packets), and `RandomRot_E0` (random orthogonal rotation of `E0` geometry).

---

## Key Results

### 1. MBPP Multi-File Code Localization (`n=257`, `Qwen2.5-1.5B` Coordinator)

#### A. Raw-Prompt Multi-Family Swarm ([`results/mbpp_hotpot_hybrid_swarm.json`](results/mbpp_hotpot_hybrid_swarm.json))

| Method | `MBPP-4` (4 files, chance `25%`) | `MBPP-4` Latency (med) | `MBPP-8` (8 files, chance `12.5%`) | `MBPP-8` Latency (med) |
|---|---:|---:|---:|---:|
| `Nothing` | `23.0%` | — | `10.5%` | — |
| `Eng-16` (`16.0` tok/worker) | `70.8%` | `556.4 ms` | `62.6%` | `570.8 ms` |
| `Eng-40` (`36.0` tok/worker) | `79.0%` | `1,323.4 ms` | `72.8%` | `1,353.2 ms` |
| `Eng-80` (`44.6` tok/worker, uncapped) | `84.0%` | `1,962.6 ms` | `77.0%` | `2,634.9 ms` |
| `Verbatim` (full raw Python code) | `87.5%` | `41.5 ms` | `74.7%` | `94.1 ms` |
| **Pure Vector Neuralese** (`SmolLM2 -> Qwen`) | `80.5%` | `268.5 ms` | `61.9%` | `418.3 ms` |
| **Pure Vector Neuralese** (`4-Family Het -> Qwen`) | `77.4%` | — | `57.6%` | — |
| **Hybrid `K6+LiteralSelWords`** (`SmolLM2 -> Qwen`) | **`94.6%`** | **`269.1 ms`** (`7.3×` vs `Eng-80`) | **`86.4%`** | **`415.8 ms`** (`6.3×` vs `Eng-80`) |
| **Hybrid `K6+LiteralSelWords`** (`4-Family Het -> Qwen`) | **`95.7%`** | — | **`86.0%`** | — |
| Controls (`Shuffled` / `RandomRot_E0`) | `23.7–28.4%` | — | `11.7–14.0%` | — |

#### B. Chat-Templated `MBPP-8` + Adaptive Routing & `SelWords-Only` Control ([`results/fast_adaptive_neuralese_showdown.json`](results/fast_adaptive_neuralese_showdown.json))

| Method (`SmolLM2 -> Qwen2.5`, `n=257`) | Accuracy `[95% CI]` | Parallel Latency (med) |
|---|---:|---:|
| **`adaptive_var_k6_lit`** *(0 decoding: Top-3 `K6+24w`, 5 muted)* | **`80.9%`** `[75.9%, 85.6%]` | **`171.7 ms`** (`23.8×` vs `Eng-128`, `9.2×` vs `Eng-48`) |
| `eng_sum_48` (`47.5` avg tok/worker) | `79.4%` `[74.3%, 84.4%]` | `1,580.7 ms` |
| `verbatim` (all 8 raw files) | `79.4%` `[74.3%, 84.0%]` | `107.6 ms` |
| `eng_sum_128` (`81.0` avg tok/worker) | `75.9%` `[70.8%, 80.9%]` | `4,084.1 ms` |
| **`fixed_k6_lit`** (`K=6 + 10` surprise words) | **`75.1%`** `[69.6%, 80.2%]` | **`108.0 ms`** (`37.8×` vs `Eng-128`) |
| `selwords_only_10` *(control: no `K=6` latents)* | `69.3%` `[63.8%, 74.7%]` | — |
| `fixed_hybrid` *(100% vector-only)* | `45.5%` `[39.7%, 51.4%]` | `122.1 ms` |

- `fixed_k6_lit` beats `selwords_only_10` by **`+5.8 pts`** (paired 95% CI `[+0.4, +11.3]`).
- `adaptive_var_k6_lit` beats `eng_sum_128` by **`+5.1 pts`** (`[-1.6, +11.3]`) at **`23.8×` lower latency**.

---

### 2. HotpotQA-10Doc Open-Ended Multi-Hop QA (`n=200`, 10 Wikipedia Agents → `Qwen2.5-1.5B`)

From [`results/fast_adaptive_neuralese_showdown.json`](results/fast_adaptive_neuralese_showdown.json) (chat-templated `Qwen2.5` coordinator):

| Method | Open F1 `[95% CI]` | EM | Parallel Latency (med) |
|---|---:|---:|---:|
| `verbatim` (all 10 full Wikipedia articles) | `51.9%` `[45.5%, 57.9%]` | `40.0%` | `174.9 ms` |
| `eng_sum_128` (`95.2` avg tok/worker) | **`44.3%`** `[38.2%, 50.7%]` | `32.5%` | ~`4,000 ms` |
| `eng_sum_48` (`47.2` avg tok/worker) | `37.3%` `[31.1%, 43.6%]` | `27.0%` | `1,678.4 ms` |
| **`adaptive_var_k6_lit`** *(0 decoding: Top-3 `K6+28w`, 7 muted)* | **`37.0%`** `[31.0%, 43.0%]` | `25.0%` | **`291.7 ms`** (`5.8×` vs `Eng-48`) |
| `fixed_k6_lit` (all 10 `K6+8w`) | `23.3%` `[18.4%, 28.5%]` | `13.5%` | `243.0 ms` |
| `selwords_only_8` *(control: no `K=6` latents)* | `21.5%` `[16.4%, 26.8%]` | `13.5%` | — |
| `fixed_hybrid` *(100% vector-only)* | `15.5%` `[11.4%, 20.0%]` | `8.0%` | — |
| `nothing` (0 docs) | `12.7%` `[8.7%, 16.9%]` | `7.0%` | — |

- Muting 7 distractor articles with single-pass Neuralese routing (`adaptive_var_k6_lit`) lifts F1 by **`+13.7 pts`** (`[+7.7, +20.1]`) over `fixed_k6_lit` and **matches `eng_sum_48` (`37.3%`) at `5.8×` lower latency (`291.7 ms` vs `1,678.4 ms`)**, while still trailing uncapped `eng_sum_128` (`44.3%`) and `verbatim` (`51.9%`).

---

## Honest Takeaways & Caveats

1. **Pure Vector Neuralese (`Hybrid_Frozen`, 0 text) does NOT beat generous English:** On both `MBPP-8` (`45.5–61.9%` vs `75.9–79.4%`) and `HotpotQA-10Doc` (`9.3–15.5%` vs `40.6–44.3%`), frozen-LLM vector-only projection loses to multi-sentence English summaries.
2. **Hybrid Neuralese (`K6+LiteralSelWords` / `adaptive_var_k6_lit`) wins on `MBPP` (`6–24×` faster), ties `Eng-48` on `HotpotQA-10Doc` (`5.8×` faster), and loses to `Eng-128` on `HotpotQA-10Doc`:** Single-pass latent gist + surprise-picked tokens excel at multi-file routing/localization where boilerplate pruning helps, whereas free-form multi-hop QA still benefits from generative English prose.
3. **Latency vs. Wire Bandwidth:** Zero-decoding Neuralese trades **wire payload size** (`~99–161 KB` fp16 across 8–10 agents including Round-1 routing vectors) for **GPU inference speed** (`~108–292 ms` vs `1,581–4,084 ms` for `1.5–3.2 KB` of generated English) — suited for fast intra-cluster interconnects (NVLink/RDMA), not constrained WAN links.
4. **Verbatim Ceiling:** When all raw source files/articles fit inside the coordinator’s context window without privacy or length constraints, raw `Verbatim` forwarding (`108–175 ms`) remains a strong baseline (`79.4%` MBPP-8, `51.9%` HotpotQA-10Doc).

---

## Repository Structure

```text
├── src/
│   ├── models.py          # Frozen HF model wrapper (Qwen2.5, SmolLM2, TinyLlama, OLMo-2)
│   ├── hub.py             # Universal Perceiver HubEncoder, HubDecoder, zero-shot alignment
│   ├── e0_bridge.py       # Shared WikiText-103 E0 PCA + Ridge-MLP geometric bridge
│   └── eval_utils.py      # WikiText loader, batched greedy generation, F1/EM, bootstrap CIs
├── scripts/
│   ├── run_mbpp_hotpot_swarm.py   # Trains Hub + evaluates MBPP-4/8 & HotpotQA-4/10 (4 families)
│   └── run_adaptive_showdown.py   # Evaluates Adaptive Var-Rate & Two-Speed Routing vs Eng-128
└── results/
    ├── mbpp_hotpot_hybrid_swarm.json
    └── fast_adaptive_neuralese_showdown.json
```

## Quick Reproduction (1× A100 40GB)

```bash
pip install -r requirements.txt

# 1. Train frozen-LLM Universal Hub + evaluate MBPP-4/8 and HotpotQA-4/10 across 4 families
python3 scripts/run_mbpp_hotpot_swarm.py --k-latents 6 --d-hub 1024 --n-wiki 600 --n-hotpot-eval 200

# 2. Run fast Adaptive Var-Rate & Two-Speed Routing showdown vs Eng-48 / Eng-128
python3 scripts/run_adaptive_showdown.py --ckpt-path checkpoints/mbpp_hp_stage.pt
```
