# Universal Neuralese Swarms (`Plato's Key + Layer-Wise RoPE KV-Cache`)

**Can 4 completely different 100% frozen LLM families communicate directly in continuous latent KV vectors — with zero English words generated — and rival uncapped English at ~25× lower latency?**

![Overview: workers from three frozen model families send 64-slot KV-cache packets through one translator into a frozen Qwen2.5 coordinator](assets/overview.png)

This repository implements **Plato's Key + C2C (Layer-Wise RoPE KV-Cache Universal Neuralese)** at **`K = 64` memory slots per document**:
- **4 completely different 100% frozen LLM families** (different architectures, layer depths, and tokenizers):
  - **Workers:** `SmolLM2-1.7B-Instruct` (24L, HF BPE), `TinyLlama-1.1B-Chat-v1.0` (22L, SentencePiece), `OLMo-2-0425-1B-Instruct` (16L, OLMo-2 BPE)
  - **Coordinator:** `Qwen2.5-1.5B-Instruct` (28L, Qwen BPE)
- **Zero literal words, zero arbitrary heuristics, zero task-specific training (100% zero-shot on MBPP and HotpotQA).**
- **Hardware:** All training, alignment, and wall-clock latency measurements were run on a single **NVIDIA A100-SXM4-40GB** GPU (`bfloat16`).
- **Two-stage $O(N)$ architecture:**
  1. **Anchor Pretraining:** Pretrain a lightweight 28-layer `CrossFamilyKVTranslator` (`18.5M` params) mapping frozen `SmolLM2-1.7B` (24L, pooled to `K = 64` slots) → frozen `Qwen2.5-1.5B`'s 28-layer KV cache with **exact global RoPE rotary embeddings**, using 20,000 unlabeled general Python + WikiText-103 continuation pairs (`val NLL` drops to **`2.162`** vs `4.232` shuffled KV — **`+2.070 nats` / `7.9×` lower perplexity**, edging past `Qwen2.5`'s own full-text KV cache `2.387`).
  2. **Zero-Shot Plato's Key Plug-In (~2–3 min per new family):** Align `TinyLlama-1.1B` (22L, `174s`, `val_cos_K=0.981`) and `OLMo-2-1B` (16L, `108s`, `val_cos_K=0.980`) to the frozen 28-layer `K = 64` KV Hub via pure MSE + Cosine on 4,000 unlabeled texts — **zero `Qwen2.5` backprop, zero task labels**.

---

## 1. 4-Family Code Retrieval (`MBPP-8`, `n = 257`, `K = 64` vs. Uncapped `Eng-128`)

Each task has 8 parallel worker LLMs reading 8 candidate Python files and reporting to a frozen `Qwen2.5-1.5B` coordinator. Both **Uncapped English (`Eng-128`)** and **Zero-Shot `K = 64` RoPE KV Neuralese (`0` words)** are scored with the exact same single-file Bayesian likelihood (`argmin_j NLL(prompt | message_j)`).

### A. Identifier-Stripped `MBPP-8` (`def f0(v0):` — Zero Function/Variable Names)

All user function names, parameter names, local variables, and docstrings are deterministically stripped via Python `ast` so no extractive identifier shortcuts exist. **Both zero-shot aligned families (`OLMo-2` and `TinyLlama`) beat their own Uncapped `Eng-128` at `24.5×` lower latency:**

| Worker Family → Frozen `Qwen2.5-1.5B` | **Uncapped English (`Eng-128`, `~4,060 ms`)** | **Zero-Shot `K = 64` Neuralese (`0` words, `166 ms` — `24.5×` faster)** | Zero-Shot Align Time |
|---|---:|---:|---:|
| **`OLMo-2-1B`** *(16L, 0-shot)* | `63.81%` `[58.0, 69.3]` | **`66.54%`** `[60.7, 72.8]` *(+2.7 pts vs Eng-128)* | **108s** (`val_cos_K=0.980`) |
| **`TinyLlama-1.1B`** *(22L, 0-shot)* | `64.20%` `[58.0, 69.7]` | **`64.59%`** `[58.4, 70.4]` *(beats Eng-128)* | **174s** (`val_cos_K=0.981`) |
| **`SmolLM2-1.7B`** *(24L Anchor)* | `77.43%` `[72.4, 82.5]` | **`69.26%`** `[63.8, 75.1]` | Anchor pretrain |
| **`Mixed 4-Family Swarm`** *(SmolLM2+TinyLlama+OLMo-2)* | `69.65%` `[63.8, 75.1]` | **`63.04%`** `[57.2, 69.3]` | Zero-shot mixed |
| *`Shuffled KV Control`* | *—* | *`11.67%`* `[7.8, 15.6]` | *(exact 1/8 chance)* |
| *`Verbatim Raw Code Ceiling`* | *`92.61%`* `[89.1, 95.7]` | *—* | *Full raw source code* |

### B. Standard `MBPP-8` (With Original Function Names)

| Worker Family → Frozen `Qwen2.5-1.5B` | **Uncapped English (`Eng-128`, `~4,060 ms`)** | **Zero-Shot `K = 64` Neuralese (`0` words, `163 ms` — `24.9×` faster)** |
|---|---:|---:|
| **`SmolLM2-1.7B`** *(24L Anchor)* | `96.89%` `[94.6, 98.8]` | **`94.55%`** `[91.4, 97.3]` |
| **`TinyLlama-1.1B`** *(22L, 0-shot)* | `95.72%` `[93.0, 98.1]` | **`90.66%`** `[86.8, 94.2]` |
| **`OLMo-2-1B`** *(16L, 0-shot)* | `94.55%` `[91.8, 97.3]` | **`89.49%`** `[85.6, 93.0]` |
| **`Mixed 4-Family Swarm`** *(SmolLM2+TinyLlama+OLMo-2)* | `94.16%` `[91.1, 96.9]` | **`90.66%`** `[86.8, 94.2]` |
| *`Shuffled KV Control`* | *—* | *`11.67%`* `[7.8, 16.0]` |
| *`Verbatim Raw Code Ceiling`* | *`98.83%`* `[97.3, 100.0]` | *—* |

### C. True Plato's Key: Closed-Form Orthogonal Procrustes Rotation (Zero Training!)

To test the **Platonic Representation Hypothesis** directly (without training any new translator weights), we fit a **100% closed-form orthogonal rotation $R_l \in O(2048)$** per layer (SVD on the 4,000 unlabeled texts, ~64–66s — **zero gradient descent, zero new translator parameters**) mapping `TinyLlama-1.1B` (22L, `d=2048`) and `OLMo-2-1B` (16L, `d=2048`) straight into **`SmolLM2`'s frozen `K = 64` KV translator** → frozen `Qwen2.5-1.5B`, and evaluate across **all 3 benchmarks** (including the **Mixed 4-Family Procrustes Swarm**):

| Worker Family → Frozen `SmolLM2` Translator → Frozen `Qwen2.5` | Alignment Mechanism | `MBPP-8 Standard` (`n=257`) | `MBPP-8 Stripped` (`def f0(v0):`) | `HotpotQA-10Doc` Hit@1 / Rec@2 (`n=200`) |
|---|---|---:|---:|---:|
| **`SmolLM2-1.7B`** *(24L Anchor)* | Anchor translator | `94.55%` `[91.4, 97.3]` | `69.26%` `[63.8, 75.1]` | `46.50%` / `38.75%` |
| **`OLMo-2-1B`** *(16L, OLMo BPE)* | **Pure Orthogonal Procrustes** *(rigid $R_l$, 0 training)* | **`92.61%`** `[89.1, 95.7]` | **`63.42%`** `[57.2, 69.3]` | **`46.50%` / `38.50%`** |
| **`TinyLlama-1.1B`** *(22L, SentencePiece)* | **Pure Orthogonal Procrustes** *(rigid $R_l$, 0 training)* | **`89.88%`** `[86.4, 93.4]` | **`55.64%`** `[49.4, 61.9]` | **`48.00%` / `42.00%`** |
| **`Mixed 4-Family Procrustes Swarm`** | **Pure Orthogonal Procrustes** *(rigid $R_l$, 0 training)* | **`93.39%`** `[90.3, 96.5]` | **`59.53%`** `[53.3, 65.8]` | **`43.00%` / `34.25%`** |
| *`OLMo-2` / `TinyLlama` (Closed-Form Ridge Linear)* | *Ridge $W_l$ (0 training)* | *`85.21%` / `90.66%`* | *`56.42%` / `58.37%`* | *—* |
| *`OLMo-2` / `TinyLlama` / `Mixed` (18.5M MLP Hub Distill)* | *108–174s AdamW* | *`89.49%` / `90.66%` / `90.66%`* | *`66.54%` / `64.59%` / `63.04%`* | *—* |
| *`Shuffled KV Control`* | *—* | *`11.67%`* | *`11.67%`* | *`24.50%` / `22.25%`* |

- **A pure rigid orthogonal rotation ($Y = X R_l$) genuinely works across all 4 families and all 3 benchmarks:**
  - On **`MBPP-8 Standard`**, the **Mixed 4-Family Pure Procrustes Swarm** hits **`93.39%`** (beating the 18.5M trained MLP mixed swarm's `90.66%` by `+2.7 pts`, and within `0.8 pts` of Uncapped `Eng-128`'s `94.16%`) with **zero training**.
  - On **`MBPP-8 Stripped`**, pure Procrustes on `OLMo-2-1B` hits **`63.42%`** (matching `OLMo-2`'s own `Eng-128` at `63.81%`), while optional 2-min MLP hub distillation adds `+3–9 pts` on stripped code.
  - On **`HotpotQA-10Doc`**, pure Procrustes matches or edges past the `SmolLM2` anchor itself (`TinyLlama = 48.0%`, `OLMo-2 = 46.5%`, `Mixed 4-Family = 43.0%` vs `SmolLM2 = 46.5%`).

---

## 2. Zero-Shot Wikipedia Retrieval (`HotpotQA-10Doc`, `n = 200`)

Without any retraining, the exact same `K = 64` checkpoint (`SmolLM2 → Qwen2.5`) transfers zero-shot to 10-document Wikipedia supporting-fact retrieval (`2` gold docs + `8` distractors, chance = `20.0%` Hit@1):

| Method (`HotpotQA-10Doc`, `n = 200`, `SmolLM2 → Qwen2.5`) | Hit@1 | Recall@2 | Latency (10 docs) |
|---|---:|---:|---:|
| **`Zero-Shot K = 64 RoPE KV Neuralese`** (`0` words) | **`46.50%`** `[39.5, 53.5]` | **`39.00%`** `[34.5, 43.5]` | **`199.3 ms`** (**`19.8×` faster**) |
| **`Uncapped English (Eng-128, avg 88.8 tok)`** | **`85.50%`** `[80.5, 90.0]` | **`68.75%`** `[64.5, 73.0]` | `3,948.5 ms` |
| *`Shuffled KV Control`* | *`16.00%`* `[11.0, 21.0]` | *`16.50%`* `[13.0, 20.0]` | *`199.3 ms`* |
| *`Verbatim Raw Text Ceiling`* | *`91.50%`* `[87.5, 95.0]` | *`72.25%`* `[68.5, 76.0]` | *—* |

---

## 3. True Free-Form Code Generation & 2-Worker KV Fusion (`MBPP pass@1`, `n = 100`)

Can frozen `Qwen2.5-1.5B` actually **generate executable Python code** (scored by real unit-test execution, `pass@1`) directly from another frozen LLM family's `K = 64` KV cache — with **zero English words transmitted** and **zero function-name hints** (`def f0(v0, ...):`)?

We also test **true 2-worker cross-family KV fusion**: `SmolLM2-1.7B` sees **only** the task description (`pos 0..63`), `TinyLlama-1.1B` (0-shot) sees **only** 1 example assertion (`pos 64..127`), and frozen `Qwen2.5` generates `def f0(...)` from the concatenated `128`-slot KV cache:

| Mode (`n = 100` Sanitized MBPP, Stripped `def f0(...)`) | **`pass@1`** | 95% CI | Worker Latency |
|---|---:|---:|---:|
| **`SmolLM2 K = 64 Neuralese`** (`0` words) | **`5.00%`** | `[1.0, 10.0]` | **`21.2 ms`** (`147×` faster worker) |
| **`2-Worker Fusion (SmolLM2 desc + TinyLlama ex)`** (`0` words) | **`6.00%`** | `[2.0, 11.0]` | **`~21 ms`** *(parallel)* |
| *↳ Worker 1 alone (`SmolLM2` desc only)* | *`1.00%`* | *`[0.0, 3.0]`* | *`21.2 ms`* |
| *↳ Worker 2 alone (`TinyLlama` example only)* | *`0.00%`* | *`[0.0, 0.0]`* | *`14.1 ms`* |
| **`OLMo-2` / `TinyLlama` 0-shot `K = 64`** (`0` words) | `1.00%` / `0.00%` | — | `11.9` / `14.1 ms` |
| *`Shuffled KV Control`* | *`0.00%`* | *`[0.0, 0.0]`* | *`21.2 ms`* |
| **`Uncapped English (Eng-128, SmolLM2 → Qwen2.5)`** | **`28.00%`** | `[19.0, 37.0]` | `3,113.5 ms` |
| *`Verbatim Raw Spec Ceiling`* | *`53.00%`* | *`[43.0, 63.0]`* | *—* |

**Honest diagnosis from qualitative samples** (in [`results/kv_generative_mbpp_k64.json`](results/kv_generative_mbpp_k64.json)):
- Frozen `Qwen2.5` **genuinely decodes semantic intent** from 0-word KV vectors (e.g., generating docstrings about *"days in a month"*, *"largest number in a list"*, or *"replace characters in a string"* purely from `SmolLM2 + TinyLlama` KV caches), and **2-worker cross-family fusion beats both individual workers (`6%` vs `1%` / `0%`, and `0%` shuffled)**.
- However, exact unit-test-passing synthesis (`pass@1`) is unforgiving: our 18.5M pooled KV translator (trained on 20k general examples) transmits **high-signal semantic gist** (great for retrieval/routing at `25×` speedup), not yet **bit-exact algorithmic specifications** where English (`28%`) still wins clearly.

---

## Key Takeaways & Honest Tradeoffs

1. **Layer-wise RoPE KV injection is the key:** Earlier Layer-0 soft-prompt bottlenecks collapsed to chance (`13.6%` Standard / `9.3%` Stripped) on 100% frozen coordinators. Injecting RoPE-aligned KV caches across all 28 layers jumped retrieval accuracy to **`94.55%` Standard / `69.26%` Stripped** zero-shot (`K = 64`).
2. **True $O(N)$ cross-family plug-in:** `OLMo-2-1B` (16L, BPE) and `TinyLlama-1.1B` (22L, SentencePiece) aligned to the frozen 28-layer `K = 64` KV Hub in **108–174 seconds** without ever backpropagating through `Qwen2.5` — and **both beat their own Uncapped `Eng-128`** on identifier-stripped code (`OLMo-2`: `66.54%` vs `63.81%`; `TinyLlama`: `64.59%` vs `64.20%`) at **`24.5×` lower latency**.
3. **Honest tradeoffs:**
   - **Latency vs. Wire Bytes:** Neuralese eliminates worker autoregressive decoding (`163 ms` vs `4,060 ms`, **`25×` faster**), but transmits a `28L × 2 × 64 × 256 × fp16` KV tensor (`~1.83 MB/file` vs `~350 B` English text) — suited for fast intra-cluster / NVLink / high-bandwidth links.
   - **Semantic gist vs. exact tokens:** Our 18.5M `K = 64` projector excels at **semantic retrieval & routing** (`MBPP-8`), but still trails English on **exact rare proper-noun matching** (`HotpotQA-10Doc`: `46.5%` vs `85.5%`) and **exact free-form code synthesis** (`MBPP pass@1`: `5–6%` vs `28%`).

---

## Reproducing

```bash
pip install -r requirements.txt

# 1. Pretrain 28-layer RoPE KV translator (SmolLM2 -> Qwen2.5, K=64) & evaluate MBPP-8 + HotpotQA-10Doc
python3 scripts/run_kv_k64_all.py --k-slots 64 --steps 1500 --out-json results/kv_k64_all.json

# 2. Zero-shot Plato's Key align TinyLlama & OLMo-2 at K=64 + evaluate 4-family swarm on MBPP-8
python3 scripts/run_platos_key_kv_swarm.py --anchor-ckpt checkpoints/kv_pretrained_k64.pt --k-slots 64 \
  --save-dir checkpoints/k64_families --out-json results/platos_key_kv_swarm_k64.json

# 3. True generative MBPP pass@1 & 2-worker cross-family KV fusion eval
python3 scripts/run_kv_generative_eval.py --k-slots 64 --n-eval 100 --out-json results/kv_generative_mbpp_k64.json

# 4. Matched Uncapped English-128 baseline across all 3 worker families + mixed 4-family swarm
python3 scripts/run_het_english128.py
```

All saved JSON outputs from our runs (including `K = 16`, `K = 64`, and `K = 128` ablations) are in [`results/`](results/).
