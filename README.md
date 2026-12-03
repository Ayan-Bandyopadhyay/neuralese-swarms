# Universal Neuralese Swarms (`Plato's Key + Layer-Wise RoPE KV-Cache`)

**Can completely different 100% frozen LLM families communicate directly in continuous latent KV vectors — with zero English words generated — and rival uncapped English at ~25×–32× lower latency?**

This repository implements **Plato's Key + C2C (Layer-Wise RoPE KV-Cache Universal Neuralese)**:
- **4 completely different 100% frozen LLM families** (different architectures, layer depths, and tokenizers):
  - **Workers:** `SmolLM2-1.7B-Instruct` (24L, HF BPE), `TinyLlama-1.1B-Chat-v1.0` (22L, SentencePiece), `OLMo-2-0425-1B-Instruct` (16L, OLMo-2 BPE)
  - **Coordinator:** `Qwen2.5-1.5B-Instruct` (28L, Qwen BPE)
- **Zero literal words, zero arbitrary heuristics, zero task-specific training (100% zero-shot on MBPP and HotpotQA).**
- **Two-stage $O(N)$ architecture:**
  1. **Anchor Pretraining:** Pretrain a lightweight 28-layer `CrossFamilyKVTranslator` (`18.5M` params) mapping frozen `SmolLM2-1.7B` (24L, pooled to `K=64` memory slots) → frozen `Qwen2.5-1.5B`'s 28-layer KV cache with **exact global RoPE rotary embeddings**, using 20,000 unlabeled general Python + WikiText-103 continuation pairs (`val NLL` drops to **`2.162`** vs `4.232` shuffled KV — **`+2.070 nats` / `7.9×` lower perplexity**, edging past `Qwen2.5`'s own full-text KV cache `2.387`).
  2. **Zero-Shot Plato's Key Plug-In (~64–73s per new family):** Align `TinyLlama-1.1B` (22L) and `OLMo-2-1B` (16L) to the frozen 28-layer KV Hub via pure MSE + Cosine on 4,000 unlabeled texts — **zero `Qwen2.5` backprop, zero task labels**.

---

## Head-to-Head: `K = 64` RoPE KV Neuralese vs. Uncapped English (`Eng-128`)

Both **Uncapped English (`Eng-128`)** and **Zero-Shot RoPE KV Neuralese (`K = 64`, `0` words)** are scored with the exact same single-document Bayesian likelihood (`argmin_j NLL(prompt | message_j)`), with frozen `SmolLM2-1.7B` workers talking to a frozen `Qwen2.5-1.5B` coordinator:

| Benchmark | **Uncapped English (`Eng-128`)** | **Zero-Shot RoPE KV Neuralese (`K = 64`, `0` words)** | Latency Speedup | *Shuffled KV Control* | *Verbatim Raw Ceiling* |
|---|---:|---:|---:|---:|---:|
| **`MBPP-8 Standard`** (`n=257`, 8-way) | `96.89%` `[94.6, 98.8]` (`~4,060 ms`) | **`94.55%`** `[91.4, 97.3]` (**`162.9 ms`**) | **`24.9×` faster** | *`11.67%`* | *`98.83%`* |
| **`MBPP-8 Stripped`** (`def f0(v0):`, `n=257`) | `77.43%` `[72.4, 82.5]` (`~4,060 ms`) | **`70.82%`** `[65.4, 76.7]` (**`166.0 ms`**) | **`24.5×` faster** | *`12.06%`* | *`92.61%`* |
| **`HotpotQA-10Doc`** (`n=200`, Hit@1 / Rec@2) | `85.50%` / `68.75%` (`3,948.5 ms`) | **`46.50%` / `39.00%`** (**`199.3 ms`**) | **`19.8×` faster** | *`16.00%` / `16.50%`* | *`91.50%` / `72.25%`* |

- On **`MBPP-8 Standard`**, `K=64` Neuralese reaches **`94.55%`** (within 2.3 pts of `Eng-128`) at **`25×` lower latency** with zero words generated.
- On **`MBPP-8 Stripped`** (all function names, variables, and docstrings stripped to `def f0(v0):` via Python `ast`), `K=64` Neuralese reaches **`70.82%`** (`+58.8 pts` above shuffled control) at **`24.5×` lower latency**.
- On **`HotpotQA-10Doc`** (10-doc Wikipedia retrieval, chance = `20%` Hit@1), zero-shot KV Neuralese reaches **`46.50%` Hit@1** at **`19.8×` lower latency**, while `Eng-128` (`85.50%`) keeps a clear edge on exact rare proper-noun matching across different tokenizers.

---

## Zero-Shot 4-Family Plato's Key Swarm (`MBPP-8`, `n=257`)

New frozen LLM families (`TinyLlama-1.1B` 22L SentencePiece, `OLMo-2-1B` 16L BPE) align to the frozen 28-layer KV Hub in **64–73 seconds** via pure MSE + Cosine on 4,000 unlabeled texts (**zero `Qwen2.5` backprop, zero task labels**), evaluated zero-shot on `MBPP-8` (`127 ms`, `32×` faster than `Eng-128`):

### 1. Identifier-Stripped `MBPP-8` (`def f0(v0):` — Zero Function/Variable Names)

| Worker Family → Frozen `Qwen2.5-1.5B` | **Uncapped English (`Eng-128`, `~4,060 ms`)** | **Zero-Shot Plato's Key Neuralese (`0` words, `127.5 ms` — `32×` faster)** | Align Time |
|---|---:|---:|---:|
| **`TinyLlama-1.1B`** *(22L, 0-shot)* | `64.20%` `[58.0, 69.7]` | **`64.98%`** `[58.8, 70.8]` | **73s** (`val_cos_K=0.989`) |
| **`OLMo-2-1B`** *(16L, 0-shot)* | `63.81%` `[58.0, 69.3]` | **`63.04%`** `[57.2, 68.9]` | **64s** (`val_cos_K=0.988`) |
| **`Mixed 4-Family Swarm`** *(SmolLM2+TinyLlama+OLMo-2)* | `69.65%` `[63.8, 75.1]` | **`62.65%`** `[56.8, 68.5]` | Zero-shot mixed |
| *`Shuffled KV Control`* | *—* | *`13.23%`* `[9.3, 17.5]` | *(exact 1/8 chance)* |

### 2. Standard `MBPP-8` (With Original Function Names)

| Worker Family → Frozen `Qwen2.5-1.5B` | **Uncapped English (`Eng-128`, `~4,060 ms`)** | **Zero-Shot Plato's Key Neuralese (`0` words, `126.8 ms` — `32×` faster)** |
|---|---:|---:|
| **`TinyLlama-1.1B`** *(22L, 0-shot)* | `95.72%` `[93.0, 98.1]` | **`91.44%`** `[87.9, 94.6]` |
| **`OLMo-2-1B`** *(16L, 0-shot)* | `94.55%` `[91.8, 97.3]` | **`89.88%`** `[86.0, 93.4]` |
| **`Mixed 4-Family Swarm`** *(SmolLM2+TinyLlama+OLMo-2)* | `94.16%` `[91.1, 96.9]` | **`90.66%`** `[86.8, 94.2]` |

---

## Key Takeaways & Honest Tradeoffs

1. **Layer-wise RoPE KV injection is the key:** Earlier Layer-0 soft-prompt bottlenecks collapsed to chance (`13.6%` Standard / `9.3%` Stripped) on 100% frozen coordinators. Injecting RoPE-aligned KV caches across all 28 layers jumped accuracy to **`94.55%` Standard / `70.82%` Stripped** zero-shot (`K = 64`).
2. **True $O(N)$ cross-family plug-in:** `TinyLlama-1.1B` (22L, SentencePiece) and `OLMo-2-1B` (16L, BPE) aligned to the frozen 28-layer KV Hub in **64–73 seconds** without ever backpropagating through `Qwen2.5` — even **matching/beating `Eng-128`** on stripped code (`TinyLlama`: `64.98%` vs `64.20%`; `OLMo-2`: `63.04%` vs `63.81%`) at **`32×` lower latency**.
3. **Honest tradeoffs:**
   - **Latency vs. Wire Bytes:** Neuralese eliminates autoregressive decoding (`163 ms` vs `4,060 ms`, **`25×` faster**), but transmits a `28L × 2 × 64 × 256 × fp16` KV tensor (`~1.83 MB/file` vs `~350 B` English text) — suited for fast intra-cluster / NVLink / high-bandwidth links.
   - **Rare proper nouns & pretraining scale:** On proper-noun-heavy Wikipedia retrieval (`HotpotQA-10Doc`: `46.5%` vs `85.5%` `Eng-128`), autoregressive English still holds a clear edge over a small 18.5M projector trained on 20k general examples.

---

## Reproducing

```bash
pip install -r requirements.txt

# 1. Pretrain 28-layer RoPE KV translator (SmolLM2 -> Qwen2.5, K=64) & evaluate MBPP-8 + HotpotQA-10Doc
python3 scripts/run_kv_k64_all.py --k-slots 64 --steps 1500 --out-json results/kv_k64_all.json

# 2. Zero-shot Plato's Key align TinyLlama & OLMo-2 + evaluate 4-family swarm on MBPP-8 Standard & Stripped
python3 scripts/run_platos_key_kv_swarm.py --anchor-ckpt checkpoints/kv_pretrained_smol2qwen.pt --out-json results/platos_key_kv_swarm.json

# 3. Run matched Uncapped English-128 baseline across all 3 worker families + mixed 4-family swarm
python3 scripts/run_het_english128.py
```

All saved JSON outputs from our runs are in [`results/`](results/).
