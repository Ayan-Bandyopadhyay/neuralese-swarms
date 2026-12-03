"""Model wrapper for extraction, text messaging, MC scoring, and latent injection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import gc
import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_IDS = {
    "qwen": "Qwen/Qwen2.5-1.5B-Instruct",
    "smollm": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "tinyllama": "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
}


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_dtype(device: torch.device) -> torch.dtype:
    if device.type in ("mps", "cuda"):
        return torch.bfloat16
    return torch.float32


@dataclass
class ExtractedPassageStates:
    """Hidden states extracted from a passage at selected layers."""
    word_states: Dict[int, np.ndarray]  # layer_idx -> (n_words, hidden_dim)
    last_states: Dict[int, np.ndarray]  # layer_idx -> (hidden_dim,)


class LLMWrapper:
    def __init__(self, model_key: str, device: Optional[torch.device] = None):
        self.model_key = model_key
        self.model_id = MODEL_IDS.get(model_key, model_key)
        self.device = device or get_device()
        self.dtype = get_dtype(self.device)

        print(f"[LLM] Loading {self.model_id} on {self.device} ({self.dtype})...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype=self.dtype,
        ).to(self.device)
        self.model.eval()

        self.layers = self.model.model.layers
        self.num_layers = len(self.layers)
        self.hidden_size = self.model.config.hidden_size
        # Single-token placeholder for latent slots
        ph = self.tokenizer.encode(" .", add_special_tokens=False)
        self.placeholder_id = ph[-1]

    def close(self) -> None:
        del self.model
        del self.layers
        gc.collect()
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cuda":
            torch.cuda.empty_cache()

    def layer_from_frac(self, frac: float) -> int:
        idx = int(round(frac * (self.num_layers - 1)))
        return max(0, min(self.num_layers - 1, idx))

    def _word_final_token_indices(self, prefix: str, passage: str) -> Tuple[List[int], List[int]]:
        """Tokenize prefix + passage and return (input_ids, word_final_token_indices)."""
        full_text = prefix + passage
        enc = self.tokenizer(
            full_text,
            return_offsets_mapping=True,
            add_special_tokens=True,
        )
        input_ids: List[int] = enc["input_ids"]
        offsets: List[Tuple[int, int]] = enc["offset_mapping"]

        word_indices: List[int] = []
        base = len(prefix)
        for m in re.finditer(r"\S+", passage):
            w_start = base + m.start()
            w_end = base + m.end()
            last_tok = -1
            for tok_idx, (t_s, t_e) in enumerate(offsets):
                if t_e > t_s and t_s < w_end and t_e > w_start:
                    last_tok = tok_idx
            if last_tok == -1:
                raise RuntimeError(f"Could not align word {m.group(0)!r} in {full_text!r}")
            word_indices.append(last_tok)
        return input_ids, word_indices

    @torch.inference_mode()
    def extract_passage_states(
        self,
        passage: str,
        layer_indices: Sequence[int],
        prefix: str = "Context: ",
    ) -> ExtractedPassageStates:
        """Extract word-final and passage-final hidden states at specified layers."""
        input_ids, word_indices = self._word_final_token_indices(prefix, passage)
        ids_t = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=ids_t, output_hidden_states=True, use_cache=False)

        word_states: Dict[int, np.ndarray] = {}
        last_states: Dict[int, np.ndarray] = {}
        for l_idx in layer_indices:
            # hidden_states[0] is embeddings; hidden_states[l_idx + 1] is output of layers[l_idx]
            h = out.hidden_states[l_idx + 1][0].float().cpu().numpy()  # (seq, d)
            word_states[l_idx] = h[word_indices].astype(np.float32)
            last_states[l_idx] = h[-1].astype(np.float32)

        return ExtractedPassageStates(word_states=word_states, last_states=last_states)

    @torch.inference_mode()
    def generate_text_message(
        self,
        passage: str,
        max_new_tokens: int = 16,
        question: Optional[str] = None,
    ) -> str:
        """Have this model write a short text message summarizing the passage (or answering Q)."""
        if question is None:
            user_msg = (
                "Compress all facts in the passage into a very short telegraphic note "
                "(name and key facts only, no filler words):\n"
                f"{passage}"
            )
        else:
            user_msg = (
                "Answer the question using only the passage, in as few words as possible:\n"
                f"Passage: {passage}\nQuestion: {question}"
            )

        messages = [{"role": "user", "content": user_msg}]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]

        gen = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        new_tokens = gen[0, prompt_len:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return " ".join(text.split())

    @torch.inference_mode()
    def _score_choices_from_prompt_ids(
        self,
        prompt_ids: List[int],
        choices: List[str],
        hook_layer: Optional[int] = None,
        hook_fn=None,
    ) -> Tuple[int, List[float]]:
        """Batch-score 4 candidate continuations by length-normalized log-prob."""
        cand_tok_lists = [
            self.tokenizer.encode(" " + c, add_special_tokens=False) for c in choices
        ]
        seqs = [prompt_ids + ct for ct in cand_tok_lists]
        max_len = max(len(s) for s in seqs)
        pad_id = self.tokenizer.pad_token_id

        input_ids = torch.full(
            (len(seqs), max_len), pad_id, dtype=torch.long, device=self.device
        )
        attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
            attn_mask[i, : len(s)] = 1

        handle = None
        if hook_layer is not None and hook_fn is not None:
            handle = self.layers[hook_layer].register_forward_hook(hook_fn)
        try:
            out = self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        finally:
            if handle is not None:
                handle.remove()

        logits = out.logits.float()  # (B, max_len, V)
        p_len = len(prompt_ids)
        scores: List[float] = []
        for i, ct in enumerate(cand_tok_lists):
            # Logits at [p_len - 1 .. p_len + len(ct) - 2] predict ct[0 .. len(ct)-1]
            span_logits = logits[i, p_len - 1 : p_len - 1 + len(ct), :]
            log_probs = torch.log_softmax(span_logits, dim=-1)
            target = torch.tensor(ct, dtype=torch.long, device=self.device)
            tok_lp = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
            scores.append(float(tok_lp.mean().item()))

        pred_idx = int(np.argmax(scores))
        return pred_idx, scores

    def score_mc_text(
        self,
        question: str,
        choices: List[str],
        context: Optional[str] = None,
    ) -> Tuple[int, List[float]]:
        """Score 4-way MC with optional text context (None -> Nothing floor)."""
        if context:
            prompt = f"Context: {context}\nQuestion: {question}\nAnswer:"
        else:
            prompt = f"Question: {question}\nAnswer:"
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        return self._score_choices_from_prompt_ids(prompt_ids, choices)

    def score_mc_placeholder_injection(
        self,
        question: str,
        choices: List[str],
        vectors: np.ndarray,
        layer_idx: int,
        alpha: float = 1.0,
    ) -> Tuple[int, List[float]]:
        """Inject K vectors (shape (K, d)) at K placeholder positions in layer_idx."""
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        K = vectors.shape[0]

        prefix_ids = self.tokenizer.encode("Context:", add_special_tokens=True)
        placeholder_ids = [self.placeholder_id] * K
        suffix_ids = self.tokenizer.encode(
            f"\nQuestion: {question}\nAnswer:", add_special_tokens=False
        )
        prompt_ids = prefix_ids + placeholder_ids + suffix_ids
        start = len(prefix_ids)
        end = start + K

        inj = torch.tensor(vectors, dtype=self.dtype, device=self.device).unsqueeze(0)

        def hook(_module, _inp, output):
            if isinstance(output, tuple):
                hs = output[0].clone()
                if alpha == 1.0:
                    hs[:, start:end, :] = inj
                else:
                    hs[:, start:end, :] = (1.0 - alpha) * hs[:, start:end, :] + alpha * inj
                return (hs,) + output[1:]
            else:
                hs = output.clone()
                if alpha == 1.0:
                    hs[:, start:end, :] = inj
                else:
                    hs[:, start:end, :] = (1.0 - alpha) * hs[:, start:end, :] + alpha * inj
                return hs

        return self._score_choices_from_prompt_ids(
            prompt_ids, choices, hook_layer=layer_idx, hook_fn=hook
        )

    def score_mc_last_token_injection(
        self,
        question: str,
        choices: List[str],
        vector: np.ndarray,
        layer_idx: int,
        alpha: float = 0.5,
        mode: str = "blend",
    ) -> Tuple[int, List[float]]:
        """Inject 1 vector at B's final prompt token ('the old approach')."""
        prompt = f"Question: {question}\nAnswer:"
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        pos = len(prompt_ids) - 1

        inj = torch.tensor(vector, dtype=self.dtype, device=self.device).view(1, -1)

        def hook(_module, _inp, output):
            is_tuple = isinstance(output, tuple)
            hs = (output[0] if is_tuple else output).clone()
            if mode == "add":
                hs[:, pos, :] = hs[:, pos, :] + alpha * inj
            else:
                hs[:, pos, :] = (1.0 - alpha) * hs[:, pos, :] + alpha * inj
            return (hs,) + output[1:] if is_tuple else hs

        return self._score_choices_from_prompt_ids(
            prompt_ids, choices, hook_layer=layer_idx, hook_fn=hook
        )
