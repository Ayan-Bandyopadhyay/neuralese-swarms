"""Universal Perceiver Latent Hub (HubEncoder, HubDecoder, and zero-shot alignment)."""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_sinusoidal_pe(max_len: int, d_model: int, device: torch.device) -> torch.Tensor:
    pe = torch.zeros(max_len, d_model, dtype=torch.float32, device=device)
    position = torch.arange(0, max_len, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


def make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def collate_cached_states(
    items: List[Tuple[torch.Tensor, torch.Tensor]], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(items)
    max_len = max(x[0].shape[0] for x in items)
    d_src = items[0][0].shape[1]
    dtype = items[0][0].dtype
    h_mid = torch.zeros((B, max_len, d_src), dtype=dtype, device=device)
    h_last = torch.zeros((B, max_len, d_src), dtype=dtype, device=device)
    pad_mask = torch.ones((B, max_len), dtype=torch.bool, device=device)
    for i, (hm, hl) in enumerate(items):
        L = hm.shape[0]
        h_mid[i, :L] = hm
        h_last[i, :L] = hl
        pad_mask[i, :L] = False
    return h_mid, h_last, pad_mask


class PerceiverBlock(nn.Module):
    def __init__(self, d_lat: int, n_heads: int = 16, ffn_mult: int = 2):
        super().__init__()
        self.ln_q1 = nn.LayerNorm(d_lat)
        self.ln_kv = nn.LayerNorm(d_lat)
        self.cross_attn = nn.MultiheadAttention(d_lat, n_heads, batch_first=True)

        self.ln_q2 = nn.LayerNorm(d_lat)
        self.self_attn = nn.MultiheadAttention(d_lat, n_heads, batch_first=True)

        self.ln_ffn = nn.LayerNorm(d_lat)
        self.ffn = nn.Sequential(
            nn.Linear(d_lat, d_lat * ffn_mult),
            nn.GELU(),
            nn.Linear(d_lat * ffn_mult, d_lat),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor, kv_pad_mask: torch.Tensor) -> torch.Tensor:
        ca, _ = self.cross_attn(
            self.ln_q1(q), self.ln_kv(kv), self.ln_kv(kv), key_padding_mask=kv_pad_mask, need_weights=False
        )
        q = q + ca
        sa, _ = self.self_attn(self.ln_q2(q), self.ln_q2(q), self.ln_q2(q), need_weights=False)
        q = q + sa
        return q + self.ffn(self.ln_ffn(q))


class HubEncoder(nn.Module):
    """Maps variable-length [h_mid, h_last] from ANY LLM into the shared K x d_hub latent space."""

    def __init__(
        self,
        k_thoughts: int,
        d_src: int,
        d_hub: int = 1024,
        n_layers: int = 2,
        n_heads: int = 16,
        max_pos: int = 1024,
    ):
        super().__init__()
        self.k_thoughts = k_thoughts
        self.d_hub = d_hub
        self.ln_mid = nn.LayerNorm(d_src)
        self.ln_last = nn.LayerNorm(d_src)
        self.in_proj = nn.Linear(2 * d_src, d_hub)
        self.register_buffer("pos_emb", build_sinusoidal_pe(max_pos, d_hub, torch.device("cpu")), persistent=False)
        self.queries = nn.Parameter(torch.randn(1, k_thoughts, d_hub) * 0.02)
        self.blocks = nn.ModuleList([PerceiverBlock(d_hub, n_heads=n_heads) for _ in range(n_layers)])
        self.out_ln = nn.LayerNorm(d_hub)

    def forward(self, h_mid: torch.Tensor, h_last: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        B, L, _ = h_mid.shape
        x = torch.cat([self.ln_mid(h_mid.float()), self.ln_last(h_last.float())], dim=-1)
        kv = self.in_proj(x) + self.pos_emb[:L].unsqueeze(0)
        q = self.queries.expand(B, -1, -1)
        for blk in self.blocks:
            q = blk(q, kv, pad_mask)
        return self.out_ln(q)


class HubDecoder(nn.Module):
    """Maps shared K x d_hub latent vectors into a target coordinator's Layer-0 embedding space."""

    def __init__(self, d_hub: int, d_dst: int, dst_emb_norm: float):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(d_hub),
            nn.Linear(d_hub, d_dst),
            nn.GELU(),
            nn.Linear(d_dst, d_dst),
            nn.LayerNorm(d_dst),
        )
        self.out_scale = nn.Parameter(torch.full((d_dst,), dst_emb_norm / math.sqrt(d_dst), dtype=torch.float32))

    def forward(self, z_hub: torch.Tensor) -> torch.Tensor:
        return self.proj(z_hub.float()) * self.out_scale


def train_hub_encoder_align(
    enc: HubEncoder,
    src_cache: List[Tuple[torch.Tensor, torch.Tensor]],
    target_hub_z: torch.Tensor,
    val_src_cache: List[Tuple[torch.Tensor, torch.Tensor]],
    val_target_z: torch.Tensor,
    steps: int = 900,
    batch_size: int = 64,
    lr: float = 8e-4,
    seed: int = 42,
    label: str = "Sender",
) -> Dict:
    """Align a new LLM architecture to the frozen Hub via MSE + Cosine (zero QA labels)."""
    device = target_hub_z.device
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=0.01)
    sched = make_warmup_cosine_scheduler(opt, warmup_steps=50, total_steps=steps)
    rng = random.Random(seed)
    t0 = time.time()
    enc.train()
    val_hm, val_hl, val_pm = collate_cached_states(val_src_cache, device)
    v_mse, v_cos = 0.0, 0.0

    for step in range(1, steps + 1):
        idxs = rng.sample(range(len(src_cache)), batch_size)
        hm, hl, pm = collate_cached_states([src_cache[i] for i in idxs], device)
        z_pred = enc(hm, hl, pm)
        z_tgt = target_hub_z[idxs]
        loss = F.mse_loss(z_pred, z_tgt) + 0.5 * (1.0 - F.cosine_similarity(z_pred, z_tgt, dim=-1).mean())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (1, 100) or step % 400 == 0 or step == steps:
            enc.eval()
            with torch.inference_mode():
                vz = enc(val_hm, val_hl, val_pm)
                v_mse = float(F.mse_loss(vz, val_target_z).item())
                v_cos = float(F.cosine_similarity(vz, val_target_z, dim=-1).mean().item())
            enc.train()
            print(
                f"  [Align {label}] Step {step:4d}/{steps} | loss={loss.item():.4f} | "
                f"val_mse={v_mse:.4f} | val_cos={v_cos:.4f} | elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    enc.eval()
    return {"val_mse": v_mse, "val_cos": v_cos, "elapsed_sec": round(time.time() - t0, 1)}
