"""Shared WikiText-103 E0 Geometric Bridge (PCA Hub + Ridge-initialized Residual MLP)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import LLMWrapper

UNIT_PATTERN = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


@dataclass
class LinearAligner:
    name: str
    mu_src: np.ndarray
    mu_dst: np.ndarray
    W: np.ndarray
    scale: float
    dst_mean_norm: float


def fit_ridge_gpu(X_np: np.ndarray, Y_np: np.ndarray, alpha: float = 10.0, name: str = "ridge") -> LinearAligner:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.tensor(X_np, dtype=torch.float64, device=dev)
    Y = torch.tensor(Y_np, dtype=torch.float64, device=dev)
    mu_x, mu_y = X.mean(dim=0), Y.mean(dim=0)
    Xc, Yc = X - mu_x, Y - mu_y
    A = Xc.T @ Xc + alpha * torch.eye(Xc.shape[1], dtype=torch.float64, device=dev)
    W = torch.linalg.solve(A, Xc.T @ Yc)
    dst_mean_norm = float(torch.linalg.norm(Y, dim=1).mean().item())
    return LinearAligner(
        name=name,
        mu_src=mu_x.float().cpu().numpy(),
        mu_dst=mu_y.float().cpu().numpy(),
        W=W.float().cpu().numpy(),
        scale=1.0,
        dst_mean_norm=dst_mean_norm,
    )


def extract_multilayer_units(
    wrapper: LLMWrapper,
    text: str,
    layer_indices: List[int],
    prefix: str = "Context: ",
    include_layer0_emb: bool = False,
    two_subwords: bool = True,
    max_words: int = 65,
) -> Tuple[np.ndarray, np.ndarray | None]:
    matches = list(UNIT_PATTERN.finditer(text))
    if len(matches) > max_words:
        text = text[: matches[max_words - 1].end()]
        matches = matches[:max_words]
    full_text = prefix + text
    enc = wrapper.tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=True)
    input_ids, offsets = enc["input_ids"], enc["offset_mapping"]
    indices: List[int] = []
    base = len(prefix)
    for m in matches:
        ws, we = base + m.start(), base + m.end()
        toks = [ti for ti, (ts, te) in enumerate(offsets) if te > ts and ts < we and te > ws]
        if not toks:
            continue
        if two_subwords:
            indices.extend([toks[0], toks[-1]])
        else:
            indices.append(toks[-1])

    ids_t = torch.tensor([input_ids], dtype=torch.long, device=wrapper.device)
    with torch.inference_mode():
        out = wrapper.model(input_ids=ids_t, output_hidden_states=True, use_cache=False)
        concat = np.concatenate(
            [out.hidden_states[l + 1][0].float().cpu().numpy()[indices] for l in layer_indices], axis=-1
        ).astype(np.float32)
        e0 = out.hidden_states[0][0].float().cpu().numpy()[indices].astype(np.float32) if include_layer0_emb else None
    return concat, e0


class NonlinearE0Decoder(nn.Module):
    """Residual 2-layer MLP initialized from closed-form Ridge, trained on E0 MSE + Cosine."""

    def __init__(self, ridge: LinearAligner, hidden_dim: int = 2048):
        super().__init__()
        in_dim, out_dim = ridge.W.shape
        self.register_buffer("mu_x", torch.tensor(ridge.mu_src, dtype=torch.float32))
        self.register_buffer("mu_y", torch.tensor(ridge.mu_dst, dtype=torch.float32))
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor(ridge.W.T, dtype=torch.float32))
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, out_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.target_norm = float(ridge.dst_mean_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x - self.mu_x
        out = self.mu_y + self.linear(xc) + self.mlp(xc)
        norms = out.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return out * (self.target_norm / norms)


def fit_nonlinear_e0_gpu(
    X_np: np.ndarray,
    E0_np: np.ndarray,
    ridge_init: LinearAligner,
    epochs: int = 20,
    batch_size: int = 1024,
    lr: float = 1e-3,
    seed: int = 42,
) -> NonlinearE0Decoder:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    X = torch.tensor(X_np, dtype=torch.float32, device=dev)
    Y = torch.tensor(E0_np, dtype=torch.float32, device=dev)
    N = X.shape[0]
    model = NonlinearE0Decoder(ridge_init).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * max(1, (N + batch_size - 1) // batch_size))
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            pred = model(X[idx])
            loss = F.mse_loss(pred, Y[idx]) + 0.5 * (1.0 - F.cosine_similarity(pred, Y[idx], dim=-1).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model


def fit_hub_e0_pca_and_decoders(
    smol_e0_np: np.ndarray, qwen_e0_np: np.ndarray, d_hub: int = 1024, seed: int = 42
):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Y_s = torch.tensor(smol_e0_np, dtype=torch.float64, device=dev)
    mu_s = Y_s.mean(dim=0)
    Yc = Y_s - mu_s
    _, V = torch.linalg.eigh(Yc.T @ Yc)
    V_top = V[:, -d_hub:].flip(1).float()
    mu_s32 = mu_s.float()
    Z_hub_np = ((Y_s.float() - mu_s32) @ V_top).cpu().numpy()
    smol_dst_norm = float(torch.linalg.norm(Y_s.float(), dim=-1).mean().item())

    class LinearPCADecoder(nn.Module):
        def __init__(self, mu: torch.Tensor, basis: torch.Tensor, target_norm: float):
            super().__init__()
            self.register_buffer("mu", mu)
            self.register_buffer("basis_t", basis.T.contiguous())
            self.target_norm = target_norm

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.mu + z.float() @ self.basis_t

    smol_e0_dec = LinearPCADecoder(mu_s32, V_top, smol_dst_norm).to(dev)
    qwen_ridge = fit_ridge_gpu(Z_hub_np, qwen_e0_np, alpha=10.0)
    qwen_e0_dec = fit_nonlinear_e0_gpu(Z_hub_np, qwen_e0_np, qwen_ridge, epochs=20, batch_size=1024, lr=1e-3, seed=seed)
    for p in list(smol_e0_dec.parameters()) + list(qwen_e0_dec.parameters()):
        p.requires_grad_(False)
    return Z_hub_np, smol_e0_dec, qwen_e0_dec


def align_wiki_to_e0_hub(
    sender: LLMWrapper,
    wiki_paras: List[str],
    layer_indices: List[int],
    ref_word_counts: List[int],
    Z_hub_np: np.ndarray,
    kept_mask: List[bool],
    seed: int = 42,
    epochs: int = 16,
) -> NonlinearE0Decoder:
    Xl, Yl = [], []
    offset = 0
    for idx, p in enumerate(wiki_paras):
        n_ref = ref_word_counts[idx]
        if not kept_mask[idx]:
            continue
        z_chunk = Z_hub_np[offset : offset + n_ref]
        offset += n_ref
        xw, _ = extract_multilayer_units(sender, p, layer_indices, two_subwords=True, max_words=65)
        if len(xw) == n_ref:
            Xl.append(xw)
            Yl.append(z_chunk)
    X_all, Y_all = np.concatenate(Xl, axis=0), np.concatenate(Yl, axis=0)
    ridge = fit_ridge_gpu(X_all, Y_all, alpha=10.0)
    net = fit_nonlinear_e0_gpu(X_all, Y_all, ridge, epochs=epochs, batch_size=1024, lr=1e-3, seed=seed)
    for p in net.parameters():
        p.requires_grad_(False)
    net.eval()
    return net
