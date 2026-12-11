"""Preference-conditioned attention policy (POMO backbone + weight embedding).

The preference vector w (M weights on the simplex) is embedded once and conditions
the model in three places: it is added to the initial node embeddings, it sets the
scale and shift of every instance norm in the encoder (conditional normalisation),
and it is added to the decoder query. One model therefore serves every decomposed
subproblem. The encoder/decoder follow POMO (Kwon et al., 2020); the additive input
embedding follows WE-Add and the feature-wise conditioning WE-CA (Chen et al., ICLR 2025).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CondInstanceNorm(nn.Module):
    """Instance norm whose scale and shift are produced from the preference embedding.

    A preference added to every node embedding is constant across nodes, so a plain
    instance norm subtracts it away; conditioning the affine parameters after
    normalisation keeps the preference signal in every layer (FiLM / conditional norm)."""

    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.InstanceNorm1d(d, affine=False)
        self.film = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.film.weight)
        with torch.no_grad():
            self.film.bias.copy_(torch.cat([torch.ones(d), torch.zeros(d)]))

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(w).chunk(2, dim=-1)  # (B, 1, d) each
        return self.norm(x.transpose(1, 2)).transpose(1, 2) * gamma + beta


class EncoderLayer(nn.Module):
    def __init__(self, d: int, heads: int, ff: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm1 = CondInstanceNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))
        self.norm2 = CondInstanceNorm(d)

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x + self.attn(x, x, x, need_weights=False)[0], w)
        return self.norm2(h + self.ff(h), w)


class Policy(nn.Module):
    def __init__(self, node_dim: int, n_obj: int, problem: str, d: int = 128, heads: int = 8,
                 layers: int = 6, ff: int = 512, clip: float = 10.0):
        super().__init__()
        self.problem, self.d, self.heads, self.clip = problem, d, heads, clip
        self.embed = nn.Linear(node_dim, d)
        self.pref_embed = nn.Sequential(nn.Linear(n_obj, d), nn.ReLU(), nn.Linear(d, d))
        self.encoder = nn.ModuleList(EncoderLayer(d, heads, ff) for _ in range(layers))
        ctx_dim = 2 * d if problem == "tsp" else d + 1
        self.ctx_proj = nn.Linear(ctx_dim, d, bias=False)
        self.kv_proj = nn.Linear(d, 3 * d, bias=False)  # glimpse K, V and logit K
        self.glimpse_out = nn.Linear(d, d)

    # -- encoding -----------------------------------------------------------
    def encode(self, feats: torch.Tensor, pref: torch.Tensor) -> dict:
        """feats (B, N, node_dim), pref (B, M) -> cached tensors for decoding."""
        w = self.pref_embed(pref).unsqueeze(1)
        h = self.embed(feats) + w
        for layer in self.encoder:
            h = layer(h, w)
        k, v, k_logit = self.kv_proj(h).chunk(3, dim=-1)
        return {"h": h, "w": w, "k": self._heads(k), "v": self._heads(v), "k_logit": k_logit}

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        return x.view(B, N, self.heads, self.d // self.heads).transpose(1, 2)  # (B, H, N, dh)

    # -- decoding -----------------------------------------------------------
    def _context(self, cache: dict, state) -> torch.Tensor:
        h = cache["h"]
        if self.problem == "tsp":
            first, last = state.context_nodes()
            gather = lambda idx: h.gather(1, idx.unsqueeze(-1).expand(-1, -1, self.d))
            ctx = torch.cat([gather(first), gather(last)], dim=-1)
        else:
            graph = h.mean(dim=1, keepdim=True).expand(-1, state.P, -1)
            ctx = torch.cat([graph, state.context_extra()], dim=-1)
        return self.ctx_proj(ctx) + cache["w"]

    def logits(self, cache: dict, state) -> torch.Tensor:
        q = self._context(cache, state)  # (B, P, d)
        B, P, _ = q.shape
        mask = state.mask()  # (B, P, N) True = not allowed
        qh = q.view(B, P, self.heads, -1).transpose(1, 2)  # (B, H, P, dh)
        attn_mask = ~mask.unsqueeze(1)  # True = may attend
        glimpse = F.scaled_dot_product_attention(qh, cache["k"], cache["v"], attn_mask=attn_mask)
        glimpse = self.glimpse_out(glimpse.transpose(1, 2).reshape(B, P, self.d))
        scores = glimpse @ cache["k_logit"].transpose(1, 2) / math.sqrt(self.d)
        scores = self.clip * torch.tanh(scores)
        return scores.masked_fill(mask, float("-inf"))
