"""Preference-conditioned attention policy (POMO backbone + weight embedding).

The preference vector w (M weights on the simplex) is embedded and added to every
node embedding before the encoder, and to the decoder query, so one model serves
every decomposed subproblem. This follows the additive weight-embedding idea of
WE-Add (Chen et al., ICLR 2025); the encoder/decoder follow POMO (Kwon et al., 2020).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EncoderLayer(nn.Module):
    def __init__(self, d: int, heads: int, ff: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm1 = nn.InstanceNorm1d(d, affine=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))
        self.norm2 = nn.InstanceNorm1d(d, affine=True)

    @staticmethod
    def _norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return norm(x.transpose(1, 2)).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._norm(self.norm1, x + self.attn(x, x, x, need_weights=False)[0])
        return self._norm(self.norm2, h + self.ff(h))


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
            h = layer(h)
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
