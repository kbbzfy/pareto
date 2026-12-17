"""Coordinate-symmetry instance augmentation for multi-objective TSP.

The 8 transforms of the unit square (POMO) keep every tour length unchanged. With M
objectives each coordinate pair can be transformed independently, giving 8**M
equivalent instances (64 for Bi-TSP, 512 for Tri-TSP). The literature's "-Aug"
results enumerate all of them; `combos` lets callers pick any subset.
"""
from __future__ import annotations

import itertools

import torch

N_TRANSFORMS = 8


def _transform(xy: torch.Tensor, t: int) -> torch.Tensor:
    x, y = xy[..., 0], xy[..., 1]
    pairs = [(x, y), (y, x), (1 - x, y), (y, 1 - x), (x, 1 - y), (1 - y, x), (1 - x, 1 - y), (1 - y, 1 - x)]
    a, b = pairs[t]
    return torch.stack([a, b], dim=-1)


def all_combos(n_obj: int) -> torch.Tensor:
    return torch.tensor(list(itertools.product(range(N_TRANSFORMS), repeat=n_obj)), dtype=torch.long)


def random_combos(n_obj: int, k: int, seed: int = 0) -> torch.Tensor:
    """k distinct transform combinations drawn uniformly at random; the identity is always kept."""
    total = N_TRANSFORMS ** n_obj
    if not 1 <= k <= total:
        raise ValueError(f"k must be in [1, {total}]")
    g = torch.Generator().manual_seed(seed)
    rest = torch.randperm(total - 1, generator=g)[: k - 1] + 1  # index 0 is the identity
    return all_combos(n_obj)[torch.cat([torch.zeros(1, dtype=torch.long), rest])]


def augment(inst: torch.Tensor, combos: torch.Tensor) -> torch.Tensor:
    """inst (B, n, 2M), combos (A, M) -> (A, B, n, 2M)."""
    M = combos.size(1)
    if inst.size(-1) != 2 * M:
        raise ValueError("coordinate augmentation applies to MOTSP instances with 2 coords per objective")
    out = []
    for combo in combos.tolist():
        parts = [_transform(inst[..., 2 * m:2 * m + 2], t) for m, t in enumerate(combo)]
        out.append(torch.cat(parts, dim=-1))
    return torch.stack(out)
