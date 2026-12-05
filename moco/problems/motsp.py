"""Multi-objective TSP with M objectives.

Each instance has n cities. City i has M independent 2D coordinate pairs, one per
objective, all drawn uniformly from [0, 1]^2 (the standard Bi-/Tri-TSP benchmark
used by DRL-MOA, PMOCO, EMNH and WE). Objective m is the closed tour length
measured with the m-th coordinate pair. All objectives are minimised.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class MOTSP:
    n_obj: int = 2
    maximize: bool = False

    @property
    def node_dim(self) -> int:
        return 2 * self.n_obj

    def generate(self, batch: int, n: int, device="cpu", generator=None) -> torch.Tensor:
        return torch.rand(batch, n, 2 * self.n_obj, device=device, generator=generator)

    def node_features(self, inst: torch.Tensor) -> torch.Tensor:
        return inst

    def is_feasible(self, inst: torch.Tensor, tours: torch.Tensor) -> torch.Tensor:
        n = inst.size(1)
        sorted_tours = tours.sort(dim=-1).values
        return (sorted_tours == torch.arange(n, device=tours.device)).all(dim=-1)

    def n_starts(self, inst: torch.Tensor) -> int:
        return inst.size(1)

    def new_state(self, inst: torch.Tensor, starts: torch.Tensor) -> "TSPState":
        return TSPState(inst, starts)

    def evaluate(self, inst: torch.Tensor, tours: torch.Tensor) -> torch.Tensor:
        """inst (B, n, 2M), tours (B, P, n) permutations -> objectives (B, P, M)."""
        B, P, n = tours.shape
        idx = tours.unsqueeze(-1).expand(B, P, n, inst.size(-1))
        coords = inst.unsqueeze(1).expand(B, P, n, inst.size(-1)).gather(2, idx)
        nxt = coords.roll(-1, dims=2)
        diff = (coords - nxt).view(B, P, n, self.n_obj, 2)
        return diff.norm(dim=-1).sum(dim=2)


class TSPState:
    """Batched decoding state for B instances x P parallel rollouts (POMO)."""

    def __init__(self, inst: torch.Tensor, starts: torch.Tensor):
        self.inst = inst
        B, n, _ = inst.shape
        P = starts.size(1)
        self.B, self.P, self.n = B, P, n
        self.first = starts
        self.last = starts
        self.visited = torch.zeros(B, P, n, dtype=torch.bool, device=inst.device)
        self.visited.scatter_(2, starts.unsqueeze(-1), True)
        self.actions = [starts]
        self.steps = 1

    @property
    def done(self) -> bool:
        return self.steps >= self.n

    def mask(self) -> torch.Tensor:
        return self.visited

    def context_nodes(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.first, self.last

    def step(self, action: torch.Tensor) -> None:
        self.visited = self.visited.scatter(2, action.unsqueeze(-1), True)
        self.last = action
        self.actions.append(action)
        self.steps += 1

    def solution(self) -> torch.Tensor:
        return torch.stack(self.actions, dim=2)
