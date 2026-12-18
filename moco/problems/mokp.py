"""Multi-objective 0-1 knapsack with M value objectives and one weight constraint.

Item i has M values and one weight, all uniform in [0, 1] (the standard Bi-KP
benchmark of DRL-MOA / PMOCO / WE). Capacity is 12.5 for 50 items and 25 for
100 or 200 items. All objectives (total value per value dimension) are maximised.

Decoding adds a dummy "stop" node at index n that is only selectable once no
remaining item fits, so every rollout in a batch can run the same number of steps.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

STANDARD_CAPACITY = {50: 12.5, 100: 25.0, 200: 25.0}


@dataclass
class MOKP:
    n_obj: int = 2
    maximize: bool = True
    capacity: dict = field(default_factory=lambda: dict(STANDARD_CAPACITY))

    @property
    def node_dim(self) -> int:
        return self.n_obj + 1

    def cap(self, n: int) -> float:
        if n in self.capacity:
            return self.capacity[n]
        return n / 4.0

    def generate(self, batch: int, n: int, device="cpu", generator=None) -> torch.Tensor:
        return torch.rand(batch, n, self.n_obj + 1, device=device, generator=generator)

    def node_features(self, inst: torch.Tensor) -> torch.Tensor:
        dummy = torch.zeros_like(inst[:, :1])
        return torch.cat([inst, dummy], dim=1)

    def n_starts(self, inst: torch.Tensor) -> int:
        return inst.size(1)

    def new_state(self, inst: torch.Tensor, starts: torch.Tensor) -> "KPState":
        return KPState(inst, starts, self.cap(inst.size(1)))

    def evaluate(self, inst: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
        """inst (B, n, M+1), selected (B, P, n) bool -> objectives (B, P, M)."""
        values = inst[..., : self.n_obj]
        return torch.einsum("bpn,bnm->bpm", selected.float(), values)

    def is_feasible(self, inst: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
        weight = torch.einsum("bpn,bn->bp", selected.float(), inst[..., -1])
        return weight <= self.cap(inst.size(1)) + 1e-6


class KPState:
    def __init__(self, inst: torch.Tensor, starts: torch.Tensor, capacity: float):
        B, n, _ = inst.shape
        P = starts.size(1)
        self.B, self.P, self.n = B, P, n
        self.weights = inst[..., -1]
        self.selected = torch.zeros(B, P, n + 1, dtype=torch.bool, device=inst.device)
        self.remaining = torch.full((B, P), float(capacity), device=inst.device)
        self.steps = 0
        self.step(starts)

    def _item_mask(self) -> torch.Tensor:
        too_heavy = self.weights.unsqueeze(1) > self.remaining.unsqueeze(-1) + 1e-6
        return self.selected[..., : self.n] | too_heavy

    @property
    def done(self) -> bool:
        return self.steps >= self.n or bool(self._item_mask().all())

    def mask(self) -> torch.Tensor:
        items = self._item_mask()
        stop_blocked = ~items.all(dim=-1, keepdim=True)
        return torch.cat([items, stop_blocked], dim=-1)

    def context_extra(self) -> torch.Tensor:
        return self.remaining.unsqueeze(-1)

    def step(self, action: torch.Tensor) -> None:
        is_item = action < self.n
        w = self.weights.gather(1, action.clamp(max=self.n - 1))
        self.remaining = self.remaining - torch.where(is_item, w, torch.zeros_like(w))
        sel = self.selected.scatter(2, action.unsqueeze(-1), True)
        self.selected = sel
        self.steps += 1

    def solution(self) -> torch.Tensor:
        return self.selected[..., : self.n]
