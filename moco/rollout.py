"""Batched POMO rollouts, scalarisation and preference-sweep solving."""
from __future__ import annotations

import torch

from .augment.transforms import augment


def scalarize(objs: torch.Tensor, pref: torch.Tensor, maximize: bool, method: str = "ws",
              ideal: torch.Tensor | None = None) -> torch.Tensor:
    """objs (..., M), pref broadcastable to objs -> reward (...), higher is better."""
    if method == "ws":
        s = (pref * objs).sum(-1)
        return s if maximize else -s
    if method == "tch":
        if ideal is None:
            raise ValueError("Tchebycheff scalarisation needs an ideal point")
        gap = (ideal - objs) if maximize else (objs - ideal)
        return -(pref * gap).max(-1).values
    raise ValueError(f"unknown scalarisation {method!r}")


def rollout(model, problem, inst: torch.Tensor, pref: torch.Tensor, greedy: bool,
            n_starts: int | None = None):
    """Run P parallel rollouts per instance.

    inst (B, n, F), pref (B, M). Returns objectives (B, P, M), summed log-probs (B, P)
    and solutions (B, P, n).
    """
    B = inst.size(0)
    P = n_starts or problem.n_starts(inst)
    cache = model.encode(problem.node_features(inst), pref)
    starts = torch.arange(P, device=inst.device).expand(B, P)
    state = problem.new_state(inst, starts)
    logp = torch.zeros(B, P, device=inst.device)
    while not state.done:
        log_probs = torch.log_softmax(model.logits(cache, state), dim=-1)
        if greedy:
            action = log_probs.argmax(-1)
        else:
            action = torch.distributions.Categorical(logits=log_probs).sample()
        logp = logp + log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        state.step(action)
    solution = state.solution()
    return problem.evaluate(inst, solution), logp, solution


@torch.no_grad()
def solve_sweep(model, problem, inst: torch.Tensor, prefs: torch.Tensor,
                combos: torch.Tensor | None = None, method: str = "ws",
                ideal: torch.Tensor | None = None, max_batch: int = 4096) -> torch.Tensor:
    """For every preference, greedy POMO (+ optional instance augmentation); keep the best
    scalarised solution per instance. Returns objectives (B, W, M).

    combos: (A, M) transform ids per objective (see augment.transforms); None = no augmentation.
    max_batch caps (augmentations x instances) per forward pass to bound GPU memory.
    """
    model.eval()
    B, M = inst.size(0), prefs.size(1)
    W = prefs.size(0)
    aug = augment(inst, combos) if combos is not None else inst.unsqueeze(0)  # (A, B, n, F)
    A = aug.size(0)
    rows = W * A * B  # every (preference, augmentation, instance) triple is one batch row
    objs_all = []
    for s in range(0, rows, max_batch):
        idx = torch.arange(s, min(s + max_batch, rows), device=inst.device)
        w_idx, rest = idx // (A * B), idx % (A * B)
        chunk = aug.reshape(A * B, *inst.shape[1:])[rest]
        objs, _, _ = rollout(model, problem, chunk, prefs[w_idx], greedy=True)
        objs_all.append(objs)
    P = objs_all[0].size(1)
    objs = torch.cat(objs_all).view(W, A, B, P, M).permute(2, 0, 1, 3, 4).reshape(B, W, A * P, M)
    score = scalarize(objs, prefs[None, :, None, :], problem.maximize, method, ideal)  # (B, W, A*P)
    best = score.argmax(dim=-1)
    return objs.gather(2, best[..., None, None].expand(B, W, 1, M)).squeeze(2)


def uniform_prefs(n_obj: int, n: int) -> torch.Tensor:
    """Evenly spread weight vectors: n points for 2 objectives (n=101 in the literature),
    a simplex lattice with `n` divisions for 3+ objectives (n=13 gives 105 for M=3)."""
    if n_obj == 2:
        a = torch.linspace(0, 1, n)
        return torch.stack([1 - a, a], dim=1)
    pts = []

    def rec(prefix, left, k):
        if k == 1:
            pts.append(prefix + [left])
            return
        for i in range(left + 1):
            rec(prefix + [i], left - i, k - 1)

    rec([], n, n_obj)
    return torch.tensor(pts, dtype=torch.float) / n
