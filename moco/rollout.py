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
def solve_sweep_per_aug(model, problem, inst: torch.Tensor, prefs: torch.Tensor,
                        combos: torch.Tensor | None = None, method: str = "ws",
                        ideal: torch.Tensor | None = None, max_batch: int = 4096) -> torch.Tensor:
    """Greedy POMO for every (instance, preference, augmentation); keep the best scalarised
    start per row. Returns objectives (B, W, A, M) with A = 1 when combos is None.

    combos: (A, M) transform ids per objective (see augment.transforms).
    max_batch caps (preferences x augmentations x instances) per forward pass to bound GPU memory.
    """
    model.eval()
    B, M = inst.size(0), prefs.size(1)
    W = prefs.size(0)
    aug = augment(inst, combos) if combos is not None else inst.unsqueeze(0)  # (A, B, n, F)
    A = aug.size(0)
    flat = aug.reshape(A * B, *inst.shape[1:])
    rows = W * A * B  # every (preference, augmentation, instance) triple is one batch row
    best_all = []
    for s in range(0, rows, max_batch):
        idx = torch.arange(s, min(s + max_batch, rows), device=inst.device)
        w = prefs[idx // (A * B)]
        objs, _, _ = rollout(model, problem, flat[idx % (A * B)], w, greedy=True)  # (R, P, M)
        score = scalarize(objs, w[:, None, :], problem.maximize, method, ideal)  # (R, P)
        best = score.argmax(dim=-1)
        best_all.append(objs.gather(1, best[:, None, None].expand(-1, 1, M)).squeeze(1))
    return torch.cat(best_all).view(W, A, B, M).permute(2, 0, 1, 3)


def solve_sweep(model, problem, inst: torch.Tensor, prefs: torch.Tensor,
                combos: torch.Tensor | None = None, method: str = "ws",
                ideal: torch.Tensor | None = None, max_batch: int = 4096) -> torch.Tensor:
    """For every preference, greedy POMO (+ optional instance augmentation); keep the best
    scalarised solution per instance. Returns objectives (B, W, M)."""
    objs = solve_sweep_per_aug(model, problem, inst, prefs, combos, method, ideal, max_batch)
    return reduce_augs(objs, prefs, problem.maximize, method, ideal)


def reduce_augs(objs: torch.Tensor, prefs: torch.Tensor, maximize: bool, method: str = "ws",
                ideal: torch.Tensor | None = None) -> torch.Tensor:
    """objs (B, W, A, M) -> (B, W, M): the best scalarised augmentation per preference."""
    B, W, A, M = objs.shape
    score = scalarize(objs, prefs[None, :, None, :], maximize, method, ideal)  # (B, W, A)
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
