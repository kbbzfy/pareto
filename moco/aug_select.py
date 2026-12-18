"""How much of the full-augmentation gain can K transforms recover?

Runs the policy once under all 8**M transforms, stores the per-transform solutions, then
compares ways of choosing K of them (the identity is always included):

  random    K random transforms, averaged over draws (same as `evaluate --aug K`)
  fixed     one subset for every instance, chosen greedily on a held-out half of the
            instances and scored on the other half (and vice versa)
  oracle    a subset per instance, chosen greedily with that instance's own HV;
            an upper bound for any per-instance selector
  probeP    a real per-instance selector: all transforms on only P preferences, pick K
            greedily from that probe, then the full sweep with those K

Example:
    python -m moco.aug_select --ckpt runs/tsp2_n50/last.pt --n 50 --out results/augsel/tsp2_n50.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from .augment import all_combos
from .benchmarks import N_PREFS, hv_points
from .evaluate import load_policy, test_instances
from .pareto import normalized_hv
from .rollout import scalarize, solve_sweep_per_aug, uniform_prefs


def _normalized_hv_2d(pts, ref, ideal, maximize: bool) -> float:
    """Same value as pareto.normalized_hv for two objectives, vectorised for speed."""
    pts, ref, ideal = (np.asarray(a, dtype=float) for a in (pts, ref, ideal))
    if maximize:
        pts, ref, ideal = -pts, -ref, -ideal
    pts = pts[(pts < ref).all(axis=1)]
    if len(pts) == 0:
        return 0.0
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    y = np.minimum.accumulate(pts[:, 1])
    x_next = np.append(pts[1:, 0], ref[0])
    return float(((x_next - pts[:, 0]) * (ref[1] - y)).sum() / np.prod(ref - ideal))


class SubsetScorer:
    """HV of each instance when only a subset of transforms is used."""

    def __init__(self, objs: np.ndarray, prefs: np.ndarray, ref, ideal, maximize: bool, method="ws"):
        self.objs = objs  # (B, W, A, M)
        self.score = scalarize(torch.from_numpy(objs), torch.from_numpy(prefs)[None, :, None, :],
                               maximize, method).numpy()  # (B, W, A)
        self.ref, self.ideal, self.maximize = ref, ideal, maximize
        self.B, self.W, self.A, _ = objs.shape

    def hv(self, b: int, subset, pref_idx=None) -> float:
        """HV of instance b using transforms `subset` (and only preferences `pref_idx`, if given)."""
        subset = np.asarray(subset)
        w = np.arange(self.W) if pref_idx is None else np.asarray(pref_idx)
        pick = subset[self.score[b][w][:, subset].argmax(axis=1)]  # best transform per preference
        pts = self.objs[b, w, pick]
        if pts.shape[1] == 2:
            return _normalized_hv_2d(pts, self.ref, self.ideal, self.maximize)
        return normalized_hv(pts, self.ref, self.ideal, self.maximize)

    def union_hv(self, b: int, subset) -> float:
        pts = self.objs[b][:, np.asarray(subset)].reshape(-1, self.objs.shape[-1])
        if pts.shape[1] == 2:
            return _normalized_hv_2d(pts, self.ref, self.ideal, self.maximize)
        return normalized_hv(pts, self.ref, self.ideal, self.maximize)

    def mean_hv(self, subset, instances) -> float:
        return float(np.mean([self.hv(b, subset) for b in instances]))

    def greedy(self, instances, k_max: int, pref_idx=None) -> list[int]:
        """Forward selection from the identity, maximising mean HV over `instances`
        (measured on preferences `pref_idx` only, if given)."""
        chosen = [0]
        while len(chosen) < k_max:
            rest = [a for a in range(self.A) if a not in chosen]
            gains = [np.mean([self.hv(b, chosen + [a], pref_idx) for b in instances]) for a in rest]
            chosen.append(rest[int(np.argmax(gains))])
        return chosen


def run(scorer: SubsetScorer, ks, n_random: int, seed: int, probes=(3, 5, 11)) -> dict:
    B, A = scorer.B, scorer.A
    allb = range(B)
    base = scorer.mean_hv([0], allb)
    full = scorer.mean_hv(list(range(A)), allb)
    # HV of every solution found under every transform (non-dominated union instead of the
    # best weighted sum per preference): how much the usual reduction leaves on the table
    union = float(np.mean([scorer.union_hv(b, list(range(A))) for b in allb]))
    base_union = float(np.mean([scorer.union_hv(b, [0]) for b in allb]))
    rng = np.random.default_rng(seed)
    k_max = max(ks)

    # random subsets
    random_hv = {}
    for k in ks:
        vals = [scorer.mean_hv([0] + list(rng.choice(np.arange(1, A), k - 1, replace=False)), allb)
                for _ in range(n_random)]
        random_hv[k] = (float(np.mean(vals)), float(np.std(vals)))

    # fixed subset, two-fold: choose on one half, score on the other
    perm = rng.permutation(B)
    halves = [perm[: B // 2], perm[B // 2:]]
    fixed_orders = [scorer.greedy(h, k_max) for h in halves]
    fixed_hv = {}
    for k in ks:
        tot = sum(scorer.mean_hv(fixed_orders[i][:k], halves[1 - i]) * len(halves[1 - i]) for i in range(2))
        fixed_hv[k] = tot / B

    # per-instance oracle
    oracle_orders = [scorer.greedy([b], k_max) for b in allb]
    oracle_hv = {k: float(np.mean([scorer.hv(b, oracle_orders[b][:k]) for b in allb])) for k in ks}

    # probe selector (a real, non-oracle method): run all transforms on only p evenly spaced
    # preferences, pick each instance's K transforms greedily from that cheap probe, then
    # solve the full preference sweep with those K. Probe cost = A * p rollouts per instance.
    probe_hv = {}
    for p in probes:
        pidx = np.round(np.linspace(0, scorer.W - 1, p)).astype(int)
        orders = [scorer.greedy([b], k_max, pidx) for b in allb]
        for k in ks:
            probe_hv[(p, k)] = float(np.mean([scorer.hv(b, orders[b][:k]) for b in allb]))

    def frac(v):
        return (v - base) / (full - base) if full > base else float("nan")

    rows = [{"k": k, "random": random_hv[k][0], "random_std": random_hv[k][1], "fixed": fixed_hv[k],
             "oracle": oracle_hv[k], "random_frac": frac(random_hv[k][0]), "fixed_frac": frac(fixed_hv[k]),
             "oracle_frac": frac(oracle_hv[k]),
             **{f"probe{p}": probe_hv[(p, k)] for p in probes},
             **{f"probe{p}_frac": frac(probe_hv[(p, k)]) for p in probes},
             # rollout cost relative to no augmentation, counting the probe pass
             **{f"probe{p}_cost": k + scorer.A * p / scorer.W for p in probes}} for k in ks]
    counts = np.bincount(np.concatenate([o[1:] for o in oracle_orders]), minlength=A)
    return {"base_hv": base, "full_hv": full, "base_union_hv": base_union, "full_union_hv": union,
            "probes": list(probes), "rows": rows,
            "fixed_orders": [list(map(int, o)) for o in fixed_orders],
            "oracle_pick_counts": counts.tolist()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int)
    ap.add_argument("--n-instances", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--ks", default="1,2,4,8,16")
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--max-batch", type=int, default=4096)
    ap.add_argument("--cache", help="where to keep the per-transform solutions (.pt)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    model, problem, cfg = load_policy(args.ckpt, device)
    n, M = args.n or cfg["n"], cfg["n_obj"]
    prefs = uniform_prefs(M, N_PREFS[M])
    ref, ideal = hv_points(cfg["problem"], M, n)

    t0 = time.time()
    if args.cache and os.path.exists(args.cache):
        objs = torch.load(args.cache)
    else:
        inst = test_instances(problem, M, n, args.n_instances, args.seed, device, None)
        with torch.no_grad():
            objs = solve_sweep_per_aug(model, problem, inst, prefs.to(device), all_combos(M).to(device),
                                       cfg["scalarization"], max_batch=args.max_batch).float().cpu()
        if args.cache:
            os.makedirs(os.path.dirname(args.cache) or ".", exist_ok=True)
            torch.save(objs, args.cache)
    t_roll = time.time() - t0

    scorer = SubsetScorer(objs.numpy(), prefs.numpy(), ref, ideal, problem.maximize, cfg["scalarization"])
    t0 = time.time()
    result = run(scorer, [int(k) for k in args.ks.split(",")], args.n_random, args.seed)
    result.update({"ckpt": args.ckpt, "n": n, "n_instances": scorer.B, "rollout_seconds": t_roll,
                   "select_seconds": time.time() - t0})

    print(f"n={n}  no-aug {result['base_hv']:.5f}  full {result['full_hv']:.5f}  "
          f"(non-dominated union: no-aug {result['base_union_hv']:.5f}  full {result['full_union_hv']:.5f})")
    print("fraction of the full-augmentation gain; probeP cost in no-aug rollouts in brackets")
    for r in result["rows"]:
        probe = "  ".join(f"probe{p} {r[f'probe{p}_frac']:.0%} [{r[f'probe{p}_cost']:.1f}]"
                          for p in result["probes"])
        print(f"K={r['k']:>2}  random {r['random_frac']:.0%}  fixed {r['fixed_frac']:.0%}  "
              f"oracle {r['oracle_frac']:.0%}  {probe}")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
