"""Weighted-sum heuristic baselines for sanity checks (not the literature's WS-LKH / WS-DP).

Bi/Tri-TSP: for each weight vector, nearest neighbour + 2-opt on the weighted distance matrix.
Bi-KP: for each weight vector, greedy by weighted value / weight ratio.
Stronger reference solvers (WS-LKH, WS-DP, NSGA-II, MOEA/D) are added in the baseline stage.

Example:
    python -m baselines.ws_local_search --problem tsp --n-obj 2 --n 20 --n-instances 20
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from moco.benchmarks import N_PREFS, hv_points
from moco.pareto import normalized_hv
from moco.problems import make_problem
from moco.rollout import uniform_prefs


def tsp_weighted(coords: np.ndarray, w: np.ndarray) -> np.ndarray:
    n, M = coords.shape[0], len(w)
    xy = coords.reshape(n, M, 2)
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1)  # (n, n, M)
    D = (dist * w).sum(-1)
    tour = [0]
    left = set(range(1, n))
    while left:
        nxt = min(left, key=lambda j: D[tour[-1], j])
        tour.append(nxt)
        left.remove(nxt)
    tour = np.array(tour)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b, c, d = tour[i - 1], tour[i], tour[j], tour[(j + 1) % n]
                if D[a, c] + D[b, d] < D[a, b] + D[c, d] - 1e-10:
                    tour[i:j + 1] = tour[i:j + 1][::-1]
                    improved = True
    return np.array([dist[tour, np.roll(tour, -1), m].sum() for m in range(M)])


def kp_greedy(items: np.ndarray, w: np.ndarray, capacity: float) -> np.ndarray:
    values, weight = items[:, :-1], items[:, -1]
    order = np.argsort(-(values @ w) / weight)
    load, total = 0.0, np.zeros(values.shape[1])
    for i in order:
        if load + weight[i] <= capacity:
            load += weight[i]
            total += values[i]
    return total


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problem", choices=["tsp", "kp"], required=True)
    ap.add_argument("--n-obj", type=int, default=2)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--n-instances", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args(argv)

    prob = make_problem(args.problem, args.n_obj)
    g = torch.Generator().manual_seed(args.seed)
    inst = prob.generate(args.n_instances, args.n, generator=g).numpy()
    prefs = uniform_prefs(args.n_obj, N_PREFS[args.n_obj]).numpy()
    ref, ideal = hv_points(args.problem, args.n_obj, args.n)
    t0, hvs = time.time(), []
    for x in inst:
        if args.problem == "tsp":
            objs = np.array([tsp_weighted(x, w) for w in prefs])
        else:
            objs = np.array([kp_greedy(x, w, prob.cap(args.n)) for w in prefs])
        hvs.append(normalized_hv(objs, ref, ideal, prob.maximize))
    print(json.dumps({"method": "ws-2opt" if args.problem == "tsp" else "ws-greedy", "hv": float(np.mean(hvs)),
                      "seconds": time.time() - t0, "n_instances": len(inst)}, indent=2))


if __name__ == "__main__":
    main()
