"""Evaluate a trained policy: preference sweep, optional instance augmentation, hypervolume.

Example:
    python -m moco.evaluate --ckpt runs/tsp2_n20/last.pt --n-instances 200 --aug all
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from .augment import all_combos, random_combos
from .benchmarks import N_PREFS, hv_points
from .models import Policy
from .pareto import normalized_hv
from .problems import make_problem
from .rollout import solve_sweep, uniform_prefs


def load_policy(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    problem = make_problem(cfg["problem"], cfg["n_obj"])
    model = Policy(problem.node_dim, cfg["n_obj"], cfg["problem"], d=cfg["d"], heads=cfg["heads"],
                   layers=cfg["layers"], ff=cfg["ff"], clip=cfg["clip"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model, problem, cfg


def test_instances(problem, n_obj: int, n: int, count: int, seed: int, device, path: str | None):
    if path:
        return torch.load(path, map_location=device)[:count].float()
    g = torch.Generator(device="cpu").manual_seed(seed)
    return problem.generate(count, n, device="cpu", generator=g).to(device)


def evaluate(model, problem, inst, n_obj: int, prefs, combos, ref, ideal, method="ws", max_batch=4096) -> dict:
    if inst.is_cuda:
        torch.cuda.synchronize()
    t0 = time.time()
    objs = solve_sweep(model, problem, inst, prefs, combos, method, max_batch=max_batch)
    if inst.is_cuda:
        torch.cuda.synchronize()
    seconds = time.time() - t0
    objs = objs.float().cpu().numpy()
    hvs = [normalized_hv(o, ref, ideal, problem.maximize) for o in objs]
    return {"hv": float(np.mean(hvs)), "hv_std": float(np.std(hvs)), "seconds": seconds,
            "n_instances": len(objs), "n_prefs": len(prefs), "n_aug": 1 if combos is None else len(combos)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, help="problem size (default: training size)")
    ap.add_argument("--n-instances", type=int, default=200)
    ap.add_argument("--data", help="optional .pt test set (B, n, F)")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--aug", default="none",
                    help="none, all (8**M transforms), or an integer k: k random transforms incl. identity")
    ap.add_argument("--aug-seed", type=int, default=0, help="seed for picking random transforms")
    ap.add_argument("--max-batch", type=int, default=4096)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", help="write the result as JSON")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    model, problem, cfg = load_policy(args.ckpt, device)
    n, M = args.n or cfg["n"], cfg["n_obj"]
    inst = test_instances(problem, M, n, args.n_instances, args.seed, device, args.data)
    prefs = uniform_prefs(M, N_PREFS[M]).to(device)
    if args.aug == "none":
        combos = None
    elif args.aug == "all":
        combos = all_combos(M).to(device)
    else:
        combos = random_combos(M, int(args.aug), args.aug_seed).to(device)
    ref, ideal = hv_points(cfg["problem"], M, n)
    # evaluate at the precision the model was trained with
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.get("amp", False) and device.type == "cuda"):
        result = evaluate(model, problem, inst, M, prefs, combos, ref, ideal, cfg["scalarization"], args.max_batch)
    result.update({"ckpt": args.ckpt, "problem": cfg["problem"], "n_obj": M, "n": n, "aug": args.aug,
                   "aug_seed": args.aug_seed if args.aug not in ("none", "all") else None})
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
