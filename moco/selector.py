"""Per-instance augmentation selector: predict which transforms help, without decoding them.

For each transformed copy of an instance we take the policy encoder's node embeddings
(one encoder pass at the middle preference, no decoding), pool them, and let a small MLP
score the transform. The K-1 highest-scoring transforms plus the identity are then solved
with the full preference sweep.

Label of transform a on instance b: the HV gain of adding a to the identity,
HV({0, a}) - HV({0}), standardised within the instance (only the ranking matters).

Steps:
    # 1. labels + features for training instances (all 8**M transforms are decoded once)
    python -m moco.selector collect --ckpt runs/tsp2_n50/last.pt --n 50 --count 2000 --seed 7 \
        --out results/selector/tsp2_n50_train.pt
    # 2. features for the test set (rollouts reused from the aug_select cache)
    python -m moco.selector collect --ckpt runs/tsp2_n50/last.pt --n 50 --count 200 --seed 2024 \
        --objs results/augsel/tsp2_n50_objs.pt --out results/selector/tsp2_n50_test.pt
    # 3. train on 1, evaluate on 2
    python -m moco.selector fit --train results/selector/tsp2_n50_train.pt \
        --test results/selector/tsp2_n50_test.pt --out results/selector/tsp2_n50_fit.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from .aug_select import SubsetScorer
from .augment import all_combos, augment
from .benchmarks import N_PREFS, hv_points
from .evaluate import load_policy, test_instances
from .rollout import solve_sweep_per_aug, uniform_prefs


@torch.no_grad()
def encoder_features(model, problem, inst: torch.Tensor, combos: torch.Tensor, batch: int = 2048) -> torch.Tensor:
    """(B, n, F) -> (B, A, 2d): mean- and max-pooled encoder embeddings of each transformed copy."""
    model.eval()
    M = combos.size(1)
    aug = augment(inst, combos)  # (A, B, n, F)
    A, B = aug.shape[:2]
    flat = aug.reshape(A * B, *inst.shape[1:])
    pref = torch.full((1, M), 1.0 / M, device=inst.device)
    out = []
    for s in range(0, A * B, batch):
        x = flat[s:s + batch]
        h = model.encode(problem.node_features(x), pref.expand(x.size(0), M))["h"]
        out.append(torch.cat([h.mean(1), h.max(1).values], dim=-1))
    return torch.cat(out).view(A, B, -1).transpose(0, 1).contiguous()


def collect(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, problem, cfg = load_policy(args.ckpt, device)
    n, M = args.n or cfg["n"], cfg["n_obj"]
    prefs = uniform_prefs(M, N_PREFS[M])
    combos = all_combos(M).to(device)
    inst = test_instances(problem, M, n, args.count, args.seed, device, None)

    t0 = time.time()
    feats = encoder_features(model, problem, inst, combos).float().cpu()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_feat = time.time() - t0

    t_roll = None
    if args.objs and os.path.exists(args.objs):
        objs = torch.load(args.objs)
        assert objs.size(0) == args.count, "cached rollouts are for a different instance count"
    else:
        t0 = time.time()
        objs = []
        for s in range(0, args.count, args.chunk):  # chunks keep memory flat and allow progress output
            with torch.no_grad():
                objs.append(solve_sweep_per_aug(model, problem, inst[s:s + args.chunk], prefs.to(device), combos,
                                                cfg["scalarization"], max_batch=args.max_batch).float().cpu())
            print(f"rollouts {min(s + args.chunk, args.count)}/{args.count}  {time.time() - t0:.0f}s", flush=True)
        objs = torch.cat(objs)
        t_roll = time.time() - t0

    ref, ideal = hv_points(cfg["problem"], M, n)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"objs": objs, "feats": feats, "prefs": prefs, "ref": np.asarray(ref), "ideal": np.asarray(ideal),
                "maximize": problem.maximize, "method": cfg["scalarization"], "n": n, "seed": args.seed,
                "feature_seconds": t_feat, "rollout_seconds": t_roll}, args.out)
    print(f"saved {args.out}: features {t_feat:.1f}s" + (f", rollouts {t_roll:.0f}s" if t_roll else ""))


def scorer_of(d) -> SubsetScorer:
    return SubsetScorer(d["objs"].numpy(), d["prefs"].numpy(), d["ref"], d["ideal"], d["maximize"], d["method"])


def pair_gains(scorer: SubsetScorer) -> np.ndarray:
    """(B, A) HV gain of adding each transform to the identity (column 0 is 0)."""
    g = np.zeros((scorer.B, scorer.A))
    for b in range(scorer.B):
        base = scorer.hv(b, [0])
        for a in range(1, scorer.A):
            g[b, a] = scorer.hv(b, [0, a]) - base
    return g


def standardise(g: np.ndarray) -> np.ndarray:
    x = g[:, 1:]
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)


class Scorer(nn.Module):
    def __init__(self, f: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * f, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats (B, A, f) -> scores (B, A-1) for the non-identity transforms."""
        x = feats[:, 1:]
        x = torch.cat([x, x - feats[:, :1]], dim=-1)
        return self.net(x).squeeze(-1)


def train_scorer(feats, target, epochs: int, lr: float, seed: int, device, val_frac: float = 0.1):
    torch.manual_seed(seed)
    mu, sd = feats.mean((0, 1), keepdim=True), feats.std((0, 1), keepdim=True) + 1e-6
    x, y = ((feats - mu) / sd).to(device), torch.as_tensor(target, dtype=torch.float32, device=device)
    B = x.size(0)
    perm = torch.randperm(B)
    nv = max(1, int(B * val_frac))
    va, tr = perm[:nv].to(device), perm[nv:].to(device)
    net = Scorer(x.size(-1)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    best, best_state, log = -1.0, None, []
    for ep in range(epochs):
        net.train()
        for idx in tr[torch.randperm(len(tr), device=device)].split(64):
            p = net(x[idx])
            # listwise loss: match the softmax over transforms of prediction and label
            loss = -(torch.softmax(y[idx] * 2, -1) * torch.log_softmax(p, -1)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = net(x[va])
            corr = _spearman(p.cpu().numpy(), y[va].cpu().numpy())
        log.append({"epoch": ep + 1, "loss": float(loss.detach()), "val_spearman": corr})
        if corr > best:
            best, best_state = corr, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, (mu, sd), log


def _spearman(p: np.ndarray, y: np.ndarray) -> float:
    rp, ry = p.argsort(1).argsort(1).astype(float), y.argsort(1).argsort(1).astype(float)
    rp -= rp.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    return float(((rp * ry).sum(1) / np.sqrt((rp ** 2).sum(1) * (ry ** 2).sum(1) + 1e-12)).mean())


def fit(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, te = torch.load(args.train, weights_only=False), torch.load(args.test, weights_only=False)
    s_tr, s_te = scorer_of(tr), scorer_of(te)
    t0 = time.time()
    g_tr, g_te = pair_gains(s_tr), pair_gains(s_te)
    print(f"labels {time.time() - t0:.0f}s")

    net, (mu, sd), log = train_scorer(tr["feats"], standardise(g_tr), args.epochs, args.lr, args.seed, device)
    with torch.no_grad():
        pred = net(((te["feats"] - mu) / sd).to(device)).cpu().numpy()  # (B, A-1)
    test_spearman = _spearman(pred, standardise(g_te))

    ks = [int(k) for k in args.ks.split(",")]
    allb = range(s_te.B)
    base, full = s_te.mean_hv([0], allb), s_te.mean_hv(list(range(s_te.A)), allb)
    rng = np.random.default_rng(args.seed)

    def top(scores, b, k):
        return [0] + list(np.argsort(-scores[b])[: k - 1] + 1)

    rows = []
    for k in ks:
        rnd = np.mean([s_te.mean_hv([0] + list(rng.choice(np.arange(1, s_te.A), k - 1, replace=False)), allb)
                       for _ in range(args.n_random)])
        sel = np.mean([s_te.hv(b, top(pred, b, k)) for b in allb])
        pair_oracle = np.mean([s_te.hv(b, top(g_te[:, 1:], b, k)) for b in allb])
        rows.append({"k": k, "random": float(rnd), "selector": float(sel), "pair_oracle": float(pair_oracle)})
    for r in rows:
        for key in ("random", "selector", "pair_oracle"):
            r[key + "_frac"] = (r[key] - base) / (full - base)

    result = {"base_hv": base, "full_hv": full, "test_spearman": test_spearman,
              "best_val_spearman": max(x["val_spearman"] for x in log), "rows": rows, "train_log": log,
              "feature_seconds_test": te["feature_seconds"], "n_train": s_tr.B, "n_test": s_te.B}
    print(f"no-aug {base:.5f}  full {full:.5f}  spearman val {result['best_val_spearman']:.3f} test {test_spearman:.3f}")
    print(f"feature extraction for the test set: {te['feature_seconds']:.1f}s")
    for r in rows:
        print(f"K={r['k']:>2}  random {r['random_frac']:.0%}  selector {r['selector_frac']:.0%}  "
              f"top-K by true pair gain {r['pair_oracle_frac']:.0%}")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--ckpt", required=True)
    c.add_argument("--n", type=int)
    c.add_argument("--count", type=int, default=2000)
    c.add_argument("--seed", type=int, default=7)
    c.add_argument("--objs", help="reuse cached per-transform rollouts (B, W, A, M)")
    c.add_argument("--chunk", type=int, default=100)
    c.add_argument("--max-batch", type=int, default=4096)
    c.add_argument("--out", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--train", required=True)
    f.add_argument("--test", required=True)
    f.add_argument("--ks", default="2,4,8,16")
    f.add_argument("--epochs", type=int, default=60)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--n-random", type=int, default=20)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out")
    args = ap.parse_args(argv)
    collect(args) if args.cmd == "collect" else fit(args)


if __name__ == "__main__":
    main()
