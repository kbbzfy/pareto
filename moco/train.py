"""Train a preference-conditioned POMO policy with REINFORCE and a shared (POMO) baseline.

Example:
    python -m moco.train --config experiments/configs/tsp2_n20.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .models import Policy
from .problems import make_problem
from .rollout import rollout, scalarize

DEFAULTS = {
    "problem": "tsp", "n_obj": 2, "n": 20,
    "epochs": 200, "episodes_per_epoch": 100_000, "batch_size": 64,
    "lr": 1e-4, "weight_decay": 1e-6, "scalarization": "ws", "pref_alpha": 1.0,
    "d": 128, "heads": 8, "layers": 6, "ff": 512, "clip": 10.0,
    "grad_clip": None, "amp": False, "seed": 1234, "device": "auto",
    "out_dir": "runs/default", "save_every": 10,
}


def load_config(path: str | None, overrides: list[str]) -> dict:
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(yaml.safe_load(Path(path).read_text()) or {})
    for item in overrides:
        key, _, value = item.partition("=")
        if key not in DEFAULTS:
            raise KeyError(f"unknown config key {key!r}")
        cfg[key] = yaml.safe_load(value)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build_model(cfg: dict, problem) -> Policy:
    return Policy(problem.node_dim, cfg["n_obj"], cfg["problem"], d=cfg["d"], heads=cfg["heads"],
                  layers=cfg["layers"], ff=cfg["ff"], clip=cfg["clip"])


def train_step(model, problem, cfg, optimizer, scaler, device) -> dict:
    B, M = cfg["batch_size"], cfg["n_obj"]
    inst = problem.generate(B, cfg["n"], device=device)
    pref = torch.distributions.Dirichlet(torch.full((M,), float(cfg["pref_alpha"]))).sample().to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg["amp"] and device.type == "cuda"):
        objs, logp, _ = rollout(model, problem, inst, pref.expand(B, M), greedy=False)
    ideal = objs.detach().amin(dim=1, keepdim=True) if not problem.maximize else objs.detach().amax(dim=1, keepdim=True)
    reward = scalarize(objs.float(), pref, problem.maximize, cfg["scalarization"], ideal=ideal)
    advantage = reward - reward.mean(dim=1, keepdim=True)
    loss = -(advantage * logp.float()).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if cfg["grad_clip"]:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
    optimizer.step()
    return {"loss": loss.item(), "reward": reward.max(dim=1).values.mean().item()}


def rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict | None, seed: int, epoch: int) -> None:
    """Restore the random streams saved with a checkpoint, so a resumed run continues the same
    data stream. Checkpoints without saved state get a fresh seed derived from the epoch,
    so resumed epochs never replay the instances of epoch 1."""
    if state is None:
        set_seed(seed + epoch)
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def save(path: Path, model, optimizer, cfg, epoch: int) -> None:
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": cfg,
                "epoch": epoch, "rng": rng_state()}, path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    ap.add_argument("--resume", help="checkpoint to resume from")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    device = pick_device(cfg["device"])
    problem = make_problem(cfg["problem"], cfg["n_obj"])
    model = build_model(cfg, problem).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        restore_rng(ckpt.get("rng"), cfg["seed"], ckpt["epoch"])

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    log_path = out / "train_log.csv"
    new_log = not log_path.exists() or start_epoch == 1
    log = open(log_path, "w" if new_log else "a", newline="")
    writer = csv.writer(log)
    if new_log:
        writer.writerow(["epoch", "loss", "best_reward", "seconds"])
    print(f"device={device} params={sum(p.numel() for p in model.parameters()):,}")

    steps = math.ceil(cfg["episodes_per_epoch"] / cfg["batch_size"])
    for epoch in range(start_epoch, cfg["epochs"] + 1):
        model.train()
        t0, losses, rewards = time.time(), [], []
        for _ in range(steps):
            stats = train_step(model, problem, cfg, optimizer, None, device)
            losses.append(stats["loss"])
            rewards.append(stats["reward"])
        row = [epoch, float(np.mean(losses)), float(np.mean(rewards)), round(time.time() - t0, 1)]
        writer.writerow(row)
        log.flush()
        print(f"epoch {epoch}: loss={row[1]:.4f} reward={row[2]:.4f} time={row[3]}s", flush=True)
        if epoch % cfg["save_every"] == 0 or epoch == cfg["epochs"]:
            save(out / f"epoch-{epoch}.pt", model, optimizer, cfg, epoch)
            save(out / "last.pt", model, optimizer, cfg, epoch)
    log.close()


if __name__ == "__main__":
    main()
