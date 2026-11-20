"""FSBO deep-kernel, multi-task warm start for the quadratic initializer study.

Based on Sections 4 and 6 of Wistuba & Grabocka (ICLR 2021),
https://arxiv.org/abs/2101.07667. This module is an independent implementation.
The comparison arm uses the paper's warm start and keeps the existing GP-UCB
continuation fixed; it is therefore called FSBO_WS, not full FSBO BO.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .compare_branin_initializations import source_data
from .config import load_config
from .steps import _scaled, run_bo
from .task_splits import task_name


class DeepKernelGP(nn.Module):
    """Shared two-layer feature map with exact RBF GP marginal likelihood."""

    def __init__(self, dimension: int = 3):
        super().__init__()
        self.feature = nn.Sequential(nn.Linear(dimension, 128), nn.ReLU(),
                                     nn.Linear(128, 128), nn.ReLU())
        self.log_lengthscale = nn.Parameter(torch.tensor(0.0))
        self.log_outputscale = nn.Parameter(torch.tensor(0.0))
        self.log_noise = nn.Parameter(torch.tensor(-4.0))
        self.mean = nn.Parameter(torch.tensor(0.5))

    def kernel(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        z_left, z_right = self.feature(left), self.feature(right)
        distance = torch.cdist(z_left, z_right).square()
        return self.log_outputscale.exp() * torch.exp(
            -0.5 * distance / self.log_lengthscale.exp().square())

    def likelihood_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        covariance = self.kernel(x, x)
        covariance = covariance + (self.log_noise.exp() + 1e-5) * torch.eye(
            len(x), dtype=x.dtype, device=x.device)
        chol = torch.linalg.cholesky(covariance)
        centered = (y - self.mean).unsqueeze(-1)
        alpha = torch.cholesky_solve(centered, chol)
        return (0.5 * (centered.T @ alpha).squeeze()
                + torch.log(torch.diagonal(chol)).sum()
                + 0.5 * len(x) * np.log(2 * np.pi)) / len(x)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, y: torch.Tensor,
                query: torch.Tensor, batch: int = 1024) -> np.ndarray:
        covariance = self.kernel(x, x)
        covariance = covariance + (self.log_noise.exp() + 1e-5) * torch.eye(
            len(x), dtype=x.dtype, device=x.device)
        chol = torch.linalg.cholesky(covariance)
        alpha = torch.cholesky_solve((y - self.mean).unsqueeze(-1), chol)
        result = []
        for part in query.split(batch):
            result.append((self.mean + self.kernel(part, x) @ alpha).squeeze(-1).cpu().numpy())
        return np.concatenate(result)


def normalized_sources(data):
    sources = []
    for _, x, score in data:
        x = _scaled(x, "quadratic")
        lo, hi = float(np.min(score)), float(np.max(score))
        y = (score - lo) / max(hi - lo, 1e-12)
        sources.append((torch.as_tensor(x, dtype=torch.float32),
                        torch.as_tensor(y, dtype=torch.float32)))
    return sources


def meta_train(model: DeepKernelGP, sources, steps: int, batch_size: int,
               seed: int, lr: float = 1e-3) -> None:
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for step in range(steps):
        x, y = sources[int(rng.integers(len(sources)))]
        ids = rng.choice(len(x), min(batch_size, len(x)), replace=False)
        # Random affine label scaling is the augmentation used for FSBO transfer.
        scale = float(rng.uniform(0.5, 1.5))
        shift = float(rng.uniform(-0.25, 0.25))
        optimizer.zero_grad()
        loss = model.likelihood_loss(x[ids], y[ids] * scale + shift)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            model.log_lengthscale.clamp_(-5, 5)
            model.log_outputscale.clamp_(-7, 5)
            model.log_noise.clamp_(-10, 0)
        if (step + 1) % 1000 == 0 or step + 1 == steps:
            print(f"[FSBO] meta step {step + 1}/{steps}: NLL={loss.item():.4f}", flush=True)


def warm_start(model: DeepKernelGP, sources, count: int, seed: int,
               candidates: int, generations: int, population_size: int = 64) -> np.ndarray:
    """Evolve a set maximizing summed source-task best predicted normalized score."""
    rng = np.random.default_rng(seed)
    observed = torch.cat([x for x, _ in sources]).numpy()
    bank = np.concatenate([observed, rng.uniform(0, 1, (candidates, 3))])
    bank = np.unique(bank, axis=0)
    query = torch.as_tensor(bank, dtype=torch.float32)
    model.eval()
    predictions = np.stack([model.predict(x, y, query) for x, y in sources])
    predictions = (predictions - predictions.min(axis=1, keepdims=True)) / np.maximum(
        np.ptp(predictions, axis=1, keepdims=True), 1e-12)
    # The paper initializes from exp(-minimum normalized loss across tasks).
    logits = predictions.max(axis=0)
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    if len(bank) < count:
        raise ValueError("candidate bank smaller than initial design")

    def quality(indices):
        return float(predictions[:, indices].max(axis=1).sum())

    population = [rng.choice(len(bank), count, replace=False, p=probabilities)
                  for _ in range(population_size)]
    scores = np.array([quality(p) for p in population])
    for _ in range(generations):
        parents = rng.choice(np.argsort(scores)[-max(2, population_size // 4):], 2,
                             replace=True)
        if rng.random() < 0.5:
            child = population[int(parents[0])].copy()
        else:
            combined = np.unique(np.concatenate([population[int(p)] for p in parents]))
            child = rng.choice(combined, min(count, len(combined)), replace=False)
            if len(child) < count:
                child = np.concatenate([child, rng.choice(len(bank), count - len(child),
                                                          replace=False, p=probabilities)])
        replace = int(rng.integers(count))
        for _ in range(20):
            proposal = int(rng.choice(len(bank), p=probabilities))
            if proposal not in child:
                child[replace] = proposal
                break
        score = quality(child)
        worst = int(np.argmin(scores))
        if score > scores[worst]:
            population[worst], scores[worst] = child, score
    best = bank[population[int(np.argmax(scores))]]
    return 20.0 * best - 10.0


def main() -> None:
    parser = argparse.ArgumentParser(description="FSBO deep-kernel warm start for quadratic")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--milestone", type=int, default=30)
    parser.add_argument("--meta-steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--evolution-steps", type=int, default=100000)
    parser.add_argument("--candidates", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=1203)
    parser.add_argument("--init-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg.objective != "quadratic":
        raise ValueError("this FSBO warm-start arm supports the quadratic config")
    if args.meta_steps < 1 or args.evolution_steps < 0 or args.candidates < cfg.init_size:
        raise ValueError("invalid training or evolution budget")
    args.output.mkdir(parents=True, exist_ok=True)
    source = source_data(args.source_run, args.milestone)
    sources = normalized_sources(source)
    torch.manual_seed(args.seed)
    model = DeepKernelGP()
    checkpoint = args.output / "fsbo_ws.pt"
    design_path = args.output / "initial_points.json"
    if checkpoint.exists() and design_path.exists():
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        points = np.asarray(json.loads(design_path.read_text()), dtype=float)
    else:
        meta_train(model, sources, args.meta_steps, args.batch_size, args.seed)
        points = warm_start(model, sources, cfg.init_size, args.seed,
                            args.candidates, args.evolution_steps)
        torch.save(model.state_dict(), checkpoint)
        design_path.write_text(json.dumps(points.tolist(), indent=2))
        (args.output / "metadata.json").write_text(json.dumps({
            "method": "FSBO_WS", "paper": "Wistuba and Grabocka, ICLR 2021, Sections 4 and 6",
            "source_run": str(args.source_run), "source_tasks": args.milestone,
            "meta_steps": args.meta_steps, "evolution_steps": args.evolution_steps,
            "candidate_bank_random": args.candidates, "seed": args.seed,
            "downstream": "fixed GP-UCB from synthetic_experiment.steps.run_bo",
            "heldout_labels_used_for_training": False,
        }, indent=2))
    for index, t in enumerate(cfg.heldout_task_values):
        path = args.output / "heldout" / "FSBO_WS" / f"{task_name(index)}.csv"
        if path.exists() and not args.init_only and len(pd.read_csv(path)) == cfg.init_size:
            path.unlink()
        run_bo(cfg, t, path, seed=cfg.bo_seed + 100000 + index,
               initial_x=points, max_bo_steps=0 if args.init_only else None)
    print(f"[FSBO] saved warm start and heldout trajectories to {args.output}")


if __name__ == "__main__":
    main()
