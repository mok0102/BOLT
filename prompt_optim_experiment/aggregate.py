"""Heldout best-so-far curves and BOLT-versus-random summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ExperimentConfig, task_split
from .heldout_eval import arms


def build_summary(cfg: ExperimentConfig) -> pd.DataFrame:
    _, heldout = task_split(cfg)
    records = []
    for arm in arms(cfg):
        for task_id in heldout:
            path = cfg.heldout_dir / arm / f"{task_id}.csv"
            if not path.exists():
                raise FileNotFoundError(f"Complete heldout evaluation before aggregation: {path}")
            frame = pd.read_csv(path)
            scores = frame.train_y.to_numpy(dtype=float)
            if len(scores) != cfg.init_size + cfg.oracle_budget:
                raise ValueError(f"Incomplete heldout trajectory: {path}")
            for k in range(cfg.oracle_budget + 1):
                if len(scores) < cfg.init_size + k:
                    break
                records.append({"arm": arm, "task_id": task_id, "bo_step": k,
                                "oracle_calls": cfg.init_size + k,
                                "best_score": float(np.max(scores[:cfg.init_size + k])),
                                "trajectory_path": str(path)})
    per_task = pd.DataFrame(records)
    if per_task.empty:
        raise ValueError("No completed heldout trajectories found")
    cfg.aggregate_dir.mkdir(parents=True, exist_ok=True)
    per_task.to_csv(cfg.aggregate_dir / "heldout_per_task.csv", index=False)
    baseline = per_task[per_task.arm == "STBO"][["task_id", "bo_step", "best_score"]].rename(
        columns={"best_score": "stbo_best_score"})
    per_task = per_task.merge(baseline, on=["task_id", "bo_step"], how="left")
    per_task["paired_improvement"] = per_task.best_score - per_task.stbo_best_score
    summary = per_task.groupby(["arm", "bo_step"], as_index=False).agg(
        mean_best_score=("best_score", "mean"),
        sem_best_score=("best_score", "sem"),
        mean_paired_improvement=("paired_improvement", "mean"),
        num_tasks=("task_id", "nunique"),
    )
    summary.to_csv(cfg.aggregate_dir / "summary.csv", index=False)
    return summary


def plot_summary(cfg: ExperimentConfig) -> None:
    import matplotlib.pyplot as plt

    summary = build_summary(cfg)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for arm, frame in summary.groupby("arm", sort=False):
        x = frame.bo_step.to_numpy()
        y = frame.mean_best_score.to_numpy()
        sem = frame.sem_best_score.fillna(0).to_numpy()
        ax.plot(x, y, label=f"{arm} (n={int(frame.num_tasks.min())})")
        ax.fill_between(x, y - sem, y + sem, alpha=0.18)
    ax.set(xlabel="GP-BO steps after initialization", ylabel="Mean best-so-far log reward")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.aggregate_dir / "heldout_best.png", dpi=180)
    plt.close(fig)
