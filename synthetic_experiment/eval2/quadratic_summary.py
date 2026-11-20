"""Summarize quadratic heldout regret and paired BOLT/ORPT differences."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from synthetic_experiment.config import load_config
from synthetic_experiment.quadratic import QuadraticTask


def generate(config: Path, run_dir: Path, out_dir: Path,
             baseline_run_dir: Path | None = None,
             stbo_run_dir: Path | None = None,
             allow_incomplete_baselines: bool = False) -> tuple[Path, Path]:
    cfg = load_config(config)
    if cfg.objective != "quadratic":
        raise ValueError("quadratic_summary requires objective: quadratic")
    checkpoints = sorted(set(cfg.table_k_checkpoints or [0, cfg.oracle_budget]))
    rows = []
    arms = ["STBO"] + [f"{method}-{m}" for m in cfg.milestones for method in ("BOLT", "ORPT")]
    if baseline_run_dir is not None:
        arms += [f"POGPE-{cfg.milestones[-1]}", f"OptFormer-{cfg.milestones[-1]}", "LLAMBO"]
    if allow_incomplete_baselines:
        completed = []
        for arm in arms:
            arm_run_dir = (stbo_run_dir if arm == "STBO" and stbo_run_dir is not None else
                           baseline_run_dir if arm.startswith(("POGPE-", "OptFormer-")) or arm == "LLAMBO" else
                           run_dir)
            paths = [arm_run_dir / "heldout" / arm / f"task_{i:04d}.csv"
                     for i in range(cfg.num_heldout_tasks)]
            if all(path.exists() and len(pd.read_csv(path)) == cfg.init_size + cfg.oracle_budget
                   for path in paths):
                completed.append(arm)
        arms = completed
    for arm in arms:
        for task_index, task_t in enumerate(cfg.heldout_task_values):
            arm_run_dir = (stbo_run_dir if arm == "STBO" and stbo_run_dir is not None else
                           baseline_run_dir if arm.startswith(("POGPE-", "OptFormer-")) or arm == "LLAMBO" else
                           run_dir)
            path = arm_run_dir / "heldout" / arm / f"task_{task_index:04d}.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            scores = pd.read_csv(path).train_y.to_numpy(dtype=float)
            if len(scores) != cfg.init_size + cfg.oracle_budget:
                raise ValueError(f"{path}: expected {cfg.init_size + cfg.oracle_budget} rows, got {len(scores)}")
            optimum = QuadraticTask(task_t).optimum_value
            best = np.maximum.accumulate(scores)
            for calls in checkpoints:
                rows.append({"arm": arm, "task_index": task_index, "task_t": task_t,
                             "bo_calls": calls, "best_score": best[cfg.init_size + calls - 1],
                             "simple_regret": max(-best[cfg.init_size + calls - 1] - optimum, 0.0)})
    out_dir.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(rows)
    detail_path = out_dir / "quadratic_per_task.csv"
    detail.to_csv(detail_path, index=False)
    grouped = detail.groupby(["arm", "bo_calls"], sort=False).agg(
        num_tasks=("simple_regret", "size"),
        mean_regret=("simple_regret", "mean"),
        median_regret=("simple_regret", "median"),
        std_regret=("simple_regret", "std"),
        mean_best_score=("best_score", "mean"),
    ).reset_index()
    grouped["regret_se"] = grouped.std_regret / np.sqrt(grouped.num_tasks)
    summary_path = out_dir / "quadratic_regret_summary.csv"
    grouped.to_csv(summary_path, index=False)
    paired = []
    for milestone in cfg.milestones:
        for calls in checkpoints:
            bolt = detail[(detail.arm == f"BOLT-{milestone}") & (detail.bo_calls == calls)].set_index("task_index")
            orpt = detail[(detail.arm == f"ORPT-{milestone}") & (detail.bo_calls == calls)].set_index("task_index")
            delta = bolt.simple_regret - orpt.simple_regret
            paired.append({"milestone": milestone, "bo_calls": calls,
                           "mean_regret_improvement_orpt": delta.mean(),
                           "median_regret_improvement_orpt": delta.median(),
                           "orpt_wins": int((delta > 0).sum()),
                           "bolt_wins": int((delta < 0).sum()),
                           "ties": int((delta == 0).sum())})
    pd.DataFrame(paired).to_csv(out_dir / "quadratic_orpt_vs_bolt_paired.csv", index=False)
    for calls, filename in ((0, "quadratic_regret_init.png"),
                            (cfg.oracle_budget, "quadratic_regret_final.png")):
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        methods = [("BOLT", "#3C5488"), ("ORPT", "#E64B35")]
        if baseline_run_dir is not None:
            methods += [("POGPE", "#8491B4"), ("OptFormer", "#7E6148")]
        for method, color in methods:
            subset = grouped[(grouped.bo_calls == calls) &
                             grouped.arm.str.startswith(method + "-")].copy()
            subset["milestone"] = subset.arm.str.split("-").str[-1].astype(int)
            subset = subset.sort_values("milestone")
            ax.errorbar(subset.milestone, subset.mean_regret, yerr=subset.regret_se,
                        color=color, marker="o", capsize=3, label=method)
        baseline = grouped[(grouped.arm == "STBO") & (grouped.bo_calls == calls)].iloc[0]
        ax.axhline(baseline.mean_regret, color="#00A087", linestyle="--", label="STBO")
        if baseline_run_dir is not None and "LLAMBO" in arms:
            llambo = grouped[(grouped.arm == "LLAMBO") & (grouped.bo_calls == calls)].iloc[0]
            ax.axhline(llambo.mean_regret, color="#6F6F6F", linestyle=":", label="LLAMBO")
        ax.set(xlabel="Completed training tasks", ylabel="Mean simple regret (lower is better)",
               title=f"Quadratic: {calls} BO calls")
        ax.set_xticks(cfg.milestones)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=200)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    curve_arms = [(f"BOLT-{cfg.milestones[-1]}", "#3C5488"),
                  (f"ORPT-{cfg.milestones[-1]}", "#E64B35"),
                  ("STBO", "#00A087")]
    if baseline_run_dir is not None:
        curve_arms += [(f"POGPE-{cfg.milestones[-1]}", "#8491B4"),
                       (f"OptFormer-{cfg.milestones[-1]}", "#7E6148"),
                       ("LLAMBO", "#6F6F6F")]
    for arm, color in curve_arms:
        subset = grouped[grouped.arm == arm].sort_values("bo_calls")
        if subset.empty:
            continue
        ax.plot(subset.bo_calls, subset.mean_regret, marker="o", markersize=3,
                color=color, label=arm)
    ax.set(xlabel="BO calls after initialization", ylabel="Mean simple regret (lower is better)",
           title=f"Quadratic: milestone {cfg.milestones[-1]}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "quadratic_regret_bo.png", dpi=200)
    plt.close(fig)
    return detail_path, summary_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--baseline-run-dir", type=Path)
    parser.add_argument("--stbo-run-dir", type=Path)
    parser.add_argument("--allow-incomplete-baselines", action="store_true")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    print(*generate(args.config, args.run_dir, args.out_dir,
                    args.baseline_run_dir, args.stbo_run_dir,
                    args.allow_incomplete_baselines), sep="\n")
