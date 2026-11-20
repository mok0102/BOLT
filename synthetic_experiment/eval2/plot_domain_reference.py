"""Paper figures shared by quadratic and Ackley-53 heldout experiments.

The existing eval2 CLI writes the five core synthetic figures. This script
adds the Branin-style milestone, reference, and STBO/BOLT/ORPT figures with
domain-specific optima, budgets, and task counts.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BOLT_ROOT = Path(__file__).resolve().parents[2]
if str(BOLT_ROOT) not in sys.path:
    sys.path.insert(0, str(BOLT_ROOT))
from synthetic_experiment.ackley import Ackley53Task
from synthetic_experiment.config import load_config
from synthetic_experiment.quadratic import QuadraticTask
import style


def _trajectory(root: Path, arm: str, index: int, task_t: float, total: int) -> np.ndarray:
    path = root / "heldout" / arm / f"task_{index:04d}.csv"
    frame = pd.read_csv(path)
    if len(frame) != total or not np.isclose(frame.task_t.iloc[0], task_t):
        raise ValueError(f"incomplete or mismatched heldout trajectory: {path}")
    scores = frame.train_y.to_numpy(float)
    if not np.isfinite(scores).all():
        raise ValueError(f"non-finite scores: {path}")
    return scores


def _save(fig, root: Path, stem: str, pdf: bool = False) -> None:
    fig.savefig(root / f"{stem}.png", dpi=250, bbox_inches="tight")
    if pdf:
        fig.savefig(root / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _sem(values: np.ndarray, axis: int = 0) -> np.ndarray:
    return values.std(axis=axis, ddof=1) / math.sqrt(values.shape[axis])


def _curve(trajectories: list[np.ndarray], init_size: int) -> np.ndarray:
    return np.stack([np.maximum.accumulate(y)[init_size - 1:] for y in trajectories])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--main-run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--reference-run", action="append", default=[], metavar="ARM=PATH")
    parser.add_argument("--milestones", nargs="+", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg.objective not in {"quadratic", "ackley53"}:
        raise ValueError("only quadratic and ackley53 are supported")
    domain_name = "Quadratic" if cfg.objective == "quadratic" else "Ackley-53"
    milestones = args.milestones or list(cfg.milestones)
    if not set(milestones) <= set(cfg.milestones):
        raise ValueError("unknown milestone")
    final_m = cfg.milestones[-1]
    task_t = cfg.heldout_task_values
    if len(task_t) != cfg.num_heldout_tasks:
        raise ValueError("config heldout task count mismatch")
    optimum = np.array([-(QuadraticTask(t).optimum_value if cfg.objective == "quadratic"
                          else Ackley53Task(t).optimum_value) for t in task_t])
    total = cfg.init_size + cfg.oracle_budget
    args.out_dir.mkdir(parents=True, exist_ok=True)
    style.apply_rcparams()
    trajectories = {}
    for method in ("STBO", "BOLT", "ORPT"):
        selected = [None] if method == "STBO" else list(cfg.milestones)
        for milestone in selected:
            arm = method if milestone is None else f"{method}-{milestone}"
            trajectories[arm] = [_trajectory(args.main_run, arm, i, t, total)
                                 for i, t in enumerate(task_t)]

    # BOLT/ORPT BO progress at several training sizes.
    rows = []
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    colors = plt.get_cmap("viridis")(np.linspace(.1, .9, len(milestones)))
    for color, m in zip(colors, milestones):
        for method, linestyle in (("BOLT", "--"), ("ORPT", "-")):
            curve = _curve(trajectories[f"{method}-{m}"], cfg.init_size)
            mean = curve.mean(axis=0)
            for call, (value, sem) in enumerate(zip(mean, _sem(curve))):
                rows.append({"method": method, "milestone": m, "oracle_calls": call,
                             "n_tasks": len(curve), "mean_best_score": value,
                             "sem_best_score": sem})
            ax.plot(np.arange(cfg.oracle_budget + 1), mean, color=color,
                    linestyle=linestyle, label=f"{method}-{m}", linewidth=1.7)
    ax.set(xlabel="BO calls after initialization", ylabel="Mean best objective score ↑",
           title=f"{domain_name}: BOLT and ORPT by training tasks")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left", ncol=1)
    ax.grid(alpha=.25)
    _save(fig, args.out_dir, "bolt_orpt_by_milestone_bo")
    pd.DataFrame(rows).to_csv(args.out_dir / "bolt_orpt_by_milestone_bo.csv", index=False)

    # Initial best-of-k with final BO baseline references.
    references = {"STBO": args.main_run}
    for item in args.reference_run:
        arm, sep, path = item.partition("=")
        if not sep or not arm or not path or arm in references:
            raise ValueError(f"invalid reference-run: {item}")
        references[arm] = Path(path)
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    reference_rows = []
    for method in ("BOLT", "ORPT"):
        arm = f"{method}-{final_m}"
        initial = np.stack([np.maximum.accumulate(y[:cfg.init_size]) for y in trajectories[arm]])
        for k in range(1, cfg.init_size + 1):
            reference_rows.append({"method": method, "kind": "best_of_k", "k": k,
                                   "mean_score": initial[:, k - 1].mean(),
                                   "sd_score": initial[:, k - 1].std(ddof=1)})
        ax.plot(range(1, cfg.init_size + 1), initial.mean(axis=0), marker="o",
                color=style.arm_color(method), label=f"{method}-{final_m}")
    for method, root in references.items():
        if method == "STBO":
            curves = _curve(trajectories["STBO"], cfg.init_size)
        else:
            arm = method if method == "LLAMBO" or method.rsplit("-", 1)[-1].isdigit() else f"{method}-{final_m}"
            curves = _curve([_trajectory(root, arm, i, t, total)
                             for i, t in enumerate(task_t)], cfg.init_size)
        final = curves[:, -1]
        reference_rows.append({"method": method, "kind": "final_bo_reference", "k": np.nan,
                               "mean_score": final.mean(), "sd_score": final.std(ddof=1)})
        ax.axhline(final.mean(), linestyle=":", label=f"{method} final")
    ax.set(xlabel="Number of initial proposals (k)", ylabel="Mean best objective score ↑",
           title=f"{domain_name}: initial proposals and BO references")
    ax.set_xticks(range(1, cfg.init_size + 1))
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(alpha=.25)
    _save(fig, args.out_dir, "fewshot_synthetic_reference")
    pd.DataFrame(reference_rows).to_csv(args.out_dir / "fewshot_synthetic_reference.csv", index=False)

    # Milestone summary for the same STBO/BOLT/ORPT comparison as Branin.
    summary_rows = []
    for method in ("STBO", "BOLT", "ORPT"):
        for m in cfg.milestones:
            arm = method if method == "STBO" else f"{method}-{m}"
            curve = _curve(trajectories[arm], cfg.init_size)
            init_score, final_score = curve[:, 0], curve[:, -1]
            init_regret, final_regret = optimum - init_score, optimum - final_score
            summary_rows.append({
                "method": method, "milestone": m, "n_tasks": len(curve),
                "source_run": str(args.main_run),
                "init_mean_regret": init_regret.mean(), "init_std": init_regret.std(ddof=1),
                "init_sem": _sem(init_regret),
                "final_mean_regret": final_regret.mean(), "final_std": final_regret.std(ddof=1),
                "final_sem": _sem(final_regret),
                "init_mean_score": init_score.mean(), "init_score_std": init_score.std(ddof=1),
                "init_score_sem": _sem(init_score),
                "final_mean_score": final_score.mean(), "final_score_std": final_score.std(ddof=1),
                "final_score_sem": _sem(final_score),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.out_dir / "stbo_bolt_orpt_regret.csv", index=False)
    colors = {"STBO": "#00A087", "BOLT": "#3C5488", "ORPT": "#E64B35"}
    markers = {"STBO": "s", "BOLT": "o", "ORPT": "^"}
    for metric, ylabel, stem, errorbars in (
        ("final_mean_regret", "Mean final simple regret ↓", "stbo_bolt_orpt_by_milestone", True),
        ("final_mean_score", "Mean final best objective score ↑", "stbo_bolt_orpt_final_score", False),
        ("init_mean_score", "Mean best initialization score ↑", "stbo_bolt_orpt_initialization_best", False),
    ):
        fig, ax = plt.subplots(figsize=(6.5, 3.7))
        for method in ("STBO", "BOLT", "ORPT"):
            frame = summary[summary.method == method].sort_values("milestone")
            error = frame["final_sem"] if errorbars else None
            ax.errorbar(frame.milestone, frame[metric], yerr=error, color=colors[method],
                        marker=markers[method], capsize=2, label=method)
        ax.set(xlabel="Completed training tasks (milestone)", ylabel=ylabel,
               title=f"{domain_name}: heldout performance")
        ax.set_xticks(cfg.milestones)
        ax.legend(frameon=False)
        ax.grid(alpha=.25)
        _save(fig, args.out_dir, stem, pdf=True)

    final = summary[summary.milestone == final_m].set_index("method")
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    for i, method in enumerate(("STBO", "BOLT", "ORPT")):
        row = final.loc[method]
        ax.errorbar(np.array([0, 1]) + (i - 1) * .12,
                    [row.init_mean_regret, row.final_mean_regret],
                    yerr=[row.init_sem, row.final_sem], color=colors[method],
                    marker=markers[method], capsize=2, label=method)
    ax.set_xticks([0, 1], ["Initial pool", f"After {cfg.oracle_budget} BO calls"])
    ax.set(ylabel="Mean simple regret ↓", title=f"{domain_name}: m={final_m}")
    ax.set_yscale("symlog", linthresh=.1)
    ax.legend(frameon=False)
    ax.grid(alpha=.25)
    _save(fig, args.out_dir, f"stbo_bolt_orpt_m{final_m}", pdf=True)
    print(f"[eval2] wrote domain-specific figures to {args.out_dir}")


if __name__ == "__main__":
    main()
