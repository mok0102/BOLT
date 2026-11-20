"""Ackley-53 BOLT/ORPT initial scores with four final BO references."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from synthetic_experiment.config import load_config
import style


def trajectory_scores(run: Path, arm: str, task_t: tuple[float, ...], init_size: int,
                      oracle_budget: int) -> np.ndarray:
    scores = []
    for index, t in enumerate(task_t):
        path = run / "heldout" / arm / f"task_{index:04d}.csv"
        frame = pd.read_csv(path)
        if len(frame) != init_size + oracle_budget or not np.isclose(frame.task_t.iloc[0], t):
            raise ValueError(f"incomplete or mismatched heldout trajectory: {path}")
        scores.append(frame.train_y.to_numpy(float))
    return np.stack(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--main-run", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg.objective != "ackley53":
        raise ValueError("this figure requires Ackley-53")

    methods = {
        "BOLT-50": args.main_run,
        "ORPT-50": args.main_run,
        "STBO": args.main_run,
        "MTBO-50": args.baseline_run,
        "SGPE-50": args.baseline_run,
        "OptFormer-50": args.baseline_run,
    }
    scores = {arm: trajectory_scores(run, arm, cfg.heldout_task_values, cfg.init_size,
                                     cfg.oracle_budget) for arm, run in methods.items()}

    style.apply_rcparams()
    fig, (upper, lower) = plt.subplots(
        2, 1, sharex=True, figsize=(7.2, 4.2),
        gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.08},
    )
    colors = {"BOLT-50": "#3C5488", "ORPT-50": "#E64B35", "STBO": "#00A087",
              "MTBO-50": "#4DBBD5", "SGPE-50": "#267C6A", "OptFormer-50": "#7E6148"}
    rows = []
    legend_handles = []
    for arm in methods:
        if arm in {"BOLT-50", "ORPT-50"}:
            best = np.maximum.accumulate(scores[arm][:, :cfg.init_size], axis=1)
            for k, values in enumerate(best.T, 1):
                rows.append({"method": arm, "kind": "best_of_k", "k": k,
                             "mean_best_score": values.mean(),
                             "std_best_score": values.std(ddof=1), "n_tasks": len(values)})
            line, = upper.plot(range(1, cfg.init_size + 1), best.mean(axis=0), marker="o",
                               color=colors[arm], linewidth=2, label=arm)
            legend_handles.append(line)
        else:
            final = scores[arm].max(axis=1)
            rows.append({"method": arm, "kind": "final_bo_reference", "k": np.nan,
                         "mean_best_score": final.mean(),
                         "std_best_score": final.std(ddof=1), "n_tasks": len(final)})
            panel = upper if final.mean() > -0.5 else lower
            line = panel.axhline(final.mean(), color=colors[arm], linestyle=":",
                                linewidth=2, label=arm)
            legend_handles.append(line)
    upper.set_ylim(-0.08, 0.28)
    lower.set_ylim(-1.83, -1.17)
    upper.spines["bottom"].set_visible(False)
    lower.spines["top"].set_visible(False)
    upper.tick_params(axis="x", bottom=False, labelbottom=False)
    lower.set_xlabel("Number of initial proposals (k)")
    lower.set_xticks(range(1, cfg.init_size + 1))
    fig.supylabel("Mean best objective score ↑", x=0.035)
    upper.set_title("Ackley-53: initial proposals and BO references")
    for panel in (upper, lower):
        panel.grid(color="#c4c4c4", alpha=.7, linewidth=.9)
    # Diagonal cut marks show that the middle of the y-axis is omitted.
    d = 0.009
    for panel, y in ((upper, 0), (lower, 1)):
        for x in (0, 1):
            panel.plot((x - d, x + d), (y - d, y + d),
                       transform=panel.transAxes, color="#777777", linewidth=1.3,
                       clip_on=False)
    fig.legend(handles=legend_handles, frameon=False, bbox_to_anchor=(0.99, 0.88),
               loc="upper left")
    fig.subplots_adjust(left=0.13, right=0.77, bottom=0.15, top=0.90)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / "fewshot_synthetic_six_methods"
    fig.savefig(stem.with_suffix(".png"), dpi=250, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(stem.with_suffix(".csv"), index=False)
    print(f"Wrote {stem}.png, .pdf, .csv")


if __name__ == "__main__":
    main()
