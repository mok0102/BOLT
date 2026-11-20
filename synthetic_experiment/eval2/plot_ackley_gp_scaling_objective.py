"""Peptide-style objective figure for Ackley-53 GP transfer scaling."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--main-run", type=Path, required=True)
    parser.add_argument("--scaling-run", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg.objective != "ackley53":
        raise ValueError("Ackley-53 config required")
    runs = {
        "BOLT-50": args.main_run, "ORPT-50": args.main_run,
        "STBO": args.main_run,
        "POGPE-5": args.scaling_run, "POGPE-20": args.scaling_run,
        "POGPE-50": args.baseline_run, "SGPE-5": args.scaling_run,
        "SGPE-20": args.scaling_run, "SGPE-50": args.baseline_run,
        "MTBO-50": args.baseline_run, "OptFormer-50": args.baseline_run,
    }
    colors = {
        "BOLT-50": "#3C5488", "ORPT-50": "#E60000", "STBO": "#39AA98",
        "POGPE-5": "#E77AD4", "POGPE-20": "#A83FA0", "POGPE-50": "#8B1F5A",
        "SGPE-5": "#59B866", "SGPE-20": "#338F45", "SGPE-50": "#08733D",
        "MTBO-50": "#9A9D2E", "OptFormer-50": "#7E6148",
    }
    style.apply_rcparams()
    fig = plt.figure(figsize=(3144 / 300, 1501 / 300), dpi=300)
    upper = fig.add_axes([0.105, 0.59, 0.625, 0.34])
    lower = fig.add_axes([0.105, 0.12, 0.625, 0.43], sharex=upper)
    rows = []
    handles = []
    ranges = {upper: [], lower: []}
    for arm, run in runs.items():
        curves = []
        for index, t in enumerate(cfg.heldout_task_values):
            path = run / "heldout" / arm / f"task_{index:04d}.csv"
            frame = pd.read_csv(path)
            if len(frame) != cfg.init_size + cfg.oracle_budget or not np.isclose(frame.task_t.iloc[0], t):
                raise ValueError(f"incomplete or mismatched trajectory: {path}")
            best = np.maximum.accumulate(frame.train_y.to_numpy(float))[cfg.init_size - 1:]
            curves.append(best)
        curves = np.stack(curves)
        mean = curves.mean(axis=0)
        panel = upper if arm in {"BOLT-50", "ORPT-50"} else lower
        line, = panel.plot(np.arange(cfg.oracle_budget + 1), mean, drawstyle="steps-post",
                           color=colors[arm], linewidth=2.0, label=arm)
        handles.append(line)
        ranges[panel].extend(mean)
        for call, value in enumerate(mean):
            rows.append({"method": arm, "oracle_calls": call, "mean_best_objective": value,
                         "std_best_objective": curves[:, call].std(ddof=1),
                         "n_tasks": len(curves)})
    for panel in (upper, lower):
        style.style_axis(panel)
        values = ranges[panel]
        pad = max((max(values) - min(values)) * 0.08, 0.02)
        panel.set_ylim(min(values) - pad, max(values) + pad)
        panel.set_xlim(0, cfg.oracle_budget)
        panel.tick_params(axis="both", labelsize=13)
    upper.spines["bottom"].set_visible(False)
    lower.spines["top"].set_visible(False)
    upper.tick_params(axis="x", bottom=False, labelbottom=False)
    lower.set_xlabel("Oracle calls after initialization", fontsize=18)
    fig.text(0.035, 0.5, "Best objective found (↑)", rotation=90,
             va="center", ha="center", fontsize=18)
    d = 0.009
    for panel, y in ((upper, 0), (lower, 1)):
        for x in (0, 1):
            panel.plot((x - d, x + d), (y - d, y + d),
                       transform=panel.transAxes, color="#777777",
                       linewidth=1.3, clip_on=False)
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.76, 0.5),
               frameon=False, fontsize=14)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / "main_bo_peptide_style_objective"
    with plt.rc_context({"savefig.bbox": None}):
        fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)
    pd.DataFrame(rows).to_csv(stem.with_suffix(".csv"), index=False)
    print(f"Wrote {stem}.png, .pdf, .csv")


if __name__ == "__main__":
    main()
