"""Quadratic best-of-k objective figures without LLAMBO."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BOLT_ROOT = Path(__file__).resolve().parents[2]
if str(BOLT_ROOT) not in sys.path:
    sys.path.insert(0, str(BOLT_ROOT))
from synthetic_experiment.config import load_config
from data import init_curves, task_curves
import style


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bolt-orpt-only", action="store_true",
                        help="Omit the shared STBO/POGPE/OptFormer initial curve")
    args = parser.parse_args()
    cfg = load_config(BOLT_ROOT / "synthetic_experiment/configs/quadratic_30train_10heldout_h1.yaml")
    main_run = BOLT_ROOT / "runs/synthetic_quadratic_linear_t_uniform_30train_10heldout_h1_budget100"
    baseline_run = BOLT_ROOT / "runs/synthetic_quadratic_linear_t_uniform_baselines_v1"
    out = BOLT_ROOT / "synthetic_experiment/eval2/results/quadratic_baselines"
    m = 30
    source = {"BOLT": main_run, "ORPT": main_run, "STBO": main_run,
              "POGPE": baseline_run, "OptFormer": baseline_run}
    initial = {arm: init_curves(root, arm, m, cfg.num_heldout_tasks, cfg.init_size)
               for arm, root in source.items()}
    if any(frame.shape != (5, 10) or frame.isna().any().any() for frame in initial.values()):
        raise ValueError("expected complete five-point trajectories for ten heldout tasks")
    # The three baselines share the same random initial pool on every task.
    for arm in ("POGPE", "OptFormer"):
        if not np.allclose(initial[arm].to_numpy(), initial["STBO"].to_numpy()):
            raise ValueError(f"{arm} initialization differs from STBO; draw separate curves")
    colors = {"BOLT": style.arm_color("BOLT"), "ORPT": style.arm_color("ORPT"),
              "Random": style.arm_color("STBO")}
    style.apply_rcparams()
    for reference in (False, True):
        if reference and args.bolt_orpt_only:
            fig, (upper, lower) = plt.subplots(
                2, 1, sharex=True, figsize=(6.6, 4.3),
                gridspec_kw={"height_ratios": [3.2, 1.4], "hspace": .09})
            for arm, label in (("BOLT", "BOLT-30"), ("ORPT", "ORPT-30")):
                for axis in (upper, lower):
                    axis.plot(initial[arm].index, initial[arm].mean(axis=1),
                              label=label, color=colors[arm], marker="o", linewidth=2)
            for arm in ("STBO", "POGPE", "OptFormer"):
                curve = task_curves(source[arm], arm, m, cfg.num_heldout_tasks,
                                    cfg.init_size, cfg.oracle_budget)
                if curve.shape != (101, 10) or curve.isna().any().any():
                    raise ValueError(f"incomplete {arm} BO reference")
                for axis in (upper, lower):
                    axis.axhline(curve.iloc[-1].mean(), linestyle=":", linewidth=1.5,
                                 color=style.arm_color(arm), label=f"{arm} after 100 BO calls")
            upper.set_ylim(20.25, 21.08)
            lower.set_ylim(13.2, 15.1)
            upper.spines["bottom"].set_visible(False)
            lower.spines["top"].set_visible(False)
            upper.tick_params(axis="x", bottom=False, labelbottom=False)
            lower.set_xticks(range(1, cfg.init_size + 1))
            lower.set_xlabel("Number of proposal samples (k)")
            fig.supylabel("Mean best objective score ↑", x=.02)
            upper.set_title("Quadratic: BOLT and ORPT initial proposals")
            for axis in (upper, lower):
                axis.grid(alpha=.25)
                axis.set_xlim(.8, 5.2)
            # Wavy markers on both edges make the omitted y-range explicit.
            wave_x = np.linspace(-.018, .018, 100)
            wave_y = .013 * np.sin(np.linspace(0, 4 * np.pi, 100))
            for axis, y0 in ((upper, 0), (lower, 1)):
                for x0 in (0, 1):
                    axis.plot(x0 + wave_x, y0 + wave_y, color="#555555",
                              linewidth=1.5, transform=axis.transAxes, clip_on=False)
            handles, labels = upper.get_legend_handles_labels()
            fig.legend(handles, labels, frameon=False, bbox_to_anchor=(.98, .88),
                       loc="upper left")
            fig.subplots_adjust(left=.16, right=.74, top=.88, bottom=.14)
            path = out / "fewshot_synthetic_reference_bolt_orpt_only.png"
            fig.savefig(path, dpi=250, bbox_inches="tight")
            plt.close(fig)
            print(path)
            continue
        fig, ax = plt.subplots(figsize=(6.6, 3.7))
        plotted = (("BOLT", "BOLT-30"), ("ORPT", "ORPT-30"))
        if not args.bolt_orpt_only:
            plotted += (("STBO", "STBO / POGPE / OptFormer initial pool"),)
        for arm, label in plotted:
            key = "Random" if arm == "STBO" else arm
            ax.plot(initial[arm].index, initial[arm].mean(axis=1), label=label,
                    color=colors[key], marker="o", linewidth=2)
        if reference:
            for arm in ("STBO", "POGPE", "OptFormer"):
                curve = task_curves(source[arm], arm, m, cfg.num_heldout_tasks,
                                    cfg.init_size, cfg.oracle_budget)
                if curve.shape != (101, 10) or curve.isna().any().any():
                    raise ValueError(f"incomplete {arm} BO reference")
                ax.axhline(curve.iloc[-1].mean(), linestyle=":", linewidth=1.5,
                           color=style.arm_color(arm), label=f"{arm} after 100 BO calls")
        ax.set(xlabel="Number of proposal samples (k)",
               ylabel="Mean best objective score ↑",
               title="Quadratic: BOLT and ORPT initial proposals" if args.bolt_orpt_only
               else "Quadratic initial proposals (without LLAMBO)")
        ax.set_xticks(range(1, cfg.init_size + 1))
        ax.grid(alpha=.25)
        ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
        suffix = "bolt_orpt_only" if args.bolt_orpt_only else "no_llambo"
        name = f"fewshot_synthetic_reference_{suffix}" if reference else f"fewshot_synthetic_{suffix}"
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{name}.png", dpi=250, bbox_inches="tight")
        plt.close(fig)
        print(out / f"{name}.png")


if __name__ == "__main__":
    main()
