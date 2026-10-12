"""Results report for the mol heldout evaluation (the mol counterpart of what
experiments/eval2 produces for peptide; eval2 itself is peptide-only and is never touched).

Reads every COMPLETE unit (an <arm>-<milestone> directory with a trajectory CSV for all
heldout tasks) under the BOLT run's and the ORPT run's heldout/ trees and writes, into out_dir:

  per_task_fixed_target_bo.csv   arm, milestone, task_idx, bo_calls, best_score
  summary_fixed_target_bo.csv    arm, milestone, task_set, target_pool_size, bo_calls, n_tasks_ran_bo,
                                 mean_best_score, sem   (same column naming as eval2's summary CSV)
  paired_vs_reference.csv        every comparison, paired over the heldout tasks: mean difference,
                                 95% bootstrap CI, sign-flip permutation p, Holm-adjusted p, tasks ahead
  incomplete_units.txt           units skipped because some tasks are missing
  fig_calls.png, fig_orpt_vs_all.png, fig_scaling.png

best_score is the best oracle score over the Tanimoto-feasible rows among the first pool_size + k rows
(eval_bo.best_objective_at_k's rule); the score is log10(1/IC50), so +0.1 = 1.26x lower IC50.
bo_calls is the number of oracle calls AFTER the init pool.

Multiplicity: the Holm family is deliberately defined as "every ORPT-vs-reference comparison at the
same bo_calls", fixed here in code and not chosen after looking at results. Anything computed from the
same tasks that were used to build/tune the pipeline is exploratory; confirm on a fresh task set.
"""

from __future__ import annotations

import csv
import itertools
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .config import MolExperimentConfig, load_config

GRID_K = sorted({int(round(10 ** (i * 3.7 / 40))) for i in range(41)} | {1, 100, 200, 500, 1000, 2000, 5000})
GRID_K = [k for k in GRID_K if k <= 5000]
TEST_K = (100, 1000, 5000)
ARMS = ("STBO", "BOLT", "ORPT-H1", "MTBO", "OptFormer", "POGPE", "SGPE")


def _parse_unit(name: str) -> tuple[str, int] | None:
    if "-" not in name:
        return None
    arm, m = name.rsplit("-", 1)
    if arm not in ARMS or not m.isdigit():
        return None
    return arm, int(m)


def _curve_job(args):
    unit_dir, task_idx, tau_mol = args
    from . import eval_bo

    unit_dir = Path(unit_dir)
    pool = eval_bo.eval_pool_size(unit_dir / f"task_{task_idx:04d}_init.txt")
    series = eval_bo.feasible_running_best(task_idx, unit_dir / f"task_{task_idx:04d}.csv", tau_mol)
    out = []
    for k in GRID_K:
        v = series[min(pool + k, len(series)) - 1]
        out.append(None if v == float("-inf") else v)
    return unit_dir.name, task_idx, pool, out


def collect(cfgs: list[MolExperimentConfig], workers: int = 32):
    """-> (curves: {(arm, m): np.ndarray[tasks, len(GRID_K)]}, pool_size: {(arm,m): int}, incomplete: [str], tasks)"""
    tasks = cfgs[0].heldout_tasks()
    jobs, owner, incomplete = [], {}, []
    for cfg in cfgs:
        root = cfg.heldout_dir()
        if not root.exists():
            continue
        for d in sorted(root.iterdir()):
            parsed = _parse_unit(d.name)
            if parsed is None or not d.is_dir():
                continue
            missing = [t for t in tasks if not (d / f"task_{t:04d}.csv").exists()]
            if missing:
                incomplete.append(f"{cfg.experiment_id}/{d.name}: {len(missing)} of {len(tasks)} tasks missing")
                continue
            owner[d.name] = parsed
            jobs += [(str(d), t, cfg.tau_mol) for t in tasks]
    res: dict[str, dict[int, list]] = {}
    pools: dict[str, int] = {}
    with ProcessPoolExecutor(workers) as ex:
        for name, t, pool, vals in ex.map(_curve_job, jobs, chunksize=4):
            res.setdefault(name, {})[t] = vals
            pools[name] = pool
    curves = {owner[n]: np.array([[np.nan if v is None else v for v in res[n][t]] for t in tasks]) for n in res}
    return curves, {owner[n]: pools[n] for n in pools}, incomplete, tasks


def _stats(a: np.ndarray, b: np.ndarray, rng: np.random.Generator):
    d = a - b
    d = d[~np.isnan(d)]
    n = len(d)
    mean = float(d.mean())
    boots = np.sort(d[rng.integers(0, n, size=(5000, n))].mean(axis=1))
    signs = rng.choice([-1, 1], size=(40000, n))
    p = float(((np.abs((signs * d).mean(axis=1)) >= abs(mean)).sum() + 1) / 40001)
    return mean, float(boots[125]), float(boots[4874]), p, int((d > 0).sum()), n


def _holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def comparisons(units):
    """(unit, reference) pairs. Everything vs STBO; ORPT-m vs BOLT/MTBO/OptFormer at the same milestone and vs
    every GP-expert baseline; BOLT-m vs MTBO/OptFormer at the same milestone."""
    pairs = []
    for (arm, m) in sorted(units):
        if arm != "STBO" and ("STBO", 0) in units:
            pairs.append(((arm, m), ("STBO", 0)))
    for (arm, m) in sorted(units):
        if arm == "ORPT-H1":
            for ref in (("BOLT", m), ("MTBO", m), ("OptFormer", m)):
                if ref in units:
                    pairs.append(((arm, m), ref))
            pairs += [((arm, m), r) for r in sorted(units) if r[0] in ("POGPE", "SGPE")]
        if arm == "BOLT":
            pairs += [((arm, m), r) for r in (("MTBO", m), ("OptFormer", m)) if r in units]
    return pairs


def write_tables(curves, pools, tasks, out_dir: Path, tau_mol: float):
    out_dir.mkdir(parents=True, exist_ok=True)
    gi = {k: i for i, k in enumerate(GRID_K)}
    with open(out_dir / "per_task_fixed_target_bo.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "milestone", "task_idx", "bo_calls", "best_score"])
        for (arm, m), M in sorted(curves.items()):
            for ti, t in enumerate(tasks):
                for k in GRID_K:
                    v = M[ti, gi[k]]
                    w.writerow([arm, m, t, k, "" if np.isnan(v) else f"{v:.6f}"])
    with open(out_dir / "summary_fixed_target_bo.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "milestone", "task_set", "target_pool_size", "bo_calls", "n_tasks_ran_bo", "mean_best_score", "sem"])
        for (arm, m), M in sorted(curves.items()):
            for k in GRID_K:
                col = M[:, gi[k]]
                col = col[~np.isnan(col)]
                w.writerow([arm, m, f"heldout{len(tasks)}", pools[(arm, m)], k, len(col), f"{col.mean():.6f}", f"{col.std(ddof=1) / math.sqrt(len(col)):.6f}"])
    rng = np.random.default_rng(0)
    rows = []
    for unit, ref in comparisons(set(curves)):
        for k in TEST_K:
            mean, lo, hi, p, ahead, n = _stats(curves[unit][:, gi[k]], curves[ref][:, gi[k]], rng)
            rows.append(dict(arm=unit[0], milestone=unit[1], ref_arm=ref[0], ref_milestone=ref[1], bo_calls=k, mean_diff=mean, ci_lo=lo, ci_hi=hi, p_signflip=p, tasks_ahead=ahead, n_tasks=n,
                             family="orpt_vs_reference" if unit[0] == "ORPT-H1" else "other"))
    for k in TEST_K:
        idx = [i for i, r in enumerate(rows) if r["bo_calls"] == k and r["family"] == "orpt_vs_reference"]
        adj = _holm([rows[i]["p_signflip"] for i in idx])
        for i, a in zip(idx, adj):
            rows[i]["holm_p_within_orpt_family"] = a
    cols = ["arm", "milestone", "ref_arm", "ref_milestone", "bo_calls", "mean_diff", "ci_lo", "ci_hi", "p_signflip", "holm_p_within_orpt_family", "tasks_ahead", "n_tasks", "family"]
    with open(out_dir / "paired_vs_reference.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else (f"{r[c]:.6f}" if isinstance(r.get(c), float) else r.get(c, ""))) for c in cols})
    return rows


# ---------------------------------------------------------------- figures
SURF, INK, INK2, GRID, ZERO = "#fcfcfb", "#0b0b0b", "#52514e", "#ebeae5", "#9a998f"
HUE = {"BOLT": "#2a78d6", "ORPT-H1": "#eb6834", "MTBO": "#1baf7a", "OptFormer": "#eda100", "POGPE": "#008300", "SGPE": "#4a3aa7"}


def _shade(hex_, f):
    from matplotlib.colors import to_rgb

    r = np.array(to_rgb(hex_))
    return tuple(1 - (1 - r) * (0.35 + 0.65 * f))


def _band(M_a, M_b, rng, n_boot=2000):
    d = M_a - M_b
    n = d.shape[0]
    boots = np.nanmean(d[rng.integers(0, n, size=(n_boot, n))], axis=1)
    return np.nanmean(d, axis=0), np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)


def _style(ax, title):
    ax.set_facecolor(SURF)
    ax.set_xscale("log")
    ax.set_xlim(1, 5000)
    ax.set_xticks([1, 10, 100, 1000, 5000])
    ax.set_xticklabels(["1", "10", "100", "1k", "5k"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=8)
    ax.tick_params(length=0)


def _diff_panel(ax, title, series, ylim, rng, units_present):
    import matplotlib.pyplot as plt  # noqa: F401

    _style(ax, title)
    ax.axhline(0, color=ZERO, lw=1.1, zorder=2)
    for y in (0.033, -0.033):
        ax.axhline(y, color=INK2, lw=0.8, ls=(0, (1, 3)), zorder=1)
    drawn = 0
    for lab, a, b, col in series:
        if a not in units_present or b not in units_present:
            continue
        m, lo, hi = _band(units_present[a], units_present[b], rng)
        ax.fill_between(GRID_K, lo, hi, color=col, alpha=0.13, lw=0, zorder=3)
        ax.plot(GRID_K, m, color=col, lw=1.9, zorder=4, label=lab)
        ax.scatter([5000], [m[-1]], s=24, color=col, edgecolor=SURF, linewidth=1.5, zorder=5, clip_on=False)
        drawn += 1
    ax.set_ylim(*ylim)
    if drawn >= 2:
        ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK2, handlelength=1.4)


def write_figures(curves, out_dir: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    rng = np.random.default_rng(0)
    U = curves
    ms = sorted({m for (a, m) in U if a == "ORPT-H1"})
    stbo = ("STBO", 0)
    lim = (-0.10, 0.22)

    def fam(arm, milestones, label=None):
        out = []
        for i, m in enumerate(milestones):
            f = i / max(1, len(milestones) - 1)
            out.append((f"{label or arm}-{m}", (arm, m), stbo, _shade(HUE[arm], f)))
        return out

    # ---- figure 1: everything vs STBO as calls grow
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor=SURF)
    fig.suptitle("Heldout score vs oracle calls, relative to STBO (paired over tasks, band = 95% bootstrap CI)", x=0.01, ha="left", fontsize=13, fontweight="bold", y=0.985)
    fig.text(0.01, 0.945, "score = log10(1/IC50). Dotted lines = +/-0.033, the gain STBO gets from doubling its BO calls. A curve is convincing only where its band excludes zero.", fontsize=9.5, color=INK2)
    ax = axes[0, 0]
    _style(ax, "STBO alone: mean best score vs calls (the yardstick)")
    if stbo in U:
        ax.plot(GRID_K, np.nanmean(U[stbo], axis=0), color=INK2, lw=2)
    ax.set_ylabel("mean best score", fontsize=9)
    bolt_ms = sorted(m for (a, m) in U if a == "BOLT")
    pick = lambda xs: [xs[0], xs[len(xs) // 2], xs[-1]] if len(xs) >= 3 else xs
    _diff_panel(axes[0, 1], "BOLT - STBO", fam("BOLT", pick(bolt_ms)), lim, rng, U)
    _diff_panel(axes[0, 2], "ORPT - STBO", fam("ORPT-H1", ms, "ORPT"), lim, rng, U)
    _diff_panel(axes[1, 0], "ORPT - BOLT at the same milestone", [(f"ORPT-{m}", ("ORPT-H1", m), ("BOLT", m), _shade(HUE["ORPT-H1"], i / max(1, len(ms) - 1))) for i, m in enumerate(ms)], lim, rng, U)
    mt_ms = sorted(m for (a, m) in U if a == "MTBO")
    _diff_panel(axes[1, 1], "MTBO - STBO", fam("MTBO", pick(mt_ms)), lim, rng, U)
    of_ms = sorted(m for (a, m) in U if a == "OptFormer")
    gp = [(f"POGPE-{m}", ("POGPE", m), stbo, HUE["POGPE"]) for m in sorted(m for (a, m) in U if a == "POGPE")[-1:]] + \
         [(f"SGPE-{m}", ("SGPE", m), stbo, HUE["SGPE"]) for m in sorted(m for (a, m) in U if a == "SGPE")[-1:]] + \
         [(f"OptFormer-{m}", ("OptFormer", m), stbo, HUE["OptFormer"]) for m in of_ms[-1:]]
    _diff_panel(axes[1, 2], "GP experts and OptFormer - STBO", gp, lim, rng, U)
    for ax in axes[1]:
        ax.set_xlabel("BO oracle calls after the init pool (log)", fontsize=9)
    fig.subplots_adjust(left=0.05, right=0.97, top=0.86, bottom=0.08, wspace=0.28, hspace=0.34)
    fig.savefig(out_dir / "fig_calls.png", dpi=150, facecolor=SURF)
    plt.close(fig)

    # ---- figure 2: the latest ORPT against every other method
    if ms:
        top = ms[-1]
        comps = [("STBO", stbo)] + [(f"{a} (same milestone)", (a, top)) for a in ("BOLT", "MTBO", "OptFormer") if (a, top) in U] + \
                [(f"{a}-{m}", (a, m)) for a in ("POGPE", "SGPE") for m in sorted(mm for (aa, mm) in U if aa == a)[-1:]]
        fig2, ax2 = plt.subplots(1, len(comps), figsize=(3.4 * len(comps), 4.6), facecolor=SURF, sharey=True, squeeze=False)
        fig2.suptitle(f"ORPT-{top} against every other method (paired, band = 95% CI)", x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=0.99)
        for ax, (title, ref) in zip(ax2[0], comps):
            _style(ax, "ORPT minus " + title)
            ax.axhline(0, color=ZERO, lw=1.1, zorder=2)
            for y in (0.033, -0.033):
                ax.axhline(y, color=INK2, lw=0.8, ls=(0, (1, 3)), zorder=1)
            m, lo, hi = _band(U[("ORPT-H1", top)], U[ref], rng)
            ax.fill_between(GRID_K, lo, hi, color=HUE["ORPT-H1"], alpha=0.14, lw=0, zorder=3)
            ax.plot(GRID_K, m, color=HUE["ORPT-H1"], lw=1.9, zorder=4)
            ax.set_ylim(-0.08, 0.24)
            ax.set_xlabel("BO oracle calls (log)", fontsize=9)
        ax2[0][0].set_ylabel("score difference (log10 units)", fontsize=9)
        fig2.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.17, wspace=0.08)
        fig2.savefig(out_dir / "fig_orpt_vs_all.png", dpi=150, facecolor=SURF)
        plt.close(fig2)

    # ---- figure 3: scaling with the number of training tasks (milestone), paired difference vs STBO
    fig3, ax3 = plt.subplots(1, 3, figsize=(15, 4.6), facecolor=SURF, sharey=True)
    fig3.suptitle("Scaling with the number of training tasks: paired difference vs STBO (95% bootstrap CI)", x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=0.99)
    gi = {k: i for i, k in enumerate(GRID_K)}
    for ax, k in zip(ax3, (1, 1000, 5000)):
        ax.set_facecolor(SURF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.axhline(0, color=ZERO, lw=1.1, zorder=2)
        ax.set_title(f"after {k} BO call{'s' if k > 1 else ''}" + (" (init pool only)" if k == 1 else ""), loc="left", fontsize=10, color=INK, pad=8)
        for arm in ("BOLT", "ORPT-H1", "MTBO", "OptFormer"):
            xs, ys, los, his = [], [], [], []
            for (a, m) in sorted(U):
                if a != arm:
                    continue
                d = (U[(a, m)] - U[stbo])[:, gi[k]]
                d = d[~np.isnan(d)]
                bs = np.sort(d[rng.integers(0, len(d), size=(3000, len(d)))].mean(axis=1))
                xs.append(m); ys.append(d.mean()); los.append(bs[75]); his.append(bs[2924])
            if xs:
                ax.fill_between(xs, los, his, color=HUE[arm], alpha=0.13, lw=0)
                ax.plot(xs, ys, color=HUE[arm], lw=1.9, marker="o", ms=4.5, mec=SURF, mew=1.4, label="ORPT" if arm == "ORPT-H1" else arm)
        ax.set_xlabel("training tasks (milestone)", fontsize=9)
        ax.set_xticks([126, 252, 378, 504, 630, 756, 900])
        ax.tick_params(axis="x", labelsize=8)
    ax3[0].set_ylabel("score difference (log10 units)", fontsize=9)
    ax3[0].legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK2)
    fig3.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.15, wspace=0.08)
    fig3.savefig(out_dir / "fig_scaling.png", dpi=150, facecolor=SURF)
    plt.close(fig3)


def build_report(bolt_config: str, orpt_config: str, out_dir: str) -> None:
    cfgs = [load_config(bolt_config), load_config(orpt_config)]
    out = Path(out_dir)
    curves, pools, incomplete, tasks = collect(cfgs)
    out.mkdir(parents=True, exist_ok=True)
    (out / "incomplete_units.txt").write_text("\n".join(incomplete) + ("\n" if incomplete else ""))
    if ("STBO", 0) not in curves:
        raise RuntimeError("STBO-0 (the reference arm) is not complete; nothing to compare against")
    rows = write_tables(curves, pools, tasks, out, cfgs[0].tau_mol)
    write_figures(curves, out)
    print(f"report written to {out}: {len(curves)} complete units, {len(incomplete)} incomplete, {len(rows)} comparisons")
    for line in incomplete:
        print("  incomplete:", line)
