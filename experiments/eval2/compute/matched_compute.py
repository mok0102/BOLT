"""Held-out performance of BOLT vs ORPT against cumulative TRAINING oracle calls.

Why this exists
---------------
The paper compares BOLT and ORPT at the same number of completed training tasks.
That axis hides what each arm paid for them: ORPT additionally spends oracle
calls on preference rollouts and a scored candidate pool at every milestone.
This module re-plots the same held-out results on a cost axis and reads BOLT at
ORPT's cost, so the two arms can be compared at similar (never exactly equal)
training oracle spend.

Cost model (exact -- budgets and counted structure, no timing)
--------------------------------------------------------------
Per completed training task, both arms: 1,000 init + 20,000 (peptide) or
5,000 (mol) BO oracle calls.

ORPT only: at every milestone m' in the chain it builds preferences for ALL m'
tasks completed so far, at 24 candidates x 8 backgrounds x batch 50 = 9,600
rollout calls plus 2,000 scored pool candidates per task. The chain ran through
504 and 756 even though the paper does not plot them, so they are paid for and
counted in the cumulative ORPT cost.

    cost_BOLT(m) = per_task_bo * m
    cost_ORPT(m) = per_task_bo * m + 11,600 * sum(m' in schedule, m' <= m)

Disk check done when this was planned: milestone_0126 holds 126 task dirs x 192
rollouts = 24,192 in BOTH domains, and every mi_candidate_pool task file has
2,000 scored rows.

Performance
-----------
init  = best objective of the init pool (true oracle call 0).
final = best objective after `final_k` true oracle calls on the same 50 held-out
        tasks. Peptide uses the TRUE axis (distinct candidates), via
        compute.true_budget.both_series, so it differs from the paper's
        row-indexed main table; final_k = 19,000 because every run reaches it
        but only ~30% reach exactly 20,000. Mol rows == calls, final_k = 5,000.

Comparison
----------
BOLT only has milestones up to 900 tasks, so its cost range ends at 18.9 M
(peptide) / 5.4 M (mol). For each ORPT milestone whose cost lies inside BOLT's
range, BOLT is read per task by linear interpolation in log10(cost) between its
neighbouring milestones. If ORPT's cost is just outside the range (within
--tolerance) it is paired with the nearest BOLT milestone directly. Anything
farther is reported as having no BOLT counterpart. Nothing is extrapolated.
`advantage` is signed so that positive favours ORPT in both domains; its 95% CI
is a paired bootstrap over the 50 held-out tasks.

Read-only on all run directories. Not wired into cli.py (same as true_budget).
Run from the BOLT repo root:

    python -m experiments.eval2.compute.matched_compute --domain peptide
    python -m experiments.eval2.compute.matched_compute --domain mol
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BOLT_ROOT = Path(__file__).resolve().parents[3]

# Every milestone the chain actually ran, including the two the paper omits.
CHAIN_SCHEDULE = (126, 252, 378, 504, 630, 756, 900)
PLOT_MILESTONES = (126, 252, 378, 630, 900)

ROLLOUT_CALLS_PER_TASK = 24 * 8 * 50
POOL_CALLS_PER_TASK = 2000
ORPT_EXTRA_PER_TASK = ROLLOUT_CALLS_PER_TASK + POOL_CALLS_PER_TASK

ARMS = ("BOLT", "ORPT-H1")  # ORPT-H1 is the paper's "ORPT"

DOMAINS = {
    "peptide": dict(
        per_task_bo=21_000,
        final_k=19_000,
        config="peptide_experiment/configs/peptide_main_bolt_fig1b.yaml",
        task_set="heldout50",
        lower_is_better=True,
        run_dirs={"BOLT": "runs/lorarank_8/peptide_main_bolt", "ORPT-H1": "runs/lorarank_8_orpt_h1"},
        # Documented training-oracle totals (paper/experiment_compute.md B.5).
        expected_900={"BOLT": 18_900_000, "ORPT-H1": 60_033_600},
        ylabel="Best MIC (lower is better)",
    ),
    "mol": dict(
        per_task_bo=6_000,
        final_k=5_000,
        config="mol_experiment/configs/mol_eval_bolt.yaml",
        task_set="heldout",
        lower_is_better=False,
        run_dirs={"BOLT": "runs/mol/mol_main_bolt", "ORPT-H1": "runs/mol/mol_main_orpt_h1"},
        expected_900={"BOLT": 5_400_000, "ORPT-H1": 46_533_600},
        ylabel="Best affinity score (higher is better)",
    ),
}


# --------------------------------------------------------------------------
# Cost
# --------------------------------------------------------------------------
def training_cost(arm: str, milestone: int, per_task_bo: int) -> int:
    base = per_task_bo * milestone
    if arm == "BOLT":
        return base
    constructed_task_rounds = sum(m for m in CHAIN_SCHEDULE if m <= milestone)
    return base + ORPT_EXTRA_PER_TASK * constructed_task_rounds


def cost_table(spec: dict) -> pd.DataFrame:
    rows = [
        {"arm": arm, "milestone": m, "train_oracle_calls": training_cost(arm, m, spec["per_task_bo"])}
        for arm in ARMS
        for m in PLOT_MILESTONES
    ]
    df = pd.DataFrame(rows)
    for arm, expected in spec["expected_900"].items():
        got = int(df[(df.arm == arm) & (df.milestone == 900)].train_oracle_calls.iloc[0])
        if got != expected:
            raise AssertionError(f"{arm} cost at 900 = {got:,}, documented {expected:,}")
    return df


# --------------------------------------------------------------------------
# Per-task held-out values
# --------------------------------------------------------------------------
_DOM = None
_CFG = None
_FINAL_K = None


def _load_domain(name: str):
    if name == "peptide":
        from ..domains import peptide as domain
    else:
        from ..domains import mol as domain
    return domain


def _init_worker(domain_name: str, config: str, final_k: int) -> None:
    global _DOM, _CFG, _FINAL_K
    _DOM = _load_domain(domain_name)
    _CFG = _DOM.load_config(str(BOLT_ROOT / config))
    _FINAL_K = final_k


def _task_value(job: tuple) -> dict:
    arm, milestone, task_idx, bo_dir, csv_path = job
    bo_dir, csv_path = Path(bo_dir), Path(csv_path)
    pool = _DOM.read_pool_size(bo_dir, task_idx)
    if _DOM.NAME == "peptide":
        from .true_budget import both_series

        series, _, _ = both_series(_DOM, _CFG, task_idx, pd.read_csv(csv_path), pool)
    else:
        series = _DOM.running_best_series(_CFG, task_idx, csv_path, pool)
    init = float(series.iloc[0]) if len(series) else float("nan")
    final = float(series.loc[_FINAL_K]) if len(series) and _FINAL_K in series.index else float("nan")
    return {"arm": arm, "milestone": milestone, "task_idx": task_idx, "init": init, "final": final}


def _bo_dir(domain_name: str, run_dir: Path, arm: str, milestone: int, task_set: str) -> Path:
    if domain_name == "peptide":
        return run_dir / "eval_fixed_target_bo" / task_set / f"{arm}-{milestone}__target1000"
    return run_dir / "heldout" / f"{arm}-{milestone}"


def collect(domain_name: str, spec: dict, config: str, workers: int) -> pd.DataFrame:
    domain = _load_domain(domain_name)
    cfg = domain.load_config(str(BOLT_ROOT / config))
    tasks = domain.task_indices(cfg, spec["task_set"])
    jobs = []
    for arm in ARMS:
        run_dir = BOLT_ROOT / spec["run_dirs"][arm]
        for m in PLOT_MILESTONES:
            bo = _bo_dir(domain_name, run_dir, arm, m, spec["task_set"])
            if not bo.is_dir():
                raise SystemExit(f"missing eval dir {bo}")
            for t in tasks:
                csv = bo / domain.trajectory_csv_name(t)
                if not csv.exists():
                    raise SystemExit(f"missing trajectory {csv}")
                jobs.append((arm, m, t, str(bo), str(csv)))
    print(f"{domain_name}: {len(jobs)} trajectories, {workers} workers", flush=True)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(domain_name, config, spec["final_k"])
    ) as ex:
        rows = list(ex.map(_task_value, jobs, chunksize=4))
    return pd.DataFrame(rows).sort_values(["arm", "milestone", "task_idx"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Verification against numbers the paper pipeline already produced
# --------------------------------------------------------------------------
def verify(domain_name: str, per_task: pd.DataFrame, spec: dict) -> None:
    means = per_task.groupby(["arm", "milestone"])[["init", "final"]].mean()
    counts = per_task.groupby(["arm", "milestone"]).task_idx.nunique()
    if not (counts == len(set(per_task.task_idx))).all() or counts.min() != 50:
        raise AssertionError(f"not 50 tasks in every cell:\n{counts}")
    results = BOLT_ROOT / "experiments" / "eval2" / "results" / domain_name

    paper = results / "paper_figures" / f"main_bo_fig1b_{domain_name}_boltorpt.csv"
    if paper.exists():
        d = pd.read_csv(paper)
        ycol = "mean_best_mic" if domain_name == "peptide" else "mean_best_score"
        checks = [("init", 0)] + ([("final", spec["final_k"])] if domain_name == "mol" else [])
        for which, k in checks:
            for (arm, m), row in means.iterrows():
                ref = d[(d.arm == arm) & (d.milestone == m) & (d.oracle_calls == k)][ycol]
                if ref.empty or abs(float(ref.iloc[0]) - row[which]) > 1e-6:
                    raise AssertionError(f"{arm}-{m} {which}: ours {row[which]} vs paper CSV {ref.tolist()}")
        print(f"verify OK: {', '.join(w for w, _ in checks)} match {paper.name}")
    else:
        print(f"verify skipped: {paper} not found")

    if domain_name == "peptide":
        tb = results / "true_budget" / "per_task_true_budget.csv"
        if tb.exists():
            t = pd.read_csv(tb)
            t = t[t.k == spec["final_k"]].groupby(["arm", "milestone"]).best_at_true_k.mean()
            for (arm, m), row in means.iterrows():
                if abs(t.loc[(arm, m)] - row["final"]) > 1e-9:
                    raise AssertionError(f"{arm}-{m} final: ours {row['final']} vs true_budget {t.loc[(arm, m)]}")
            print(f"verify OK: final (k={spec['final_k']}) matches {tb.name}")
        else:
            print(f"verify skipped: {tb} not found")


# --------------------------------------------------------------------------
# Matching BOLT to ORPT cost
# --------------------------------------------------------------------------
def _bolt_reference(vals: dict[int, np.ndarray], costs: dict[int, float], c: float, tol: float):
    ms = sorted(costs)
    if costs[ms[0]] <= c <= costs[ms[-1]]:
        for a, b in zip(ms[:-1], ms[1:]):
            if costs[a] <= c <= costs[b]:
                w = (math.log10(c) - math.log10(costs[a])) / (math.log10(costs[b]) - math.log10(costs[a]))
                return "interpolated", (1 - w) * vals[a] + w * vals[b], c, f"BOLT @ {c / 1e6:.1f}M"
    nearest = min(ms, key=lambda m: abs(math.log(costs[m] / c)))
    if abs(c / costs[nearest] - 1) <= tol:
        return "nearest", vals[nearest], costs[nearest], f"BOLT-{nearest}"
    return "none", None, None, ""


def _boot_ci(adv: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    adv = adv[~np.isnan(adv)]
    if len(adv) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(adv), size=(n_boot, len(adv)))
    means = adv[idx].mean(axis=1)
    return float(adv.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def pair_table(per_task: pd.DataFrame, costs: pd.DataFrame, spec: dict, tol: float) -> pd.DataFrame:
    sign = 1.0 if spec["lower_is_better"] else -1.0  # advantage = sign * (BOLT - ORPT)
    cost_of = {(r.arm, r.milestone): float(r.train_oracle_calls) for r in costs.itertuples()}
    bolt_costs = {m: cost_of[("BOLT", m)] for m in PLOT_MILESTONES}

    def arr(arm, m, col):
        sub = per_task[(per_task.arm == arm) & (per_task.milestone == m)].sort_values("task_idx")
        return sub[col].to_numpy(dtype=float)

    rows = []
    for m in PLOT_MILESTONES:
        c = cost_of[("ORPT-H1", m)]
        row = {"orpt_milestone": m, "orpt_cost": int(c)}
        refs = {}
        for col in ("init", "final"):
            bolt_vals = {bm: arr("BOLT", bm, col) for bm in PLOT_MILESTONES}
            pairing, ref, ref_cost, label = _bolt_reference(bolt_vals, bolt_costs, c, tol)
            refs[col] = (pairing, ref, ref_cost, label)
        pairing, _, ref_cost, label = refs["init"]
        row.update({"pairing": pairing, "bolt_reference": label,
                    "bolt_cost": int(ref_cost) if ref_cost else float("nan"),
                    "cost_ratio_orpt_over_bolt": c / ref_cost if ref_cost else float("nan")})
        for col in ("init", "final"):
            orpt = arr("ORPT-H1", m, col)
            ref = refs[col][1]
            row[f"{col}_orpt"] = float(np.nanmean(orpt))
            if ref is None:
                row.update({f"{col}_bolt": float("nan"), f"{col}_advantage": float("nan"),
                            f"{col}_ci_low": float("nan"), f"{col}_ci_high": float("nan")})
                continue
            adv = sign * (ref - orpt)
            mean, lo, hi = _boot_ci(adv)
            row.update({f"{col}_bolt": float(np.nanmean(ref[~np.isnan(adv)])), f"{col}_advantage": mean,
                        f"{col}_ci_low": lo, f"{col}_ci_high": hi})
        row["n_tasks_final"] = int((~np.isnan(arr("ORPT-H1", m, "final"))).sum())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
def milestone_table(per_task: pd.DataFrame, costs: pd.DataFrame) -> pd.DataFrame:
    g = per_task.groupby(["arm", "milestone"]).agg(
        n_tasks=("task_idx", "nunique"),
        init_mean=("init", "mean"), init_std=("init", "std"),
        final_mean=("final", "mean"), final_std=("final", "std"),
    ).reset_index()
    out = costs.merge(g, on=["arm", "milestone"])
    bolt = costs[costs.arm == "BOLT"].set_index("milestone").train_oracle_calls
    out["cost_ratio_vs_bolt_same_milestone"] = out.apply(
        lambda r: r.train_oracle_calls / bolt[r.milestone], axis=1)
    return out.sort_values(["arm", "milestone"]).reset_index(drop=True)


def write_tex(pairs: pd.DataFrame, spec: dict, path: Path, domain_name: str) -> None:
    dec = 2 if domain_name == "peptide" else 3
    f = lambda x: "--" if pd.isna(x) else f"{x:.{dec}f}"
    lines = [
        r"\begin{tabular}{rrlrrrrrr}", r"\toprule",
        r"ORPT & Cost (M) & BOLT reference & Ratio & Init ORPT / BOLT & Final ORPT & Final BOLT & "
        r"Final adv. & 95\% CI \\", r"\midrule",
    ]
    for r in pairs.itertuples():
        if r.pairing == "none":
            lines.append(rf"{r.orpt_milestone} & {r.orpt_cost / 1e6:.1f} & no BOLT counterpart & -- & "
                         rf"{f(r.init_orpt)} / -- & {f(r.final_orpt)} & -- & -- & -- \\")
            continue
        lines.append(
            rf"{r.orpt_milestone} & {r.orpt_cost / 1e6:.1f} & {r.bolt_reference} & "
            rf"{r.cost_ratio_orpt_over_bolt:.2f} & {f(r.init_orpt)} / {f(r.init_bolt)} & {f(r.final_orpt)} & "
            rf"{f(r.final_bolt)} & {f(r.final_advantage)} & [{f(r.final_ci_low)}, {f(r.final_ci_high)}] \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")
    print(f"[eval2] wrote {path}")


def plot(table: pd.DataFrame, spec: dict, out_dir: Path, domain_name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    from ..figures import style
    from ..figures.labels import paper_arm

    style.apply_rcparams()
    w, h = style.FIGSIZE
    fig, axes = plt.subplots(1, 2, figsize=(2 * w, h))
    bolt_max = table[table.arm == "BOLT"].train_oracle_calls.max()
    orpt_min = table[table.arm == "ORPT-H1"].train_oracle_calls.min()
    for ax, (col, title) in zip(axes, (("init", "Initial pool"), ("final", "After BO"))):
        ax.axvspan(max(orpt_min, table.train_oracle_calls.min()), bolt_max, color=style.GRID_COLOR, alpha=0.5,
                   lw=0, label="cost range covered by both arms")
        for arm in ARMS:
            sub = table[table.arm == arm].sort_values("train_oracle_calls")
            label = paper_arm(arm)
            color = style.arm_color(label)
            ax.plot(sub.train_oracle_calls, sub[f"{col}_mean"], color=color, lw=style.LINEWIDTH,
                    ls="--" if arm == "BOLT" else "-", marker="o", ms=style.MARKERSIZE, label=label)
            # Put each milestone label on the side of its point that faces away from the
            # other arm's curve (so it never sits on the other line), with a white halo
            # so it stays readable where it still crosses a grid line or its own line.
            other = table[table.arm != arm].sort_values("train_oracle_calls")
            ox, oy = np.log10(other.train_oracle_calls.to_numpy()), other[f"{col}_mean"].to_numpy()
            for r in sub.itertuples():
                y = getattr(r, f"{col}_mean")
                lx = math.log10(r.train_oracle_calls)
                if ox[0] <= lx <= ox[-1]:
                    below = y < np.interp(lx, ox, oy)
                else:
                    below = arm != "BOLT"  # outside the other arm's range: default placement
                txt = ax.annotate(str(r.milestone), (r.train_oracle_calls, y), textcoords="offset points",
                                  xytext=(0, -11 if below else 6), ha="center", fontsize=6.5, color=color,
                                  zorder=6)
                txt.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
            beyond = sub[sub.train_oracle_calls > bolt_max] if arm != "BOLT" else sub.iloc[0:0]
            if len(beyond):
                ax.plot(beyond.train_oracle_calls, beyond[f"{col}_mean"], ls="none", marker="o",
                        ms=style.MARKERSIZE, mfc="white", mec=color)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        if domain_name == "peptide":
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.5, 2, 3, 5, 7)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.margins(x=0.06, y=0.15)
        ax.set_xlabel("Cumulative training oracle calls")
        ax.set_ylabel(spec["ylabel"])
        ax.set_title(title)
        style.style_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D

    handles.append(Line2D([], [], ls="none", marker="o", mfc="white", mec="#555555", ms=style.MARKERSIZE))
    labels.append("beyond BOLT's cost range")
    style.place_legend(axes[1], handles, labels)
    fig.tight_layout()
    style.savefig(fig, out_dir, f"matched_compute_{domain_name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", choices=tuple(DOMAINS), required=True)
    ap.add_argument("--config", default=None, help="Override the domain's default eval config")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--reuse-per-task", action="store_true",
                    help="Skip reading trajectories; reuse per_task_<domain>.csv from a previous run (re-plot only)")
    ap.add_argument("--tolerance", type=float, default=0.15,
                    help="Pair with the nearest BOLT milestone when ORPT's cost is this close outside BOLT's range")
    args = ap.parse_args()

    spec = DOMAINS[args.domain]
    config = args.config or spec["config"]
    out = args.out_dir or BOLT_ROOT / "experiments" / "eval2" / "results" / args.domain / "compute_matched"
    if "paper_figures" in str(out):
        raise SystemExit("refusing to write into paper_figures (live paper artifacts)")

    costs = cost_table(spec)
    print(costs.assign(M=lambda d: (d.train_oracle_calls / 1e6).round(2)).to_string(index=False), flush=True)

    saved = out / f"per_task_{args.domain}.csv"
    if args.reuse_per_task:
        # Re-cut tables/figure from the per-task values a previous run wrote (no trajectory reads).
        per_task = pd.read_csv(saved)
        print(f"reusing {saved}", flush=True)
    else:
        per_task = collect(args.domain, spec, config, args.workers)
    verify(args.domain, per_task, spec)

    table = milestone_table(per_task, costs)
    pairs = pair_table(per_task, costs, spec, args.tolerance)

    out.mkdir(parents=True, exist_ok=True)
    per_task.to_csv(out / f"per_task_{args.domain}.csv", index=False)
    table.to_csv(out / f"matched_compute_{args.domain}.csv", index=False)
    pairs.to_csv(out / f"matched_pairs_{args.domain}.csv", index=False)
    write_tex(pairs, spec, out / f"matched_pairs_{args.domain}.tex", args.domain)
    plot(table, spec, out, args.domain)

    pd.set_option("display.width", 220)
    print("\n--- per milestone ---")
    print(table[["arm", "milestone", "train_oracle_calls", "cost_ratio_vs_bolt_same_milestone", "n_tasks",
                 "init_mean", "final_mean"]].round(3).to_string(index=False))
    print("\n--- ORPT vs BOLT at similar cost (advantage > 0 favours ORPT) ---")
    print(pairs[["orpt_milestone", "orpt_cost", "pairing", "bolt_reference", "cost_ratio_orpt_over_bolt",
                 "init_orpt", "init_bolt", "init_advantage", "final_orpt", "final_bolt", "final_advantage",
                 "final_ci_low", "final_ci_high"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
