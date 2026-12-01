"""Re-cut held-out BO curves against *true* oracle-call count.

Why this exists
---------------
LOLBO's collected-data CSV appends every candidate it decodes, but the
objective caches repeats in `xs_to_scores_dict` and only increments
`num_calls` for candidates it has never scored before
(optimization/peptides/lolbo/latent_space_objective.py:38-82). So a
trajectory CSV row is NOT an oracle call: for peptide, a run that spent its
full 20,000-call budget can leave ~180,000 rows behind.

domains/peptide.py::best_objective_at_k and ::running_best_series both index
by *row* (`df.iloc[:pool_size + k]`), which silently treats row k as oracle
call k. Below k~500 the two coincide closely enough not to matter. At
k=20,000 the row axis overstates the real spend by roughly 5x, and -- the
part that actually breaks a comparison -- the two arms do not overstate by
the same factor, because they generate duplicates at different rates. The
arm that repeats itself less gets more real oracle calls for the same
nominal k.

This module recomputes the same best-so-far curve the production code
produces, changing only the x-axis: cumulative *unique* candidates rather
than cumulative rows. Feasibility masking, the sign convention and the
"no feasible row yet -> missing" rule are all taken from
running_best_series so the two differ in exactly one respect.

It writes new CSVs alongside the existing results and never overwrites them.

Run from the BOLT repo root:

    python -m experiments.eval2.compute.true_budget \\
        --domain peptide \\
        --config peptide_experiment/configs/peptide_main_bolt_fig1b.yaml \\
        --run-dir BOLT=runs/lorarank_8/peptide_main_bolt \\
        --run-dir ORPT-H1=runs/lorarank_8_orpt_h1 \\
        --milestones 126,252,378,630,900 \\
        --task-set heldout50 --target-pool-size 1000 \\
        --out-dir experiments/eval2/results/peptide/true_budget
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BOLT_ROOT = Path(__file__).resolve().parents[3]

# Budgets reported in the summary, in *true* oracle calls after the init
# pool, capped per task at that task's own achieved maximum.
#
# Peptide runs do reach very nearly the full 20,000-call budget (max_true
# ~19.9k); it simply takes ~180,000 logged rows to get there. The production
# figures truncate at `.loc[:oracle_budget]` on the ROW axis, i.e. row
# 21,000, which is only ~3-5k true calls -- so they discard roughly 75-85%
# of the oracle spend that actually happened. Going out to 20,000 here uses
# data already on disk.
#
# Top checkpoint is 19,000 rather than 20,000 deliberately: every one of the
# 500 peptide task-runs reaches 19,000 true calls, but only 152 reach exactly
# 20,000 (median max_true is 19,833). Asking for 20,000 would silently shrink
# n to ~3-6 tasks per cell and make the high-budget comparison noise.
DEFAULT_K_CHECKPOINTS = (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 15000, 19000)


def cumulative_unique(values) -> np.ndarray:
    """u[i] = number of distinct entries in values[:i+1].

    This is the oracle's own accounting: `num_calls` rises only for a
    candidate string it has not scored before.
    """
    seen: set = set()
    out = np.empty(len(values), dtype=np.int64)
    n = 0
    for i, v in enumerate(values):
        if v not in seen:
            seen.add(v)
            n += 1
        out[i] = n
    return out


def both_series(domain, cfg, task_idx: int, df: pd.DataFrame, init_size: int) -> tuple[pd.Series, pd.Series, np.ndarray]:
    """Return (true-axis series, production row-axis series) from one frame.

    Both are the same best-so-far curve over the same feasibility-masked
    running max; they differ only in what the index counts. Computed
    together because the feasibility mask is the expensive part (an
    edit-distance call per row, and peptide trajectories run to ~180k rows)
    and recomputing it per axis would double the cost of the sweep.

    The row-axis branch reproduces domains/<domain>.py::running_best_series;
    it is asserted against the real thing in verify_against_production().
    """
    if len(df) < init_size:
        return pd.Series(dtype=float), pd.Series(dtype=float), np.empty(0, dtype=np.int64)

    feasible = df["train_x"].apply(lambda seq: domain.is_feasible(cfg, task_idx, seq))
    running_max = df["train_y"].where(feasible, other=float("-inf")).cummax()

    # --- production axis: one index step per logged row ---
    tail = running_max.iloc[init_size - 1:].reset_index(drop=True)
    nom = (-tail).replace([float("inf")], float("nan"))
    nom.index.name = "oracle_calls"

    # --- true axis: one index step per distinct candidate scored ---
    uniq = cumulative_unique(df["train_x"].to_numpy())
    true_k = uniq - uniq[init_size - 1]
    frame = pd.DataFrame({"true_k": true_k, "best_y": running_max.to_numpy()})
    # Rows before the pool is exhausted collapse to k<=0; keep the pool's
    # final state as k=0 and drop the rest of that prefix.
    frame = frame[frame["true_k"] >= 0]
    # running_max is monotone, so a group's last row is also its best.
    collapsed = frame.groupby("true_k")["best_y"].last()
    full = collapsed.reindex(range(int(collapsed.index.max()) + 1)).ffill()
    true_s = (-full).replace([float("inf")], float("nan"))
    true_s.index.name = "true_oracle_calls"

    return true_s, nom, true_k


def verify_against_production(domain, cfg, task_idx: int, csv_path: Path, init_size: int, ks=(20, 50, 100, 500)) -> None:
    """Assert our row-axis reimplementation matches the production function.

    Guards the one real risk in this module: if both_series' row-axis branch
    drifts from running_best_series, the 'corrected vs published' comparison
    would be measuring our own bug instead of the axis defect.
    """
    df = pd.read_csv(csv_path)
    _, ours, _ = both_series(domain, cfg, task_idx, df, init_size)
    theirs = domain.running_best_series(cfg, task_idx, csv_path, init_size)
    for k in ks:
        if k > min(ours.index.max(), theirs.index.max()):
            continue
        a, b = ours.loc[k], theirs.loc[k]
        if not (pd.isna(a) and pd.isna(b)) and abs(a - b) > 1e-9:
            raise AssertionError(f"row-axis mismatch task {task_idx} k={k}: ours={a} production={b}")


def _bo_dir(run_dir: Path, arm: str, milestone: int, task_set: str, target_pool_size: int) -> Path:
    return run_dir / "eval_fixed_target_bo" / task_set / f"{arm}-{milestone}__target{target_pool_size}"


def collect(
    domain,
    cfg,
    run_dirs: dict[str, Path],
    milestones: list[int],
    task_set: str,
    target_pool_size: int,
    k_checkpoints: tuple[int, ...] = DEFAULT_K_CHECKPOINTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per_task, axis_audit).

    per_task: one row per (arm, milestone, task, k) with the corrected value
    and the production value at the same *nominal* k, so the two axes can be
    compared directly.
    axis_audit: one row per (arm, milestone, task) recording how many true
    oracle calls the run actually reached and how many rows it took.
    """
    task_ids = domain.task_indices(cfg, task_set)
    per_task_rows = []
    audit_rows = []

    for arm, run_dir in run_dirs.items():
        for milestone in milestones:
            bo_dir = _bo_dir(run_dir, arm, milestone, task_set, target_pool_size)
            if not bo_dir.is_dir():
                print(f"  [skip] {arm}-{milestone}: no dir {bo_dir}")
                continue
            found = 0
            verified = False
            for task_idx in task_ids:
                csv_path = bo_dir / domain.trajectory_csv_name(task_idx)
                if not csv_path.exists():
                    continue
                pool_size = domain.read_pool_size(bo_dir, task_idx)

                if not verified:
                    # Once per (arm, milestone): prove our row-axis branch is
                    # still identical to the production function. If it ever
                    # drifts, the corrected-vs-published comparison would be
                    # measuring our own bug, so fail loudly rather than emit it.
                    verify_against_production(domain, cfg, task_idx, csv_path, pool_size)
                    verified = True

                df = pd.read_csv(csv_path)
                true_s, nom_s, true_k = both_series(domain, cfg, task_idx, df, pool_size)
                if true_s.empty:
                    continue
                found += 1

                n_rows = len(df)
                max_true = int(true_s.index.max())
                # What the published figures' x = oracle_budget actually buys:
                # they truncate at row pool_size + oracle_budget, so this is
                # the real oracle spend behind that point on the x-axis.
                cut_row = min(pool_size + cfg.oracle_budget, n_rows) - 1
                audit_rows.append({
                    "arm": arm, "milestone": milestone, "task_idx": task_idx,
                    "pool_size": pool_size, "n_rows": n_rows,
                    "max_true_oracle_calls": max_true,
                    "rows_per_true_call": round(n_rows / max(max_true, 1), 2),
                    "true_calls_at_published_cut": int(true_k[cut_row]),
                })

                for k in k_checkpoints:
                    true_val = float(true_s.loc[k]) if k <= max_true else np.nan
                    nom_val = float(nom_s.loc[k]) if (len(nom_s) and k <= nom_s.index.max()) else np.nan
                    per_task_rows.append({
                        "arm": arm, "milestone": milestone, "task_idx": task_idx,
                        "k": k,
                        "best_at_true_k": true_val,
                        "best_at_nominal_k": nom_val,
                        "reached_true_k": k <= max_true,
                    })
            print(f"  {arm}-{milestone}: {found} tasks")

    return pd.DataFrame(per_task_rows), pd.DataFrame(audit_rows)


def summarize(per_task: pd.DataFrame) -> pd.DataFrame:
    """Task-averaged curve per (arm, milestone, k).

    Averages only over tasks that actually reached k on the true axis, and
    reports that count, so a shrinking denominator can never hide inside a
    mean.
    """
    rows = []
    for (arm, milestone, k), grp in per_task.groupby(["arm", "milestone", "k"]):
        reached = grp[grp["reached_true_k"] & grp["best_at_true_k"].notna()]
        nom = grp[grp["best_at_nominal_k"].notna()]
        rows.append({
            "arm": arm, "milestone": milestone, "k": k,
            "n_tasks_true": len(reached),
            "mean_best_at_true_k": reached["best_at_true_k"].mean() if len(reached) else np.nan,
            "std_best_at_true_k": reached["best_at_true_k"].std() if len(reached) else np.nan,
            "n_tasks_nominal": len(nom),
            "mean_best_at_nominal_k": nom["best_at_nominal_k"].mean() if len(nom) else np.nan,
        })
    return pd.DataFrame(rows).sort_values(["arm", "milestone", "k"]).reset_index(drop=True)


def paired_comparison(per_task: pd.DataFrame, arm_a: str, arm_b: str) -> pd.DataFrame:
    """Per-milestone paired difference on tasks both arms reached at k.

    Positive mean_diff = arm_b better (lower MIC), matching the manuscript's
    sign convention of 'positive favours ORPT'.
    """
    rows = []
    for (milestone, k), grp in per_task.groupby(["milestone", "k"]):
        a = grp[(grp["arm"] == arm_a) & grp["best_at_true_k"].notna()].set_index("task_idx")["best_at_true_k"]
        b = grp[(grp["arm"] == arm_b) & grp["best_at_true_k"].notna()].set_index("task_idx")["best_at_true_k"]
        common = a.index.intersection(b.index)
        if len(common) < 2:
            continue
        diff = a.loc[common] - b.loc[common]
        n = len(common)
        sem = diff.std(ddof=1) / np.sqrt(n)
        rows.append({
            "milestone": milestone, "k": k, "n_common_tasks": n,
            f"mean_{arm_a}": a.loc[common].mean(),
            f"mean_{arm_b}": b.loc[common].mean(),
            "mean_diff": diff.mean(),
            "ci95_low": diff.mean() - 1.96 * sem,
            "ci95_high": diff.mean() + 1.96 * sem,
            f"{arm_b}_wins": int((diff > 0).sum()),
            "ties": int((diff == 0).sum()),
        })
    return pd.DataFrame(rows).sort_values(["milestone", "k"]).reset_index(drop=True)


def _parse_run_dirs(pairs: list[str]) -> dict[str, Path]:
    out = {}
    for pair in pairs:
        arm, _, path = pair.partition("=")
        if not path:
            raise argparse.ArgumentTypeError(f"--run-dir expects ARM=PATH, got {pair!r}")
        p = Path(path)
        out[arm] = p if p.is_absolute() else BOLT_ROOT / p
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", choices=("peptide", "mol"), required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", action="append", required=True, help="Repeatable ARM=PATH")
    ap.add_argument("--milestones", required=True, help="Comma-separated")
    ap.add_argument("--task-set", default="heldout50")
    ap.add_argument("--target-pool-size", type=int, default=1000)
    ap.add_argument("--k-checkpoints", default=None, help="Comma-separated true-budget checkpoints")
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()

    if args.domain == "peptide":
        from ..domains import peptide as domain
    else:
        from ..domains import mol as domain

    cfg = domain.load_config(args.config)
    run_dirs = _parse_run_dirs(args.run_dir)
    milestones = [int(m) for m in args.milestones.split(",") if m.strip()]
    ks = tuple(int(k) for k in args.k_checkpoints.split(",")) if args.k_checkpoints else DEFAULT_K_CHECKPOINTS

    print(f"domain={args.domain} task_set={args.task_set} milestones={milestones}")
    per_task, audit = collect(domain, cfg, run_dirs, milestones, args.task_set, args.target_pool_size, ks)
    if per_task.empty:
        raise SystemExit("no trajectories found -- check --run-dir / --target-pool-size")

    summary = summarize(per_task)
    arms = sorted(run_dirs)
    paired = paired_comparison(per_task, arms[0], arms[1]) if len(arms) == 2 else pd.DataFrame()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    per_task.to_csv(out / "per_task_true_budget.csv", index=False)
    audit.to_csv(out / "axis_audit.csv", index=False)
    summary.to_csv(out / "summary_true_budget.csv", index=False)
    if not paired.empty:
        paired.to_csv(out / "paired_true_budget.csv", index=False)

    print(f"\nwrote {out}/per_task_true_budget.csv  ({len(per_task)} rows)")
    print(f"wrote {out}/axis_audit.csv            ({len(audit)} rows)")
    print(f"wrote {out}/summary_true_budget.csv   ({len(summary)} rows)")
    if not paired.empty:
        print(f"wrote {out}/paired_true_budget.csv    ({len(paired)} rows)")

    print("\n--- axis inflation (mean rows per true oracle call) ---")
    print(audit.groupby(["arm", "milestone"])[["n_rows", "max_true_oracle_calls", "rows_per_true_call"]]
          .mean().round(1).to_string())


if __name__ == "__main__":
    main()
