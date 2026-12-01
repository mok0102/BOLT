"""Equal-compute comparison at milestone 900 (paper appendix), peptide and mol.

Arms (an arm is used only if its 50-task held-out eval is complete on disk; see KNOWN_FALLBACK for the one tolerated exception):
  BOLT          the paper's BOLT-900.
  BOLT-matched  BOLT whose per-task BO used ORPT-900's average per-task oracle budget
                (ORPT-900 total training oracle / 900 tasks), then one SFT at m=900.
  SFT-ORPT      the ORPT-H1 chain's own SFT checkpoint at m=900 (DPO's init), retrained
                because the original was deleted. Pre-DPO. Not the paper's BOLT.
  ORPT          ORPT-H1-900 (the DPO checkpoint).

Run (from the repo root):
  python -m experiments.eval2.compute.arm_compare --domain peptide|mol [--workers N] [--out-dir D]

Metric: feasible-only running best at the end of the initial pool (k=0) and at final_k, averaged
over the 50 held-out tasks. Peptide uses the TRUE oracle-call axis (final k = 19,000 calls); mol
final k = 5,000. Per-task values come from matched_compute._task_value, so the numbers follow the
same code path as the earlier matched-compute analysis.
Paired advantage: positive favours the FIRST-named arm; 95% CI is a paired percentile bootstrap
over tasks (10,000 resamples, seed 0).
Figures: equal_compute_<domain>.png (per-arm dot + CI) and equal_compute_curve_<domain>.png (the
matched_compute cost curve with BOLT-matched / SFT-ORPT added as points; the curves are read from
results/<domain>/compute_matched/, not recomputed).
Never writes into paper_figures. Not wired into cli.py (same convention as true_budget.py).
"""

from __future__ import annotations

import argparse
import textwrap
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .matched_compute import (
    BOLT_ROOT,
    CHAIN_SCHEDULE,
    DOMAINS,
    ORPT_EXTRA_PER_TASK,
    _bo_dir,
    _boot_ci,
    _init_worker,
    _load_domain,
    _task_value,
    training_cost,
)

MILESTONE = 900

# key -> (run dir, arm name used in the eval directory name). The retrained SFT and the matched
# BOLT are stored under the arm name "BOLT" (it selects checkpoints/BOLT-900 in their own run dir).
RUNS = {
    "peptide": {
        "BOLT": ("runs/lorarank_8/peptide_main_bolt", "BOLT"),
        "BOLT-matched": ("runs/lorarank_8_bolt_matched", "BOLT"),
        "SFT-ORPT": ("runs/lorarank_8_orpt_h1_sft900", "BOLT"),
        "ORPT": ("runs/lorarank_8_orpt_h1", "ORPT-H1"),
        "ORPT-inc": ("runs/lorarank_8_orpt_inc", "ORPT-H1"),
        "ORPT-plus": ("runs/lorarank_8_orpt_plus", "ORPT-H1"),
        "BOLT-29M": ("runs/lorarank_8_bolt_matched_29m", "BOLT"),
    },
    "mol": {
        "BOLT": ("runs/mol/mol_main_bolt", "BOLT"),
        "BOLT-matched": ("runs/mol/mol_bolt_matched", "BOLT"),
        "SFT-ORPT": ("runs/mol/mol_orpt_h1_sft900", "BOLT"),
        "ORPT": ("runs/mol/mol_main_orpt_h1", "ORPT-H1"),
    },
}
MATCHED_YAML = {
    "peptide": "peptide_experiment/configs/lorarank_8_bolt_matched.yaml",
    "mol": "mol_experiment/configs/mol_bolt_matched.yaml",
}
# Milestone-126 mode (--milestone 126): one online round only (no accumulated checkpoint feedback). ORPT-126 costs
# 126 x (per_task_bo + 11,600) = 4.11M peptide / 2.22M mol, i.e. 32,600 / 17,600 per task, and the matched BOLT is run with
# exactly that per-task budget (peptide: 1,000 init + 31,600 BO; mol: 1,000 init + 16,600 BO).
RUNS_M126 = {
    "peptide": {
        "BOLT": ("runs/lorarank_8/peptide_main_bolt", "BOLT"),
        "BOLT-matched": ("runs/lorarank_8_bolt_matched_m126", "BOLT"),
        "ORPT": ("runs/lorarank_8_orpt_h1", "ORPT-H1"),
    },
    "mol": {
        "BOLT": ("runs/mol/mol_main_bolt", "BOLT"),
        "BOLT-matched": ("runs/mol/mol_bolt_matched_m126", "BOLT"),
        "ORPT": ("runs/mol/mol_main_orpt_h1", "ORPT-H1"),
    },
}
MATCHED_YAML_M126 = {
    "peptide": "peptide_experiment/configs/lorarank_8_bolt_matched_m126.yaml",
    "mol": "mol_experiment/configs/mol_bolt_matched_m126.yaml",
}
# family sets the colour (paper palette), the marker tells the variant apart.
#
# Every arm here is a m=900 model (all 900 training tasks), so every label carries "-900" and the
# reader sees at once that the arms differ in budget / training recipe, not in the number of tasks.
# The dict KEYS stay as they are (they are CSV column names); only the displayed labels carry -900.
ARM_DEFS = {
    "BOLT": dict(label="BOLT-900", family="BOLT", marker="o"),
    "BOLT-matched": dict(label="BOLT-900\n(ORPT-matched\nbudget)", family="BOLT", marker="s"),
    "SFT-ORPT": dict(label="SFT-900\n(ORPT chain,\npre-DPO)", family="ORPT", marker="D"),
    "ORPT": dict(label="ORPT-900", family="ORPT", marker="o"),
    # Peptide-only ORPT variants (see runs/lorarank_8_orpt_plus): pair construction done once per task (incremental),
    # and, for ORPT-plus, SFT data = BO trajectory + the task's first-milestone scored pool. Both cost ~29.3M.
    "ORPT-inc": dict(label="ORPT-900\n(incremental\npairs)", family="ORPT", marker="^"),
    "ORPT-plus": dict(label="ORPT-900\n(pool SFT data,\nincremental\npairs)", family="ORPT", marker="v"),
    # Peptide-only: BOLT whose per-task BO budget matches ORPT-inc / ORPT-plus (29.34M = 1,000 init + 31,600 BO per task).
    "BOLT-29M": dict(label="BOLT-900\n(ORPT-inc/plus-\nmatched budget)", family="BOLT", marker="P"),
}
# (first, second, name). Positive advantage favours `first`.
PAIRS = [
    ("ORPT", "BOLT-matched", "ORPT-900 vs BOLT-900 (ORPT-matched budget)"),
    ("ORPT", "SFT-ORPT", "ORPT-900 (DPO) vs SFT-900 (ORPT chain)"),
    ("BOLT-matched", "BOLT", "BOLT-900 (ORPT-matched budget) vs BOLT-900 (standard budget)"),
    # peptide ORPT variants (pre-specified; pairs with a missing arm are skipped)
    ("ORPT-inc", "ORPT", "ORPT-900 (incremental pairs) vs ORPT-900"),
    ("ORPT-inc", "BOLT", "ORPT-900 (incremental pairs) vs BOLT-900 (standard budget)"),
    ("ORPT-plus", "ORPT-inc", "ORPT-900 (pool SFT data) vs ORPT-900 (incremental pairs)"),
    ("ORPT-plus", "ORPT", "ORPT-900 (pool SFT data) vs ORPT-900"),
    ("ORPT-plus", "BOLT-matched", "ORPT-900 (pool SFT data) vs BOLT-900 (ORPT-matched budget)"),
    ("ORPT-plus", "SFT-ORPT", "ORPT-900 (pool SFT data) vs SFT-900 (ORPT chain)"),
    # cost-matched at 29.3M (peptide)
    ("ORPT-inc", "BOLT-29M", "ORPT-900 (incremental pairs) vs BOLT-900 (same 29.3M budget)"),
    ("ORPT-plus", "BOLT-29M", "ORPT-900 (pool SFT data) vs BOLT-900 (same 29.3M budget)"),
    ("BOLT-29M", "BOLT", "BOLT-900 (29.3M budget) vs BOLT-900 (standard budget)"),
]


def train_oracle_calls(spec: dict, key: str) -> int:
    per_task = spec["per_task_bo"]
    orpt900 = training_cost("ORPT-H1", MILESTONE, per_task)
    if key == "BOLT":
        return training_cost("BOLT", MILESTONE, per_task)
    if key == "SFT-ORPT":  # everything before the m=900 pair construction
        return per_task * MILESTONE + ORPT_EXTRA_PER_TASK * sum(m for m in CHAIN_SCHEDULE if m < MILESTONE)
    if key in ("ORPT-inc", "ORPT-plus", "BOLT-29M"):  # BO trajectories + pair construction ONCE per task (pool reused for SFT data)
        return per_task * MILESTONE + ORPT_EXTRA_PER_TASK * MILESTONE
    return orpt900  # ORPT, and BOLT-matched by construction


# Held-out tasks an arm's eval did NOT run because the eval's own feasibility gate dropped them (the model produced
# fewer than the minimum number of feasible candidates after 5 sampling attempts; see eval_shard2.log of
# runs/lorarank_8_bolt_matched: "[task 929] ... (3 feasible, 3 unique found)", coverage 15/16 in shard 2).
# For such a task the arm falls back to BO from a random (reference-mutation) init, i.e. the already-evaluated
# STBO-0 run on the same held-out task with the same eval BO settings: (run dir, eval arm, milestone).
# Only these exact tasks may be filled this way; any other missing task still skips the whole arm
# (an eval that is still running must never be mistaken for a finished one).
# Currently empty: task 929 of BOLT-matched was later run with the eval gate lowered to 3 feasible candidates
# (runs/lorarank_8_bolt_matched/eval_t929.log), so no fallback is needed. The mechanism is kept for reference.
KNOWN_FALLBACK: dict = {}


def check_matched_budget(domain_name: str, spec: dict) -> None:
    """The matched config's per-task budget must equal ORPT-900's total / 900."""
    cfg = yaml.safe_load((BOLT_ROOT / MATCHED_YAML[domain_name]).read_text())
    per_task = cfg["init_size"] + cfg["oracle_budget"]
    want = training_cost("ORPT-H1", MILESTONE, spec["per_task_bo"]) / MILESTONE
    if per_task != want:
        raise AssertionError(f"{MATCHED_YAML[domain_name]}: init+budget = {per_task}, ORPT-900 average is {want}")


def collect(domain_name: str, spec: dict, workers: int) -> pd.DataFrame:
    domain = _load_domain(domain_name)
    cfg = domain.load_config(str(BOLT_ROOT / spec["config"]))
    tasks = domain.task_indices(cfg, spec["task_set"])
    jobs = []
    for key, (run_dir, arm) in RUNS[domain_name].items():
        bo = _bo_dir(domain_name, BOLT_ROOT / run_dir, arm, MILESTONE, spec["task_set"])
        csvs = [bo / domain.trajectory_csv_name(t) for t in tasks]
        missing = {t for t, c in zip(tasks, csvs) if not c.exists()}
        fallback = KNOWN_FALLBACK.get((domain_name, key), {})
        fb_jobs = []
        for t in sorted(missing & set(fallback)):
            fb_run, fb_arm, fb_ms = fallback[t]
            fb_bo = _bo_dir(domain_name, BOLT_ROOT / fb_run, fb_arm, fb_ms, spec["task_set"])
            fb_csv = fb_bo / domain.trajectory_csv_name(t)
            if fb_csv.exists():
                fb_jobs.append((key, MILESTONE, t, str(fb_bo), str(fb_csv)))
                print(f"{key}: task {t} not run by the eval's feasibility gate -> random-init fallback {fb_arm}-{fb_ms}",
                      flush=True)
        if len(missing) != len(fb_jobs):
            print(f"skip {key}: {len(tasks) - len(missing)}/{len(tasks)} held-out tasks at {bo}", flush=True)
            continue
        jobs += [(key, MILESTONE, t, str(bo), str(c)) for t, c in zip(tasks, csvs) if t not in missing] + fb_jobs
    if not jobs:
        raise SystemExit("no arm has a complete eval")
    print(f"{domain_name}: {len(jobs)} trajectories, {workers} workers", flush=True)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(domain_name, spec["config"], spec["final_k"])
    ) as ex:
        rows = list(ex.map(_task_value, jobs, chunksize=2))
    df = pd.DataFrame(rows).drop(columns="milestone")
    return df.sort_values(["arm", "task_idx"]).reset_index(drop=True)


def verify(domain_name: str, per_task: pd.DataFrame) -> None:
    """BOLT and ORPT must reproduce the earlier matched-compute per-task values exactly."""
    ref_path = BOLT_ROOT / "experiments/eval2/results" / domain_name / "compute_matched" / f"per_task_{domain_name}.csv"
    ref = pd.read_csv(ref_path)
    ref = ref[ref.milestone == MILESTONE].replace({"arm": {"ORPT-H1": "ORPT"}})
    for key in ("BOLT", "ORPT"):
        a = per_task[per_task.arm == key].set_index("task_idx").sort_index()
        b = ref[ref.arm == key].set_index("task_idx").sort_index()
        if len(a) == 0:
            continue
        for col in ("init", "final"):
            if not np.allclose(a[col].to_numpy(), b[col].to_numpy(), equal_nan=True, rtol=0, atol=1e-9):
                raise AssertionError(f"{domain_name} {key} {col} differs from {ref_path}")
    print("verified: BOLT / ORPT per-task values equal the earlier matched-compute output", flush=True)


def _mean_ci(x: np.ndarray) -> tuple[float, float, float]:
    return _boot_ci(np.asarray(x, dtype=float))


def arm_table(per_task: pd.DataFrame, spec: dict) -> pd.DataFrame:
    rows = []
    for key in ARM_DEFS:
        g = per_task[per_task.arm == key]
        if g.empty:
            continue
        row = {"arm": key, "train_oracle_calls": train_oracle_calls(spec, key)}
        for col in ("init", "final"):
            v = g[col].to_numpy(dtype=float)
            m, lo, hi = _mean_ci(v)
            row.update({f"{col}_mean": m, f"{col}_sd": float(np.nanstd(v, ddof=1)),
                        f"{col}_ci_low": lo, f"{col}_ci_high": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def pair_table(per_task: pd.DataFrame, spec: dict) -> pd.DataFrame:
    sign = 1.0 if spec["lower_is_better"] else -1.0  # advantage = sign * (second - first)
    wide = {c: per_task.pivot(index="task_idx", columns="arm", values=c) for c in ("init", "final")}
    rows = []
    for first, second, name in PAIRS:
        if first not in wide["init"].columns or second not in wide["init"].columns:
            continue
        row = {"comparison": name, "first": first, "second": second}
        for col in ("init", "final"):
            adv = sign * (wide[col][second] - wide[col][first]).to_numpy(dtype=float)
            m, lo, hi = _boot_ci(adv)
            ok = ~np.isnan(adv)  # tasks both arms have; the arm means below use the same tasks as the difference
            row.update({f"{col}_{first}": float(wide[col][first].to_numpy(dtype=float)[ok].mean()),
                        f"{col}_{second}": float(wide[col][second].to_numpy(dtype=float)[ok].mean()),
                        f"{col}_advantage": m, f"{col}_ci_low": lo, f"{col}_ci_high": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def write_tex(arms: pd.DataFrame, pairs: pd.DataFrame, spec: dict, path: Path, domain_name: str) -> None:
    d = 2 if domain_name == "peptide" else 3
    unit = "MIC (lower is better)" if domain_name == "peptide" else "affinity (higher is better)"
    lines = [
        r"\begin{tabular}{lrcc}", r"\toprule",
        rf"Arm & Train oracle (M) & Initial pool, {unit} & After BO \\", r"\midrule",
    ]
    for r in arms.itertuples():
        lab = ARM_DEFS[r.arm]["label"].replace("\n", " ")
        lines.append(rf"{lab} & {r.train_oracle_calls / 1e6:.2f} & {r.init_mean:.{d}f} $\pm$ {r.init_sd:.{d}f} "
                     rf"& {r.final_mean:.{d}f} $\pm$ {r.final_sd:.{d}f} \\")
    lines += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", "",
              r"\begin{tabular}{lcc}", r"\toprule",
              r"Comparison (positive favours the first arm) & Initial pool advantage [95\% CI] & After BO advantage [95\% CI] \\",
              r"\midrule"]
    for r in pairs.itertuples():
        lines.append(rf"{r.comparison} & {r.init_advantage:+.{d}f} [{r.init_ci_low:.{d}f}, {r.init_ci_high:.{d}f}] "
                     rf"& {r.final_advantage:+.{d}f} [{r.final_ci_low:.{d}f}, {r.final_ci_high:.{d}f}] \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines))


def _value_label(ax, x: float, y: float, text: str, k: int) -> None:
    """Value label whose first k characters are gray (shared by every arm) and the rest dark (they differ).

    Gray vs dark is a typographic emphasis, not a series colour: hue stays reserved for the arm family.
    """
    from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

    # One white backing box for the whole label. A per-piece text halo would let the dark digits' halo
    # erase the last gray digit next to them.
    areas = [TextArea(s, textprops=dict(fontsize=7, color=c))
             for s, c in ((text[:k], "#9a9a9a"), (text[k:], "#222222")) if s]
    box = HPacker(children=areas, align="baseline", pad=0, sep=0)
    ax.add_artist(AnnotationBbox(box, (x, y), xybox=(0, 4), xycoords="data", boxcoords="offset points",
                                 box_alignment=(0.5, 0), pad=0.2, zorder=6, frameon=True,
                                 bboxprops=dict(boxstyle="square,pad=0.0", fc="white", ec="none", alpha=0.85)))


def plot(arms: pd.DataFrame, spec: dict, out_dir: Path, domain_name: str) -> None:
    import os

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..figures import style

    style.apply_rcparams()
    w, h = style.FIGSIZE
    fig, axes = plt.subplots(1, 2, figsize=(2.2 * w, h * 1.1))
    d = 2 if domain_name == "peptide" else 3
    x = np.arange(len(arms))
    for ax, (col, title) in zip(axes, (("init", "Initial pool"), ("final", "After BO"))):
        labels = [f"{getattr(r, f'{col}_mean'):.{d}f}" for r in arms.itertuples()]
        k = min(len(os.path.commonprefix(labels)), min(len(s) for s in labels) - 1)
        k = k if k >= 3 else 0  # grey only when at least the first decimal is shared (e.g. "6.5"); else no emphasis
        for i, r in enumerate(arms.itertuples()):
            df = ARM_DEFS[r.arm]
            color = style.arm_color(df["family"])
            m, lo, hi = getattr(r, f"{col}_mean"), getattr(r, f"{col}_ci_low"), getattr(r, f"{col}_ci_high")
            ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color=color, lw=1.4, capsize=3, zorder=3)
            ax.plot(i, m, ls="none", marker=df["marker"], ms=style.MARKERSIZE + 1, color=color,
                    mfc=color if r.arm in ("BOLT", "ORPT") else "white", mec=color, mew=1.6, zorder=4)
            _value_label(ax, i, hi, labels[i], k)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{ARM_DEFS[r.arm]['label']}\n{r.train_oracle_calls / 1e6:.1f}M" for r in arms.itertuples()],
                           fontsize=7)
        ax.set_xlim(-0.6, len(arms) - 0.4)
        ax.margins(y=0.18)
        ax.set_ylabel(spec["ylabel"])
        ax.set_title(title)
        style.style_axis(ax)
    fig.text(0.01, 0.005, "Bars: 95% bootstrap CI of the mean over the held-out tasks. Arms share the same tasks, so "
             "differences are tested paired by task (see the paired figure), not by overlap of these bars.\n"
             "Value labels: digits shared by all arms in a panel are gray, digits that differ are dark. "
             "This marks where the numbers differ; it does not mean the difference is significant.",
             fontsize=6.5, color="#555555", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    style.savefig(fig, out_dir, f"equal_compute_{domain_name}")


def plot_paired(pairs: pd.DataFrame, per_task: pd.DataFrame, arms: pd.DataFrame, spec: dict, out_dir: Path,
                domain_name: str) -> None:
    """Paired advantage per comparison, in score units, with a zero line (forest plot).

    This is the figure to read when arm differences are small next to the task-to-task spread (mol:
    differences of 0.02-0.05 on scores that vary by ~0.9 across tasks). Dot = mean paired difference over
    the held-out tasks, bar = paired bootstrap 95% CI (from `pairs`). Filled dot: CI excludes 0. Hollow dot:
    CI includes 0. Positive favours the first-named arm. CIs are not adjusted for multiple comparisons.
    Also writes the numbers behind the figure to equal_compute_paired_<domain>.csv.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    from ..figures import style

    d = 2 if domain_name == "peptide" else 3
    sign = 1.0 if spec["lower_is_better"] else -1.0
    wide = {c: per_task.pivot(index="task_idx", columns="arm", values=c) for c in ("init", "final")}
    rows = []
    for r in pairs.itertuples():
        for col in ("init", "final"):
            adv = sign * (wide[col][r.second] - wide[col][r.first]).to_numpy(dtype=float)
            adv = adv[~np.isnan(adv)]
            rows.append({
                "comparison": r.comparison, "first": r.first, "second": r.second, "panel": col,
                "advantage": getattr(r, f"{col}_advantage"), "ci_low": getattr(r, f"{col}_ci_low"),
                "ci_high": getattr(r, f"{col}_ci_high"),
                "sd_of_task_differences": float(np.std(adv, ddof=1)),
            })
    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir / f"equal_compute_paired_{domain_name}.csv", index=False)
    task_sd = float(arms[["init_sd", "final_sd"]].to_numpy().mean())

    style.apply_rcparams()
    w, h = style.FIGSIZE
    n = len(pairs)
    fig, axes = plt.subplots(1, 2, figsize=(2.3 * w, 0.30 * h * max(n, 2) + 1.25), sharey=True)
    # one symmetric x range for both panels so they are comparable; ticks in score units
    raw = 1.4 * float(np.abs(tab[["ci_low", "ci_high"]].to_numpy()).max())
    mag = 10 ** np.floor(np.log10(raw))
    lim = float(np.ceil(raw / mag * 2) / 2 * mag)  # round up to 1, 1.5, 2, 2.5, ... x 10^k
    for ax, (col, title) in zip(axes, (("init", "Initial pool"), ("final", "After BO"))):
        ax.axvline(0, color="#444444", lw=1.0, zorder=2)
        for i, r in enumerate(pairs.itertuples()):
            t = tab[(tab.comparison == r.comparison) & (tab.panel == col)].iloc[0]
            color = style.arm_color(ARM_DEFS[r.first]["family"])
            y = n - 1 - i
            ax.plot([t.ci_low, t.ci_high], [y, y], color=color, lw=2.2, solid_capstyle="butt", zorder=3)
            excludes_zero = t.ci_low > 0 or t.ci_high < 0
            ax.plot(t.advantage, y, ls="none", marker="o", ms=style.MARKERSIZE + 1.5, mfc=color if excludes_zero else "white",
                    mec=color, mew=1.6, zorder=4)
            txt = ax.annotate(f"{t.advantage:+.{d}f}  [{t.ci_low:+.{d}f}, {t.ci_high:+.{d}f}]", (t.advantage, y),
                              textcoords="offset points", xytext=(0, 7), ha="center", fontsize=6.5, color="#333333", zorder=6)
            txt.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-0.65, n - 0.35)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.{d - 1}f}" if abs(v) > 1e-12 else "0"))
        ax.set_yticks(range(n))
        ax.set_yticklabels([textwrap.fill(pairs.iloc[n - 1 - k].comparison, width=30, break_on_hyphens=False)
                            for k in range(n)], fontsize=7)
        quantity = spec["ylabel"].split(" (")[0]
        quantity = quantity[0].lower() + quantity[1:]  # "Best MIC" -> "best MIC" (keep the acronym)
        ax.set_xlabel(f"Paired advantage in {quantity}\n(positive favours the first arm)")
        ax.set_title(title)
        style.style_axis(ax)  # re-enables the grid, so turn the row grid off AFTER it:
        ax.grid(axis="y", visible=False)  # a row gridline would run through the CI bar
    fig.text(0.01, 0.005, "Dot: mean paired difference over the held-out tasks. Bar: paired bootstrap 95% CI (10,000 resamples), "
             "not adjusted for multiple comparisons. Filled dot: CI excludes 0. Hollow dot: CI includes 0. "
             f"For scale: scores vary by about {task_sd:.{d - 1}f} (SD) across tasks.",
             fontsize=6.5, color="#555555", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    style.savefig(fig, out_dir, f"equal_compute_paired_{domain_name}")


def plot_curve(arms: pd.DataFrame, spec: dict, out_dir: Path, domain_name: str, task_sd: float | None = None) -> None:
    """The matched_compute cost curve (same look) with the new m=900 arms added as single points.

    BOLT / ORPT curves are read from the earlier analysis' summary table, not recomputed. Only
    BOLT-matched and SFT-ORPT are taken from `arms`; they sit at their own training-oracle x.
    When the y-axes are zoomed far below the task-to-task SD (mol), a footnote says so.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    from ..figures import style

    curve_csv = BOLT_ROOT / "experiments/eval2/results" / domain_name / "compute_matched" / f"matched_compute_{domain_name}.csv"
    if not curve_csv.exists():
        print(f"skip curve figure: {curve_csv} not found", flush=True)
        return
    curve = pd.read_csv(curve_csv)
    extra = arms[arms.arm.isin(("BOLT-matched", "SFT-ORPT", "ORPT-inc", "ORPT-plus", "BOLT-29M"))]
    bolt_max = curve[curve.arm == "BOLT"].train_oracle_calls.max()
    orpt_min = curve[curve.arm == "ORPT-H1"].train_oracle_calls.min()

    style.apply_rcparams()
    w, h = style.FIGSIZE
    fig, axes = plt.subplots(1, 2, figsize=(2 * w, h))
    for ax, (col, title) in zip(axes, (("init", "Initial pool"), ("final", "After BO"))):
        ax.axvspan(orpt_min, bolt_max, color=style.GRID_COLOR, alpha=0.5, lw=0, label="cost range covered by both arms")
        for arm, label in (("BOLT", "BOLT"), ("ORPT-H1", "ORPT")):
            sub = curve[curve.arm == arm].sort_values("train_oracle_calls")
            color = style.arm_color(label)
            ax.plot(sub.train_oracle_calls, sub[f"{col}_mean"], color=color, lw=style.LINEWIDTH,
                    ls="--" if arm == "BOLT" else "-", marker="o", ms=style.MARKERSIZE, label=label)
            # Milestone label on the side facing away from the other arm's curve (as in matched_compute.plot),
            # with a white halo; outside the other curve's range, BOLT above and ORPT below.
            other = curve[curve.arm != arm].sort_values("train_oracle_calls")
            ox, oy = np.log10(other.train_oracle_calls.to_numpy()), other[f"{col}_mean"].to_numpy()
            for r in sub.itertuples():
                y, lx = getattr(r, f"{col}_mean"), np.log10(r.train_oracle_calls)
                below = y < np.interp(lx, ox, oy) if ox[0] <= lx <= ox[-1] else arm != "BOLT"
                for e in extra.itertuples():  # an m=900 single point at the same x: keep the label off it
                    if abs(np.log10(e.train_oracle_calls) - lx) < 0.02:
                        below = getattr(e, f"{col}_mean") > y
                txt = ax.annotate(str(r.milestone), (r.train_oracle_calls, y), textcoords="offset points",
                                  xytext=(0, -11 if below else 6), ha="center", fontsize=6.5, color=color, zorder=6)
                txt.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
            if arm == "ORPT-H1":
                beyond = sub[sub.train_oracle_calls > bolt_max]
                ax.plot(beyond.train_oracle_calls, beyond[f"{col}_mean"], ls="none", marker="o",
                        ms=style.MARKERSIZE, mfc="white", mec=color)
        for r in extra.itertuples():  # new arms: family colour, marker shape = variant, hollow like ARM_DEFS
            df = ARM_DEFS[r.arm]
            color = style.arm_color(df["family"])
            ax.plot(r.train_oracle_calls, getattr(r, f"{col}_mean"), ls="none", marker=df["marker"],
                    ms=style.MARKERSIZE + 1.5, mfc="none", mec=color, mew=1.6, zorder=5,
                    label=df["label"].replace("\n", " "))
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
    from matplotlib.lines import Line2D

    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], ls="none", marker="o", mfc="white", mec="#555555", ms=style.MARKERSIZE))
    labels.append("ORPT beyond BOLT's cost range")
    style.place_legend(axes[1], handles, labels)
    spans = [float(np.diff(ax.get_ylim())[0]) for ax in axes]
    if task_sd is not None and max(spans) < 0.5 * task_sd:
        fig.text(0.01, 0.005, f"Note: the y-axes are zoomed. They span only {spans[0]:.2f} (left) and {spans[1]:.2f} (right) "
                 f"score units, while scores vary by about {task_sd:.1f} (SD) across tasks. Read differences between points "
                 f"with the paired CIs in equal_compute_paired_{domain_name}.png.",
                 fontsize=6.5, color="#555555", ha="left", va="bottom")
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    else:
        fig.tight_layout()
    style.savefig(fig, out_dir, f"equal_compute_curve_{domain_name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", choices=tuple(DOMAINS), required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--milestone", type=int, choices=(900, 126), default=900,
                    help="900: all arms (default). 126: BOLT / BOLT-matched / ORPT at the first chain milestone only")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    global MILESTONE
    spec = DOMAINS[args.domain]
    suffix = "" if args.milestone == 900 else f"_m{args.milestone}"
    if args.milestone != 900:
        MILESTONE = args.milestone
        RUNS[args.domain] = RUNS_M126[args.domain]
        MATCHED_YAML[args.domain] = MATCHED_YAML_M126[args.domain]
        for df in ARM_DEFS.values():
            df["label"] = df["label"].replace("900", str(MILESTONE))
        PAIRS[:] = [(a, b, n.replace("900", str(MILESTONE))) for a, b, n in PAIRS]
        PAIRS.append(("ORPT", "BOLT", f"ORPT-{MILESTONE} vs BOLT-{MILESTONE} (standard budget)"))
    out = args.out_dir or BOLT_ROOT / "experiments" / "eval2" / "results" / args.domain / f"equal_compute{suffix}"
    if "paper_figures" in str(out):
        raise SystemExit("refusing to write into paper_figures (live paper artifacts)")

    check_matched_budget(args.domain, spec)
    per_task = collect(args.domain, spec, args.workers)
    verify(args.domain, per_task)

    # Task counts are no longer written to the tables; keep them visible on the console.
    print("tasks per arm:", per_task.groupby("arm").task_idx.nunique().to_dict(), flush=True)
    arms = arm_table(per_task, spec)
    pairs = pair_table(per_task, spec)
    out.mkdir(parents=True, exist_ok=True)
    per_task.to_csv(out / f"per_task_{args.domain}.csv", index=False)
    arms.to_csv(out / f"equal_compute_arms_{args.domain}.csv", index=False)
    pairs.to_csv(out / f"equal_compute_pairs_{args.domain}.csv", index=False)
    write_tex(arms, pairs, spec, out / f"equal_compute_{args.domain}.tex", args.domain)
    plot(arms, spec, out, args.domain)
    if len(pairs):
        plot_paired(pairs, per_task, arms, spec, out, args.domain)
    plot_curve(arms, spec, out, args.domain, task_sd=float(arms[["init_sd", "final_sd"]].to_numpy().mean()))

    pd.set_option("display.width", 220)
    print(f"\n--- arms (m={MILESTONE}) ---")
    print(arms.round(3).to_string(index=False))
    if len(pairs):
        print("\n--- paired comparisons (advantage > 0 favours the first-named arm) ---")
        print(pairs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
