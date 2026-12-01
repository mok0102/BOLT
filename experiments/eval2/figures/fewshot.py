"""fig:fewshot -- best-of-k proposal quality vs. k
(number of valid unique proposal samples), one line per arm, log-x.

Reads summary_incumbent_vs_pool_size.csv only -- no config/manifest needed,
this experiment doesn't depend on oracle_budget at all. reference_lines is
the one exception: self-seeding arms (STBO/MTBO/POGPE/SGPE) have no "raw
proposal, best-of-k" curve of their own (they build a pool by mutation, not
LLM sampling), so instead of a curve they get a single horizontal dotted
line at their own final-BO outcome, computed by the caller (main_bo.py's
raw-trajectory helpers, same as main_results_table.py) and passed in
pre-computed -- this module still never touches oracle_budget/cfg itself.
Neither run_eval.sh (peptide) nor its mol equivalent actually passes
reference_lines, so in practice this only ever plots the LLM-checkpoint arms
(BOLT/ORPT-H1/OptFormer for mol; domains/mol.py's own docstring on why the
self-seeding arms have no raw-proposal data to plot in the first place).

UPDATE 2026-10-11 (mol): column is "mean_incumbent_score" (mol's already
maximize-oriented score), not peptide's "mean_incumbent_mic" -- see
compute/incumbent.py's own docstring. Default y-axis is linear, not log:
mol's score can be <= 0 (unlike MIC, a strictly positive concentration), so
a log axis would silently clip/hide those points -- see figures/main_bo.py's
own docstring for the identical fix there.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from ..core.results_io import load_summary_incumbent
from ..core.spec import DOMAIN_SLUG
from . import style
from .labels import paper_arm


def generate(
    milestone: int,
    results_dirs: str | Path | list[str | Path],
    task_set: str,
    out_dir: Path,
    reference_lines: list[tuple[str, str, float]] | None = None,  # (arm, label, final_bo_value)
    exclude_arms: list[str] | None = None,
    domain_slug: str = DOMAIN_SLUG,
) -> Path | None:
    df = load_summary_incumbent(results_dirs)
    if df.empty:
        print("[eval2.fewshot] no summary_incumbent_vs_pool_size.csv found, skipping")
        return None

    sub = df[(df["milestone"] == milestone) & (df["task_set"] == task_set)]
    if exclude_arms:
        # Multiple internal arms can map to the same paper_arm() label (e.g.
        # ORPT-MI and ORPT-H1 both collapse to "ORPT") -- groupby("arm")
        # below groups on the raw column, so combining results_dirs that
        # contain both at the same milestone would draw two identically
        # colored/labeled "ORPT-<m>" lines on top of each other. Drop
        # whichever variant this call isn't about before that groupby runs.
        sub = sub[~sub["arm"].isin(exclude_arms)]
    if sub.empty:
        print(f"[eval2.fewshot] milestone={milestone} task_set={task_set}: no rows, skipping")
        return None

    style.apply_rcparams()
    fig, ax = plt.subplots(figsize=style.FIGSIZE)

    plotted_any = False
    for arm, arm_rows in sub.groupby("arm"):
        arm_rows = arm_rows.sort_values("n_proposals")
        label = f"{paper_arm(arm)}-{milestone}"
        ax.plot(
            arm_rows["n_proposals"],
            arm_rows["mean_incumbent_score"],
            color=style.arm_color(paper_arm(arm)),
            linewidth=style.LINEWIDTH,
            marker="o",
            markersize=style.MARKERSIZE,
            label=label,
        )
        plotted_any = True

    for arm, label, value in reference_lines or []:
        ax.axhline(value, color=style.arm_color(paper_arm(arm)), linestyle=":", linewidth=style.LINEWIDTH, label=label)
        plotted_any = True

    if not plotted_any:
        plt.close(fig)
        return None

    style.style_axis(ax)
    ax.set_xlabel("Number of proposal samples (k)")
    ax.set_ylabel("Best-of-k score")
    style.place_legend(ax)

    name = f"fewshot_{domain_slug}"
    export = sub[["n_proposals", "arm", "mean_incumbent_score"]].copy()
    export["arm"] = export["arm"].map(paper_arm)
    export = export.rename(columns={"n_proposals": "Number of proposal samples", "arm": "model", "mean_incumbent_score": "y"})
    export["kind"] = "proposal_quality"
    ref_rows = pd.DataFrame([
        {"Number of proposal samples": None, "model": label, "y": value, "kind": "final_bo_reference"}
        for _arm, label, value in (reference_lines or [])
    ])
    export = pd.concat([export, ref_rows], ignore_index=True).sort_values(["kind", "model", "Number of proposal samples"]).reset_index(drop=True)
    style.save_csv(export, out_dir, name)
    return style.savefig(fig, out_dir, name)
