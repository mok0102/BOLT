"""Presentation-layer constants for the peptide figures and tables.

Only values that are genuinely about *how the paper reports results* live
here. Anything the experiment itself defines -- oracle_budget, init_size,
milestones, table_k_checkpoints -- is read from the run's own cfg instead,
so there is never a second copy to drift out of sync with the yaml that
actually produced the numbers.
"""

from __future__ import annotations

# Default slug used in output filenames (main_bo_<slug>.png,
# ablation_<slug>.tex, ...).
# UPDATE 2026-10-10: this branch was mol-dedicated -- domains/peptide.py was
# unused dead code here and domains/mol.py was wired in everywhere peptide
# used to be.
# UPDATE 2026-11-11: no longer true. cli.py takes --domain {peptide,mol} and
# resolves the domain module at run time (same pattern as
# compute/true_budget.py), so both domains work from this branch. The figure
# modules now take the slug as a parameter and derive it from domain.NAME;
# this constant is only the fallback default for direct callers that pass
# nothing, and it keeps the historical mol default for them.
DOMAIN_SLUG = "mol"

# fig:scaling panel (a)'s representative k, per paper/experiments.tex.
SCALING_K = 200

# Arms fig:main-bo / fig:fewshot / fig:scaling expect, in paper-label space
# (see figures/labels.py::paper_arm -- ORPT-H1 displays as "ORPT"). No LLAMBO
# -- it has no mol port (see domains/mol.py's own docstring).
#
# NOTE (verified by grep, 2026-11-11): nothing in this repo reads this
# constant -- every figure module takes its arms from the run dirs / arm specs
# it is handed, not from here. Kept as documentation of the intended arm set,
# deliberately NOT deleted, but do not treat it as a live allow-list: adding an
# arm here has no effect, and ORPT-H0 is plotted today without appearing in it.
MAIN_BO_ARMS = ("BOLT", "ORPT", "STBO", "MTBO", "POGPE", "SGPE", "OptFormer")
