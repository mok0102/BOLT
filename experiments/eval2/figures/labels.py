"""Internal arm names -> the terminology paper/experiments.tex uses."""

from __future__ import annotations

# Internal arm name -> paper terminology. ORPT-MI and ORPT-H1 are both
# internal names for the paper's single "ORPT" method.
#
# ORPT-H0 is deliberately ABSENT from this map, so paper_arm("ORPT-H0")
# returns "ORPT-H0" unchanged and the rollout-horizon ablation can never be
# collapsed into -- or mistaken for -- the proposed method.
#
# UPDATE 2026-11-11: the old note here said main_bo.py/fewshot.py/scaling.py
# "should never see an ORPT-H0 row" because that arm only lived in
# arm_specs/ablation.yaml. That is no longer the contract: ORPT-H0 is now also
# reported alongside the baselines in tab:main-results and in the
# all-baselines fig1b variants, when an H0 run dir is supplied (see
# main_results_table.py and main_bo.py::_fig1b_series). It keeps its own
# colour (#F39B7F) and stays labelled "ORPT-H0" there. The dedicated
# BOLT-vs-ORPT scaling figure (..._boltorpt) still excludes it.
PAPER_ARM_NAME: dict[str, str] = {
    "ORPT-MI": "ORPT",
    "ORPT-H1": "ORPT",
}


def paper_arm(name: str) -> str:
    return PAPER_ARM_NAME.get(name, name)


# Rows for tab:ablation, in the paper's fixed order.
ABLATION_ROW_ORDER = ["Supervised proposal", "Zero-step outcome ranking", "One-step outcome ranking"]

ABLATION_ARM_TO_ROW: dict[str, str] = {
    "BOLT": "Supervised proposal",
    "ORPT-H0": "Zero-step outcome ranking",
    "ORPT-H1": "One-step outcome ranking",
}
