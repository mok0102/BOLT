"""Baseline arms for the mol domain, ported from peptide_experiment/ (read-only
reference, never imported -- isolation contract): STBO (no module -- see
eval_bo.py), MTBO + POGPE/SGPE (gp_transfer.py), OptFormer (optformer.py).
LLAMBO is not ported. Everything here is new modules on purpose: nothing in the
shared steps.py/orpt.py/config.py hot path is edited beyond defaulted config
fields, so live training processes (which spawn workers that re-import those
modules) are unaffected. bo_runner.py documents how the surrogate arms reuse
steps.mol_run_bo unchanged.
"""
