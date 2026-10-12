"""Runs steps.mol_run_bo with a different surrogate (MTBO's pretrained GP, POGPE/SGPE's
PoE ensemble) WITHOUT editing steps.py.

mol_run_bo hardcodes LOLBOState(surrogate_type="gp_dkl", ...) but already imports
LOLBOState inside the function body, so a context manager that temporarily swaps
mol_lolbo.lolbo.LOLBOState for a thin wrapper (forcing the extra constructor kwargs)
reuses mol_run_bo's entire loop/termination/CSV logic unchanged -- the arms then
cannot drift from BOLT/ORPT's budget semantics. The wrapper counts constructions and
run_bo_with_surrogate raises if the override was not actually applied (e.g. if
mol_run_bo is later refactored to import LOLBOState at module level), so a silent
fall-back to a plain GP-DKL run -- which would look like a valid baseline -- is not
possible. Once the live training runs are finished the cleaner fix is an optional
lolbo_kwargs parameter on mol_run_bo itself; this module can then be deleted.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from ..config import MolExperimentConfig


@contextmanager
def forced_lolbo_kwargs(**forced):
    import mol_lolbo.lolbo as lolbo_mod

    original = lolbo_mod.LOLBOState
    constructions = {"n": 0}

    def wrapped(*args, **kwargs):
        constructions["n"] += 1
        kwargs.update(forced)
        return original(*args, **kwargs)

    lolbo_mod.LOLBOState = wrapped
    try:
        yield constructions
    finally:
        lolbo_mod.LOLBOState = original


def run_bo_with_surrogate(
    cfg: MolExperimentConfig,
    task_idx: int,
    work_dir: Path,
    run_id: str,
    init_path: Path,
    scores_path: Path,
    *,
    surrogate_type: str = "gp_dkl",
    pretrained_surrogate_path: Path | None = None,
    pretrained_surrogate_num_inducing: int | None = None,
    poe_manifest_path: Path | None = None,
    seed: int | None = None,
) -> Path:
    """MTBO: surrogate_type="gp_dkl" + pretrained_surrogate_path (+ its inducing count).
    POGPE/SGPE: surrogate_type="gp_poe" + poe_manifest_path."""
    from ..steps import mol_run_bo

    dest_csv = work_dir / f"task_{task_idx:04d}.csv"
    if dest_csv.exists():  # mol_run_bo would skip without building LOLBOState; nothing to override
        return mol_run_bo(cfg, task_idx, work_dir, run_id, init_path, scores_path, seed=seed)

    forced: dict = {"surrogate_type": surrogate_type}
    if pretrained_surrogate_path is not None:
        forced["pretrained_surrogate_path"] = str(pretrained_surrogate_path)
        forced["pretrained_surrogate_num_inducing"] = pretrained_surrogate_num_inducing
    if poe_manifest_path is not None:
        forced["poe_manifest_path"] = str(poe_manifest_path)
    with forced_lolbo_kwargs(**forced) as constructions:
        csv_path = mol_run_bo(cfg, task_idx, work_dir, run_id, init_path, scores_path, seed=seed)
    if constructions["n"] != 1:
        # Remove the CSV first: a re-run would otherwise skip on "already exists" and the
        # un-overridden trajectory would silently stand as this arm's result.
        csv_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"[{run_id} task {task_idx}] expected exactly 1 overridden LOLBOState construction, saw "
            f"{constructions['n']} -- mol_run_bo no longer picks up the swapped class, so this run would "
            "NOT have used the requested surrogate. Refusing to report it as a baseline."
        )
    return csv_path
