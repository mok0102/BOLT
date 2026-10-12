"""All mol-domain science for eval2, in one place -- the mol counterpart of
domains/peptide.py (see that file's own docstring for the seam this module
fills: compute/figures reach the domain only through this function surface).

mol-specific, not just a relabeling of peptide's:
- Feasibility is Tanimoto-similarity-to-seed (mol_fingerprint.tanimoto_similarity,
  cfg.tau_mol), not Levenshtein-to-reference (cfg.similarity_threshold).
- The oracle score (optimization/mol/mol_oracle.py: p = -log10(IC50)) is
  ALREADY maximize-oriented -- unlike peptide's -MIC convention, nothing here
  negates it. Every function below that mirrors one of peptide.py's sign-flip
  sites (read_best_feasible_incumbent, best_objective_at_k, running_best_series)
  does NOT flip the sign; see those functions' own docstrings for why peptide's
  flip would be a wrong-answer bug here, not a label mismatch.
- mol has exactly one heldout tier (50 tasks), not peptide's heldout20/50/100.
- The running-best math here is a thin wrapper around mol_experiment/eval_bo.py's
  already-tested feasible_running_best/best_objective_at_k/eval_pool_size
  (cross-checked against an independent pandas computation on real trajectory
  CSVs earlier in this project) rather than a second, parallel reimplementation
  that could silently drift from it.

Scope note (2026-10-10): only the functions compute/figures/main_bo.py and
compute/figures/main_results_table.py actually call are implemented for real.
Those two read already-computed heldout trajectories post-hoc; they never
sample, score, or run BO themselves. The live-compute functions peptide.py
also defines (sample_raw_proposals, score_candidates, run_bo, write_init_pool,
read_existing_pool, load_raw_candidates) have no mol port here -- mol's real
sampling/BO/baseline-surrogate code already exists in mol_experiment/ (steps.py,
baselines/), but it was never wired to eval2's compute/ engines (which assume a
persisted raw-generation-attempt artifact mol's own sampler does not write --
see mol_experiment/steps.py::mol_sample_and_build_init). Calling any of the
stubs below raises NotImplementedError naming that gap explicitly rather than
silently reusing peptide's logic or a half-working guess.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

BOLT_ROOT = Path(__file__).resolve().parents[3]

# The one sys.path entry mol code needs (same entry mol_experiment/config.py's
# own load_config() inserts) -- added defensively here too since domains/mol.py
# imports mol_fingerprint/mol_tasks directly in a few places, not only via a
# MolExperimentConfig construction.
_MOL_PATH = str(BOLT_ROOT / "optimization" / "mol")
if _MOL_PATH not in sys.path:
    sys.path.insert(0, _MOL_PATH)

NAME = "mol"
OBJECTIVE_LABEL = "score = log10(1/IC50)  (higher = stronger predicted binding)"
TASK_SETS = ("trainset", "heldout")


def load_config(path: str):
    from mol_experiment.config import load_config as _load_config

    return _load_config(path)


def task_indices(cfg, task_set: str) -> list[int]:
    """trainset: the fixed subset every milestone's checkpoint has already been
    trained on -- same convention peptide's own task_indices uses (the smallest
    configured milestone), NOT MolExperimentConfig.train_task_range()'s own
    unrelated max()-based default (that method answers "how many training
    tasks does this whole run eventually cover", a different question).
    heldout: mol's one fixed 50-task tier (MolExperimentConfig.heldout_tasks()
    asserts task_set == "heldout" -- there is no heldout20/50/100 split to
    choose between)."""
    if task_set == "trainset":
        return list(range(min(cfg.milestones)))
    if task_set == "heldout":
        return list(cfg.heldout_tasks("heldout"))
    raise ValueError(f"unknown task_set {task_set!r}, expected one of {TASK_SETS}")


def trajectory_csv_name(task_idx: int) -> str:
    return f"task_{task_idx:04d}.csv"


def link_heldout(run_dir: Path, task_set: str, target_pool_size: int) -> None:
    """One-time adapter: mol_experiment.cli eval's own output
    (<run_dir>/heldout/<arm>-<milestone>/task_XXXX.csv + task_XXXX_init.txt,
    already-computed real BO trajectories) is not in the directory shape
    core/arms.py::bo_work_dir_for expects
    (<run_dir>/eval_fixed_target_bo/<task_set>/<arm>-<milestone>__target<N>/).
    The per-task FILE names inside already match exactly
    (trajectory_csv_name, and task_XXXX_init.txt read_pool_size expects) --
    only the enclosing directory needs a different name. Symlinks (not
    copies) one per <arm>-<milestone> unit found under heldout/, idempotent
    (an existing correct symlink is left alone; this never touches the real
    data). target_pool_size must match what every such unit was actually
    evaluated at (cfg.eval_init_size when it was run) -- it is baked into the
    created directory name since bo_work_dir_for bakes it in too."""
    heldout_dir = Path(run_dir) / "heldout"
    dest_root = Path(run_dir) / "eval_fixed_target_bo" / task_set
    dest_root.mkdir(parents=True, exist_ok=True)
    linked, skipped = 0, 0
    for unit_dir in sorted(heldout_dir.iterdir()):
        if not unit_dir.is_dir() or unit_dir.name == "shared_mutation_init":
            continue
        if not any(unit_dir.glob("task_*.csv")):
            print(f"[link_heldout] {unit_dir.name}: no task_XXXX.csv found, skipping")
            continue
        dest = dest_root / f"{unit_dir.name}__target{target_pool_size}"
        if dest.is_symlink() and dest.resolve() == unit_dir.resolve():
            skipped += 1
            continue
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"[link_heldout] {dest} already exists and points elsewhere -- remove it by hand "
                                   "if you really mean to re-point it (refusing to silently overwrite)")
        dest.symlink_to(unit_dir.resolve())
        linked += 1
    print(f"[link_heldout] {run_dir}: linked {linked} new unit(s), {skipped} already linked")


def dedup_key(seq: str) -> str:
    """Canonical SMILES, not the raw string -- unlike peptide's identity
    dedup_key (a peptide sequence string already is its own canonical
    identity), two different SMILES strings can name the same molecule."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(str(seq))
    return Chem.MolToSmiles(mol) if mol is not None else str(seq)


def similarity(seq, seed_smiles: str) -> float | None:
    """Tanimoto(seq, seed_smiles) -- mol's feasibility metric, not peptide's
    edit-distance ratio. Returns None (not a float) for an unparseable seq,
    matching mol_fingerprint.tanimoto_similarity's own contract; callers must
    treat None as infeasible, not as a very-low similarity score."""
    from mol_fingerprint import tanimoto_similarity

    return tanimoto_similarity(str(seq), seed_smiles)


def is_feasible(cfg, task_idx: int, seq) -> bool:
    from mol_tasks import get_task

    sim = similarity(seq, get_task(task_idx).seed_smiles)
    return sim is not None and sim >= cfg.tau_mol


def read_pool_size(bo_dir: Path, task_idx: int) -> int:
    """Molecules actually in the init pool mol_run_bo built from, i.e. AFTER
    its own final vocab-safety gate (mol_experiment.steps.mol_run_bo's own
    defense-in-depth filter_vocab_safe call) -- a plain line count of
    task_XXXX_init.txt can overcount by the few molecules that gate drops,
    misindexing oracle_calls=0 by that many rows. Reuses
    mol_experiment.eval_bo.eval_pool_size, which applies the identical filter."""
    from mol_experiment import eval_bo

    return eval_bo.eval_pool_size(bo_dir / f"task_{task_idx:04d}_init.txt")


def read_best_feasible_incumbent(bo_dir: Path, task_idx: int) -> float | None:
    """Best score in the built init pool itself (the generation-time incumbent
    before any BO acquisition) -- same "no feasibility re-filter" convention
    peptide's own version uses (the pool is feasible by construction), but NO
    sign flip: mol's scores are already maximize-oriented."""
    path = bo_dir / f"task_{task_idx:04d}_scores.csv"
    if not path.exists():
        return None
    scores = [float(x) for x in path.read_text().splitlines() if x.strip()]
    return max(scores) if scores else None


def best_objective_at_k(cfg, task_idx: int, csv_path: Path, pool_size: int, k: int) -> float | None:
    """Best score among the first pool_size+k logged rows, restricted to
    Tanimoto-feasible rows (mol_experiment.eval_bo.best_objective_at_k --
    already written and cross-checked against an independent pandas
    computation on real trajectory CSVs; reused here rather than
    re-derived). No sign flip -- see this module's own docstring."""
    from mol_experiment import eval_bo

    return eval_bo.best_objective_at_k(cfg, task_idx, csv_path, pool_size, k)


def running_best_series(cfg, task_idx: int, csv_path: Path, init_size: int) -> pd.Series:
    """Dense running-max of the feasible score, indexed from oracle_calls=0 (the
    init pool itself, row init_size-1) -- same shape/edge-case contract as
    peptide's own running_best_series (a trajectory shorter than init_size
    returns empty; a run that terminated early simply has no entry past its
    last real row, never silently extended flat). Built on
    mol_experiment.eval_bo.feasible_running_best (the same tested forward-scan
    this project's own eval_bo.py / eval_report.py already use), not a second
    pandas-cummax reimplementation -- less chance of the two silently
    disagreeing on an edge case."""
    from mol_experiment import eval_bo

    full = eval_bo.feasible_running_best(task_idx, csv_path, cfg.tau_mol)
    if len(full) < init_size:
        return pd.Series(dtype=float)
    tail = pd.Series(full[init_size - 1 :], dtype=float).reset_index(drop=True)
    tail = tail.replace([float("-inf")], float("nan"))
    tail.index.name = "oracle_calls"
    return tail


# ---------------------------------------------------------------------------
# Live-compute functions. generate_raw.py (step 1) + incumbent.py (step 2,
# fig:fewshot's data -- best-of-k RAW proposal quality) ARE wired up for real
# below, 2026-10-11: a mol port of peptide's own shape (one raw-completion
# jsonl per widening sampling attempt, same retry structure
# mol_experiment/steps.py::mol_sample_and_build_init already uses in
# production, just now persisting every raw completion instead of only the
# final filtered pool). fixed_target_bo.py (step 3, i.e. re-running BO) is
# NOT wired -- that data already exists for every arm this project evaluated
# (mol_experiment.cli eval's own heldout/ output, read by figures/main_bo.py
# and figures/main_results_table.py instead, see this module's docstring), so
# re-deriving it through this engine would just duplicate real compute that
# already ran. run_bo/write_init_pool/read_existing_pool raise by name if
# ever called.
#
# generate_raw.py's own peptide-specific warm-sampling-pool optimization
# (its `if cfg.cuda_visible_devices is not None:` branch, which imports
# peptide_experiment.mi_orpt.warm_sampling_pool directly -- not through this
# module) must be avoided for mol by NOT passing --cuda-visible-devices to
# the CLI (pin the GPU via the shell's own CUDA_VISIBLE_DEVICES env var
# instead, so cfg.cuda_visible_devices stays None and generate_raw.py falls
# back to its documented per-task path, which calls sample_raw_proposals
# below once per task). This module keeps its own light weight warm cache
# instead (_MODEL_CACHE) -- one real checkpoint load per (arm, milestone)
# process, not a second multiprocessing pool.

_MODEL_CACHE: dict[str, tuple] = {}


def _cached_model(checkpoint_dir):
    key = str(checkpoint_dir)
    if key not in _MODEL_CACHE:
        from mol_sampling import load_model_and_tokenizer

        _MODEL_CACHE.clear()  # one resident checkpoint at a time -- this process only ever sees one spec
        _MODEL_CACHE[key] = load_model_and_tokenizer(checkpoint_dir)
    return _MODEL_CACHE[key]


def raw_attempt_glob(task_idx: int) -> str:
    return f"task_{task_idx:04d}_sampled_attempt*.jsonl"


def _is_optformer_checkpoint(checkpoint_dir) -> bool:
    """sample_raw_proposals must match the prompt format each checkpoint was actually
    trained on: BOLT/ORPT-H1 take the plain (target protein, seed SELFIES) prompt
    (mol_sampling.generate_for_task); OptFormer takes an unrelated history-conditioned
    prompt (mol_experiment/baselines/optformer.py's own build_prompt) -- feeding it the
    former would silently sample off-distribution garbage, not a real OptFormer
    proposal. This function's own signature (fixed by compute/generate_raw.py's call
    site) carries no arm name, only a checkpoint_dir, so the dispatch is the one thing
    that IS reliably arm-specific about it: every checkpoint this project produced is
    named checkpoints/<ARM>-<milestone> (mol_experiment/config.py's own
    milestone_checkpoint_dir/orpt_checkpoint_dir and
    mol_experiment/baselines/optformer.py's optformer_checkpoint_dir all follow it)."""
    return Path(checkpoint_dir).name.startswith("OptFormer-")


def _generate_raw_optformer(checkpoint_dir, task_idx: int, n_samples: int) -> list[str]:
    """Raw completions from an OptFormer checkpoint for ONE cold-start (no prior
    trials) proposal round -- the natural "raw proposal quality" question for
    fig:fewshot, matching mol_experiment/baselines/optformer.py::run_optformer_bo's
    own first round (empty history -> NO_HISTORY_PLACEHOLDER)."""
    import json as _json

    from mol_experiment.baselines.optformer import bin_edges_path, build_prompt, generate_candidates
    from mol_sampling import load_model_and_tokenizer

    milestone = int(Path(checkpoint_dir).name.rsplit("-", 1)[1])
    meta = _json.loads(bin_edges_path(_OptformerCfgShim(checkpoint_dir), milestone).read_text())
    model, tokenizer, device = _cached_model(checkpoint_dir)
    prompt = build_prompt(tokenizer, [], meta["edges"], meta["num_bins"], context_length=1)
    return generate_candidates(model, tokenizer, device, prompt, n_samples, temperature=1.0)


class _OptformerCfgShim:
    """bin_edges_path(cfg, m) only reads cfg.run_dir -- OptFormer's bin edges live
    under the BOLT run (mol_experiment/baselines/optformer.py::optformer_dir), fixed
    regardless of which mol_eval_*.yaml this module's own `cfg` argument points at."""

    def __init__(self, checkpoint_dir):
        self.run_dir = Path(checkpoint_dir).resolve().parents[1]  # .../checkpoints/OptFormer-<m> -> run_dir


def sample_raw_proposals(cfg, checkpoint_dir, task_idx: int, work_dir: Path, sampling_pool=None) -> None:
    """Widening-retry raw sampling (same shape as mol_experiment.steps.py's own
    production mol_sample_and_build_init: pool_multiplier doubling, max 5
    attempts, temperature=1.0), except every raw completion is persisted to
    task_XXXX_sampled_attempt<N>.jsonl BEFORE any parsing/filtering -- that is
    the artifact core/pools.py::feasible_pool_with_draw_counts needs to later
    recover "how many raw draws did it take to reach k feasible candidates".
    Idempotent: skips if attempt1 already exists (a from-scratch re-run is the
    caller's job -- delete the directory to force one).

    sampling_pool is accepted only for call-signature compatibility with
    compute/generate_raw.py's call site; mol has no pool implementation wired
    in here (see this module's section docstring), always None in practice.
    """
    from mol_tasks import get_task

    work_dir.mkdir(parents=True, exist_ok=True)
    if (work_dir / f"task_{task_idx:04d}_sampled_attempt1.jsonl").exists():
        print(f"[domains.mol] task {task_idx}: raw proposals already sampled under {work_dir}, skipping")
        return

    task = get_task(task_idx)
    is_optformer = _is_optformer_checkpoint(checkpoint_dir)
    if not is_optformer:
        model, tokenizer, device = _cached_model(checkpoint_dir)
    target_feasible = max(cfg.table_k_checkpoints) if cfg.table_k_checkpoints else cfg.init_size

    from mol_prompt import parse_candidate_selfies
    from mol_sampling import generate_for_task, selfies_to_canonical_smiles_vocab_checked

    pool_multiplier = 1
    n_feasible = 0
    seen: set[str] = set()
    for attempt in range(1, 6):
        n_samples = min(target_feasible * pool_multiplier, 250)
        if is_optformer:
            raw_completions = _generate_raw_optformer(checkpoint_dir, task_idx, n_samples)
        else:
            raw_completions = generate_for_task(
                model, tokenizer, task.sequence, task.seed_selfies, device=device,
                temperature=1.0, top_p=0.95, max_new_tokens=512, num_samples=n_samples,
            )
        path = work_dir / f"task_{task_idx:04d}_sampled_attempt{attempt}.jsonl"
        with path.open("w") as f:
            for text in raw_completions:
                f.write(json.dumps({"text": text}) + "\n")
        for text in raw_completions:
            parsed = parse_candidate_selfies(text)
            smi = selfies_to_canonical_smiles_vocab_checked(parsed) if parsed is not None else None
            if smi is not None and smi not in seen:
                seen.add(smi)
                if is_feasible(cfg, task_idx, smi):
                    n_feasible += 1
        print(f"[domains.mol] task {task_idx} attempt {attempt}/5: {len(raw_completions)} raw, "
              f"{n_feasible}/{target_feasible} feasible unique so far -> {path}")
        if n_feasible >= target_feasible:
            break
        pool_multiplier *= 2


def load_raw_candidates(raw_dir: Path, task_idx: int) -> list[str]:
    """Every raw completion sample_raw_proposals wrote for this task, in
    generation order across attempts, each parsed to a canonical SMILES (or
    dropped if it isn't even a well-formed SELFIES / doesn't decode to a
    valid molecule -- the same two-stage check mol_experiment.steps.py's own
    production sampler applies; a malformed completion was never a candidate
    molecule to begin with, unlike peptide's extract_sequence, which only
    strips formatting around an always-valid-as-a-string peptide sequence).
    Unfiltered by feasibility/dedup past that -- core/pools.py does both."""
    from mol_prompt import parse_candidate_selfies
    from mol_sampling import selfies_to_canonical_smiles_vocab_checked

    attempt_files = sorted(
        raw_dir.glob(raw_attempt_glob(task_idx)),
        key=lambda p: int(p.stem.rsplit("attempt", 1)[1]),
    )
    sequences: list[str] = []
    for f in attempt_files:
        for line in f.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            text = json.loads(line)["text"]
            parsed = parse_candidate_selfies(text)
            if parsed is None:
                continue
            smi = selfies_to_canonical_smiles_vocab_checked(parsed)
            if smi:
                sequences.append(smi)
    return sequences


def score_candidates(cfg, task_idx: int, candidates: list[str]) -> list[tuple[str, float]]:
    """(candidate, value) pairs -- mol's score is already maximize-oriented
    (no -MIC-style flip, see this module's docstring). A candidate the oracle
    scores NaN (DeepPurpose's CNN-drug encoder silently truncates/can't score
    SMILES past MAX_SEQ_DRUG, see optimization/mol/mol_oracle.py) is dropped,
    not propagated -- NaN would silently poison a later max()/mean()."""
    if not candidates:
        return []
    from mol_oracle import EnsembleMolOracle
    from mol_tasks import get_task

    task = get_task(task_idx)
    oracle = EnsembleMolOracle(target_id=task.target_id, target_sequence=task.sequence)
    values = oracle.query_oracle(candidates, input_kind="smiles")
    return [(c, v) for c, v in zip(candidates, values) if v == v]  # v == v is False only for NaN


def _not_wired(fn_name: str):
    raise NotImplementedError(
        f"domains/mol.py::{fn_name} is not wired to eval2's compute/ engines -- that data already "
        "exists for every arm this project evaluated (mol_experiment.cli eval's own heldout/ output), "
        "read by figures/main_bo.py and figures/main_results_table.py instead of through this engine "
        "(see this module's own docstring). Re-deriving it here would duplicate real compute that "
        "already ran, not recover something missing."
    )


def run_bo(cfg, task_idx: int, work_dir: Path, run_id: str, **kwargs) -> Path:
    _not_wired("run_bo")


def write_init_pool(work_dir: Path, task_idx: int, scored: list[tuple[str, float]]) -> dict:
    _not_wired("write_init_pool")


def read_existing_pool(work_dir: Path, task_idx: int) -> tuple[int, dict] | None:
    _not_wired("read_existing_pool")
