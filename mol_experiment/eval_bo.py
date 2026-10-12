"""Heldout evaluation for the mol domain: for one arm checkpoint at one
milestone, run each heldout task's real BO (LLM-sampled init pool, then
mol_run_bo) and report best-objective-at-k.

Mirrors the shape of experiments/eval2/compute/fixed_target_bo.py (read-only
reference, never imported -- isolation contract; experiments/ has no mol
domain). Arms:
- LLM arms, init pool sampled from the arm's checkpoint: BOLT (SFT) and ORPT-H1 (DPO).
- Baseline arms (mol_experiment/baselines/), all seeded from ONE shared
  mutation-init pool per task (heldout/shared_mutation_init, built once by
  steps.mol_build_mutation_init, copied into each arm dir) so every baseline starts from
  the identical set: STBO (fresh GP, plain mol_run_bo), MTBO (pretrained shared GP),
  POGPE / SGPE (PoE of per-task GP experts; the "milestone" argument is the expert
  count n_experts, overloaded exactly as in peptide), OptFormer (fine-tuned LLM
  proposes from the running history). LLAMBO is not ported; an unsupported arm raises.
Baseline checkpoints are read from cfg.checkpoints_dir, i.e. pass the BOLT run's config.

Layout: one directory per (arm, milestone) under cfg.heldout_dir():
    <run_dir>/heldout/<arm>-<milestone>/
        task_XXXX_init.txt, task_XXXX_scores.csv   (sampled init pool + oracle scores)
        task_XXXX.csv                              (full trajectory: init rows, then BO rows)
        summary.json                               (written by summarize_heldout_eval)
Every step is idempotent per task (an existing task_XXXX.csv is skipped), so
a crashed or interrupted run resumes by re-running the same command.

Parallelism is manual by design (no orchestrator): run N processes with
different CUDA_VISIBLE_DEVICES and --shard k/N, each takes every N-th heldout
task.

Metric (same rule as peptide's best_objective_at_k): best (max) train_y over
the first pool_size + k rows, restricted to rows with Tanimoto(x, seed) >=
tau_mol; None (reported, never silently replaced) when no such row exists.
train_y is the oracle score and is maximized in mol (mol_run_bo uses
minimize=False), so higher is better -- no sign flip.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import time
from pathlib import Path

from .config import MolExperimentConfig

LLM_ARMS = ("BOLT", "ORPT-H1")
BASELINE_ARMS = ("STBO", "MTBO", "POGPE", "SGPE", "OptFormer")
SUPPORTED_ARMS = LLM_ARMS + BASELINE_ARMS

EVAL_OOM_MAX_ATTEMPTS = 20
EVAL_OOM_RETRY_SLEEP_S = 60


def _release_gpu_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 -- best effort only
        pass


def arm_checkpoint_dir(cfg: MolExperimentConfig, arm: str, milestone: int) -> Path | None:
    """None for STBO (nothing pretrained). For POGPE/SGPE `milestone` is n_experts."""
    from .baselines.gp_transfer import gp_expert_pool_dir, mtbo_checkpoint_dir
    from .baselines.optformer import optformer_checkpoint_dir

    if arm == "BOLT":
        return cfg.milestone_checkpoint_dir(milestone)
    if arm == "ORPT-H1":
        return cfg.orpt_checkpoint_dir(milestone)
    if arm == "MTBO":
        return mtbo_checkpoint_dir(cfg, milestone)
    if arm in ("POGPE", "SGPE"):
        return gp_expert_pool_dir(cfg, milestone)
    if arm == "OptFormer":
        return optformer_checkpoint_dir(cfg, milestone)
    if arm == "STBO":
        return None
    raise ValueError(f"unsupported arm {arm!r} for mol heldout eval; supported: {SUPPORTED_ARMS}. LLAMBO has no mol port.")


def _require_arm_ready(cfg: MolExperimentConfig, arm: str, milestone: int) -> None:
    ckpt = arm_checkpoint_dir(cfg, arm, milestone)
    if ckpt is None:
        return
    marker = {
        "MTBO": "surrogate_state_dict.pt",
        "POGPE": "poe_manifest.json",
        "SGPE": "poe_manifest.json",
    }.get(arm, "model.safetensors.index.json")
    if not (ckpt / marker).exists():
        raise FileNotFoundError(f"{arm}-{milestone} not ready at {ckpt} (missing {marker})")


def arm_eval_dir(cfg: MolExperimentConfig, arm: str, milestone: int) -> Path:
    return cfg.heldout_dir() / f"{arm}-{milestone}"


def _eval_cfg(cfg: MolExperimentConfig) -> MolExperimentConfig:
    if cfg.eval_init_size is None or cfg.eval_oracle_budget is None:
        raise ValueError(
            "eval_init_size and eval_oracle_budget must both be set in the config for heldout "
            f"eval (got eval_init_size={cfg.eval_init_size}, eval_oracle_budget={cfg.eval_oracle_budget}); "
            "they are deliberately not defaulted to the training init_size/oracle_budget."
        )
    return dataclasses.replace(cfg, init_size=cfg.eval_init_size, oracle_budget=cfg.eval_oracle_budget)


def parse_shard(shard: str) -> tuple[int, int]:
    try:
        k_str, n_str = shard.split("/")
        k, n = int(k_str), int(n_str)
    except ValueError:
        raise ValueError(f"shard must look like 'k/n' (e.g. '0/4'), got {shard!r}") from None
    if n < 1 or not 0 <= k < n:
        raise ValueError(f"shard {shard!r} needs n >= 1 and 0 <= k < n")
    return k, n


def _shared_mutation_init(eval_cfg: MolExperimentConfig, cfg: MolExperimentConfig, task_idx: int, out_dir: Path):
    """Baseline arms' common starting pool: built once per task (idempotent, file-locked, so
    concurrent shards are safe) in heldout/shared_mutation_init, then copied into this arm's
    dir so eval_pool_size/summary find task_XXXX_init.txt there like for the LLM arms."""
    import shutil

    from .steps import mol_build_mutation_init

    shared_dir = cfg.heldout_dir() / "shared_mutation_init"
    init_src, scores_src = mol_build_mutation_init(eval_cfg, task_idx, shared_dir)
    init_path, scores_path = out_dir / init_src.name, out_dir / scores_src.name
    for src, dst in ((init_src, init_path), (scores_src, scores_path)):
        if not dst.exists():
            shutil.copy(src, dst)
    return init_path, scores_path


def _run_baseline_task(cfg, eval_cfg, arm, milestone, task_idx, out_dir, run_id, optformer_model_provider):
    import json

    from .baselines.bo_runner import run_bo_with_surrogate
    from .baselines.gp_transfer import (
        build_sgpe_manifest, fit_sgpe_target_expert, gp_expert_manifest, mtbo_checkpoint_dir,
    )
    from .steps import mol_run_bo

    init_path, scores_path = _shared_mutation_init(eval_cfg, cfg, task_idx, out_dir)
    if arm == "STBO":
        mol_run_bo(eval_cfg, task_idx, out_dir, run_id=run_id, init_path=init_path, scores_path=scores_path)
    elif arm == "MTBO":
        ckpt = mtbo_checkpoint_dir(cfg, milestone)
        n_inducing = json.loads((ckpt / "surrogate_meta.json").read_text())["num_inducing_points"]
        run_bo_with_surrogate(
            eval_cfg, task_idx, out_dir, run_id, init_path, scores_path, surrogate_type="gp_dkl",
            pretrained_surrogate_path=ckpt / "surrogate_state_dict.pt", pretrained_surrogate_num_inducing=n_inducing,
        )
    elif arm == "POGPE":
        run_bo_with_surrogate(
            eval_cfg, task_idx, out_dir, run_id, init_path, scores_path, surrogate_type="gp_poe",
            poe_manifest_path=gp_expert_manifest(cfg, milestone),
        )
    elif arm == "SGPE":
        expert_dir = out_dir / f"task_{task_idx:04d}_sgpe_expert"
        expert_ckpt = expert_dir / "surrogate_state_dict.pt"
        if not expert_ckpt.exists():
            expert_ckpt = fit_sgpe_target_expert(eval_cfg, task_idx, expert_dir, init_path, scores_path)
        manifest = build_sgpe_manifest(
            gp_expert_manifest(cfg, milestone), expert_ckpt, out_dir / f"task_{task_idx:04d}_sgpe_manifest.json"
        )
        run_bo_with_surrogate(
            eval_cfg, task_idx, out_dir, run_id, init_path, scores_path, surrogate_type="gp_poe",
            poe_manifest_path=manifest,
        )
    elif arm == "OptFormer":
        from .baselines.optformer import optformer_checkpoint_dir, run_optformer_bo

        run_optformer_bo(
            eval_cfg, task_idx, out_dir, run_id, milestone, optformer_checkpoint_dir(cfg, milestone),
            init_path, scores_path, model_provider=optformer_model_provider,
        )
    else:
        raise ValueError(f"not a baseline arm: {arm!r}")


def run_heldout_eval(cfg: MolExperimentConfig, arm: str, milestone: int, shard: str = "0/1") -> None:
    # Eval processes are plain CLI processes, not pool workers, so they do not get the pool
    # initializers' thread cap. Uncapped, each one starts ~100-240 BLAS/OpenMP threads and
    # several of them oversubscribe the host (see worker_env.py: the measured 4-15x). Must
    # run before the heavy imports below.
    from .worker_env import limit_cpu_threads

    limit_cpu_threads()

    from mol_sampling import load_model_and_tokenizer

    from .steps import mol_run_bo, mol_sample_and_build_init

    if arm not in SUPPORTED_ARMS:
        arm_checkpoint_dir(cfg, arm, milestone)  # raises the unsupported-arm error
    _require_arm_ready(cfg, arm, milestone)
    ckpt = arm_checkpoint_dir(cfg, arm, milestone)
    eval_cfg = _eval_cfg(cfg)
    out_dir = arm_eval_dir(cfg, arm, milestone)
    out_dir.mkdir(parents=True, exist_ok=True)

    k, n = parse_shard(shard)
    tasks = [t for i, t in enumerate(cfg.heldout_tasks()) if i % n == k]
    run_id = f"eval-{arm}-{milestone}"
    print(f"[{run_id}] shard {shard}: {len(tasks)} heldout tasks, init_size={eval_cfg.init_size}, "
          f"oracle_budget={eval_cfg.oracle_budget}, out_dir={out_dir}")

    loaded = None  # (model, tokenizer, device); loaded lazily, once, only if some task needs computing
    needs_llm = arm in ("BOLT", "ORPT-H1", "OptFormer")

    def llm_provider():
        nonlocal loaded
        if loaded is None:
            loaded = load_model_and_tokenizer(ckpt)
        return loaded

    try:
        for task_idx in tasks:
            if (out_dir / f"task_{task_idx:04d}.csv").exists():
                print(f"[{run_id} task {task_idx}] trajectory already exists, skipping")
                continue
            for attempt in range(1, EVAL_OOM_MAX_ATTEMPTS + 1):
                try:
                    if arm in LLM_ARMS:
                        init_path, scores_path = mol_sample_and_build_init(
                            eval_cfg, ckpt, task_idx, out_dir, preloaded_model=llm_provider(),
                        )
                        _release_gpu_cache()  # LLM generation leaves tens of GB cached; BO below needs ~4 GB
                        mol_run_bo(eval_cfg, task_idx, out_dir, run_id=run_id, init_path=init_path, scores_path=scores_path)
                    else:
                        _run_baseline_task(cfg, eval_cfg, arm, milestone, task_idx, out_dir, run_id,
                                           llm_provider if needs_llm else None)
                    break
                except Exception as e:  # noqa: BLE001
                    # Many shard processes share each GPU, and LLM generation peaks (tens of GB each)
                    # can coincide: a CUDA OOM here is transient contention, not a property of the
                    # task. The task is idempotent (init files / CSV are written only on success,
                    # seeds are fixed), so retrying cannot change its result. Bounded and printed;
                    # any other error, or an OOM outlasting the budget, still fails the shard.
                    if type(e).__name__ != "OutOfMemoryError" or attempt == EVAL_OOM_MAX_ATTEMPTS:
                        raise
                    print(f"[{run_id} task {task_idx}] WARNING: CUDA OOM on attempt {attempt}/{EVAL_OOM_MAX_ATTEMPTS} "
                          f"(shared GPU), retrying in {EVAL_OOM_RETRY_SLEEP_S}s")
                    _release_gpu_cache()
                    time.sleep(EVAL_OOM_RETRY_SLEEP_S)
    finally:
        del loaded


def eval_pool_size(init_path: Path) -> int:
    """Number of init rows at the head of the task's trajectory CSV: the init
    file's lines minus any dropped by mol_run_bo's own final vocab-safety gate
    (same filter_vocab_safe, so this matches the CSV's actual layout)."""
    from mol_init_candidates import filter_vocab_safe

    smiles = [line for line in init_path.read_text().splitlines() if line.strip()]
    return sum(filter_vocab_safe(smiles))


def feasible_running_best(task_idx: int, csv_path: Path, tau_mol: float) -> list[float]:
    """Running max of train_y over the CSV's rows, with Tanimoto-infeasible rows
    contributing -inf (so they can never win). Entry i = best over rows [0, i]."""
    from mol_fingerprint import tanimoto_similarity
    from mol_tasks import get_task

    seed_smiles = get_task(task_idx).seed_smiles
    best = float("-inf")
    series: list[float] = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            sim = tanimoto_similarity(row["train_x"], seed_smiles)
            if sim is not None and sim >= tau_mol:
                best = max(best, float(row["train_y"]))
            series.append(best)
    return series


def _at_k(series: list[float], pool_size: int, k: int) -> float | None:
    row_idx = min(pool_size + k, len(series))
    if row_idx <= 0:
        return None
    value = series[row_idx - 1]
    return None if value == float("-inf") else value


def best_objective_at_k(cfg: MolExperimentConfig, task_idx: int, csv_path: Path, pool_size: int, k: int) -> float | None:
    return _at_k(feasible_running_best(task_idx, csv_path, cfg.tau_mol), pool_size, k)


def summarize_heldout_eval(cfg: MolExperimentConfig, arm: str, milestone: int) -> dict:
    out_dir = arm_eval_dir(cfg, arm, milestone)
    ks = list(cfg.table_k_checkpoints)
    per_task: dict[int, dict[int, float | None]] = {}
    missing: list[int] = []
    for task_idx in cfg.heldout_tasks():
        csv_path = out_dir / f"task_{task_idx:04d}.csv"
        init_path = out_dir / f"task_{task_idx:04d}_init.txt"
        if not (csv_path.exists() and init_path.exists()):
            missing.append(task_idx)
            continue
        series = feasible_running_best(task_idx, csv_path, cfg.tau_mol)
        pool = eval_pool_size(init_path)
        per_task[task_idx] = {k: _at_k(series, pool, k) for k in ks}

    by_k = {}
    for k in ks:
        vals = [v[k] for v in per_task.values() if v[k] is not None]
        by_k[str(k)] = {
            "mean_best": sum(vals) / len(vals) if vals else None,
            "n_tasks_with_feasible_best": len(vals),
            "n_tasks_without_feasible_row": len(per_task) - len(vals),
        }
    summary = {
        "arm": arm,
        "milestone": milestone,
        "n_heldout_tasks": len(cfg.heldout_tasks()),
        "n_tasks_evaluated": len(per_task),
        "missing_tasks": missing,
        "tau_mol": cfg.tau_mol,
        "by_k": by_k,
        "per_task": {str(t): {str(k): v for k, v in d.items()} for t, d in per_task.items()},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{arm}-{milestone}] {len(per_task)}/{summary['n_heldout_tasks']} tasks evaluated, "
          f"{len(missing)} missing")
    for k in ks:
        d = by_k[str(k)]
        print(f"  k={k}: mean best = {d['mean_best']} "
              f"(n={d['n_tasks_with_feasible_best']}, no-feasible-row={d['n_tasks_without_feasible_row']})")
    return summary
