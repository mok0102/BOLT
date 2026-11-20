"""Build matched-intervention pairs and train ORPT at a milestone."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import yaml
import numpy as np

from .branin import BraninTask
from .config import ExperimentConfig
from .mi_orpt.candidate_bank import build_eligible_bank
from .mi_orpt.likelihood import score_sequences
from .mi_orpt.pair_construction import background_bank_for_task, construct_pairs_for_task
from .prompts import messages, parse_point, point_text
from .steps import FINE_TUNING_DIR, _run, cleanup_intermediate_epochs
from .task_splits import task_name


def check_training_size(data: Path, recipe: Path, epochs: int) -> None:
    rows = sum(bool(line.strip()) for line in data.read_text().splitlines())
    settings = yaml.safe_load(recipe.read_text())
    batch = int(settings["batch_size"])
    accumulation = int(settings.get("gradient_accumulation_steps", 1))
    if epochs < 1 or (rows // batch) // accumulation < 1:
        raise RuntimeError(f"No optimizer steps: {rows} rows, batch={batch}, accumulation={accumulation}")


def build_orpt_pairs(cfg: ExperimentConfig, milestone: int) -> Path:
    target = cfg.orpt_pairs_dir / f"orpt_pairs_{milestone}.jsonl"
    if target.exists() and target.stat().st_size:
        print(f"[ORPT pairs m={milestone}] cached: {target}", flush=True)
        return target
    if cfg.orpt_pair_strategy == "cross_sft_modes":
        records = build_cross_sft_mode_pairs(cfg, milestone)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.with_suffix(".diagnostics.json").write_text(json.dumps(records, indent=2))
        rows = []
        for record in records:
            prefix = messages(record["task_t"], objective=cfg.objective)
            rows.append({
                "chosen": prefix + [{"role": "assistant", "content": record["chosen_sequence"]}],
                "rejected": prefix + [{"role": "assistant", "content": record["rejected_sequence"]}],
            })
        target.write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"[ORPT cross-mode pairs m={milestone}] pairs={len(records)} output={target}", flush=True)
        return target
    records = []
    task_values = cfg.train_task_values[:milestone]
    total_tasks = len(task_values)
    milestone_started = time.perf_counter()
    print(
        f"[ORPT pairs m={milestone}] start: tasks={total_tasks}, "
        f"candidates/task={cfg.mi_max_candidates_per_task}, "
        f"backgrounds={cfg.mi_num_backgrounds}, target_pairs/task={cfg.mi_target_pairs_per_task}",
        flush=True,
    )
    for index, task_t in enumerate(task_values):
        position = index + 1
        name = task_name(index)
        task_started = time.perf_counter()
        bank = build_eligible_bank(cfg.trajectories_dir / f"{name}.csv", cfg.objective)
        print(
            f"[ORPT pairs m={milestone}] task {position}/{total_tasks} "
            f"{name} t={task_t:.3f} bank={len(bank)}: scoring likelihoods",
            flush=True,
        )
        if len(bank) < 3:
            elapsed = time.perf_counter() - task_started
            print(
                f"[ORPT pairs m={milestone}] task {position}/{total_tasks} {name}: "
                f"skipped (bank < 3), elapsed={elapsed:.1f}s",
                flush=True,
            )
            continue
        scoring_started = time.perf_counter()
        background_bank = background_bank_for_task(cfg, bank)
        likelihoods = score_sequences(
            cfg, cfg.milestone_checkpoint_dir(milestone), task_t, [c.seq for c in background_bank],
        )
        scoring_seconds = time.perf_counter() - scoring_started
        print(
            f"[ORPT pairs m={milestone}] task {position}/{total_tasks} {name}: "
            f"likelihoods done in {scoring_seconds:.1f}s; running MI evaluations",
            flush=True,
        )
        mi_started = time.perf_counter()
        task_records = construct_pairs_for_task(
            cfg, name, task_t, bank, likelihoods, random.Random(cfg.mi_seed + index),
            cfg.run_dir / "mi_evaluations" / f"milestone_{milestone}" / name,
        )
        mi_seconds = time.perf_counter() - mi_started
        records.extend(task_records)
        task_seconds = time.perf_counter() - task_started
        milestone_elapsed = time.perf_counter() - milestone_started
        average_seconds = milestone_elapsed / position
        eta_seconds = average_seconds * (total_tasks - position)
        print(
            f"[ORPT pairs m={milestone}] task {position}/{total_tasks} {name}: "
            f"pairs={len(task_records)}/{cfg.mi_target_pairs_per_task}, "
            f"scoring={scoring_seconds:.1f}s, mi={mi_seconds:.1f}s, total={task_seconds:.1f}s, "
            f"cumulative_pairs={len(records)}, elapsed={milestone_elapsed / 60:.1f}m, "
            f"eta={eta_seconds / 60:.1f}m",
            flush=True,
        )
    if not records:
        raise RuntimeError("No MI preference pairs passed the reliability filter")
    target.parent.mkdir(parents=True, exist_ok=True)
    diagnostic = target.with_suffix(".diagnostics.json")
    diagnostic.write_text(json.dumps(records, indent=2))
    rows = []
    for record in records:
        prefix = messages(record["task_t"], objective=cfg.objective)
        rows.append({
            "chosen": prefix + [{"role": "assistant", "content": record["chosen_sequence"]}],
            "rejected": prefix + [{"role": "assistant", "content": record["rejected_sequence"]}],
        })
    tmp = target.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tmp.replace(target)
    total_seconds = time.perf_counter() - milestone_started
    print(
        f"[ORPT pairs m={milestone}] complete: pairs={len(records)}, "
        f"tasks={total_tasks}, elapsed={total_seconds / 60:.1f}m, output={target}",
        flush=True,
    )
    return target


def build_cross_sft_mode_pairs(cfg: ExperimentConfig, milestone: int) -> list[dict]:
    """Compare exactly the two SFT basins, with equal participation per point."""
    if milestone != 1 or len(cfg.train_task_values) != 1:
        raise ValueError("cross_sft_modes currently requires one task and milestone 1")
    rows = [json.loads(line) for line in cfg.sft_reference_data_path.read_text().splitlines() if line.strip()]
    points = []
    for row in rows:
        point = parse_point(row["messages"][-1]["content"])
        if point is None:
            raise ValueError("SFT row contains an invalid coordinate")
        points.append(point)
    points = np.asarray(points, dtype=float)
    centers = np.asarray(cfg.sft_balanced_mode_centers, dtype=float)
    distances = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2)
    nearest = distances.argmin(axis=1)
    groups = [points[(nearest == mode) & (distances[:, mode] <= cfg.sft_mode_radius)] for mode in range(2)]
    n = cfg.sft_examples_per_mode
    if len(rows) != 2 * n or any(len(group) != n for group in groups):
        raise ValueError(f"source SFT data must contain exactly {n} points in each selected basin")
    if len(set(cfg.cross_sft_offsets)) != len(cfg.cross_sft_offsets):
        raise ValueError("cross_sft_offsets must be distinct")
    task_t = cfg.train_task_values[0]
    task = BraninTask(task_t, linear_x1=cfg.score_linear_x1)
    left_scores, right_scores = (np.asarray(task(group)) for group in groups)
    records = []
    for offset in cfg.cross_sft_offsets:
        if not 0 <= offset < n:
            raise ValueError(f"cross_sft_offset {offset} is outside [0, {n})")
        for right_index in range(n):
            left_index = (right_index + offset) % n
            delta = float(right_scores[right_index] - left_scores[left_index])
            if delta <= 0:
                raise ValueError(f"right basin does not win for offset={offset}, index={right_index}: {delta}")
            records.append({
                "task": task_name(0), "task_t": task_t,
                "chosen_sequence": point_text(groups[1][right_index]),
                "rejected_sequence": point_text(groups[0][left_index]),
                "chosen_score": float(right_scores[right_index]),
                "rejected_score": float(left_scores[left_index]),
                "delta": delta, "offset": offset,
                "score_linear_x1": cfg.score_linear_x1,
            })
    if len(records) != cfg.mi_target_pairs_per_task:
        raise ValueError("cross_sft_offsets and mi_target_pairs_per_task disagree")
    return records


def train_orpt_milestone(cfg: ExperimentConfig, milestone: int) -> Path:
    final = cfg.orpt_checkpoint_dir(milestone)
    if final.exists():
        return final
    bolt = cfg.milestone_checkpoint_dir(milestone)
    if not bolt.exists():
        raise RuntimeError(f"Missing BOLT checkpoint: {bolt}")
    pairs = build_orpt_pairs(cfg, milestone)
    if cfg.proposal_source == "random":
        final.mkdir(parents=True)
        (final / "RANDOM_PROPOSAL_MARKER").write_text(f"pairs={pairs}\n")
        return final
    directory = cfg.bolt_root / FINE_TUNING_DIR
    recipe = directory / "torchtune_config" / cfg.orpt_torchtune_config
    check_training_size(pairs, recipe, cfg.orpt_epochs)
    out = cfg.checkpoints_dir / f"ORPT-{milestone}"
    _run(["tune", "run", "--nnodes", "1", "--nproc_per_node", "1", cfg.orpt_torchtune_recipe,
          "--config", f"torchtune_config/{cfg.orpt_torchtune_config}", f"output_dir={out}",
          f"dataset.data_files={pairs}", f"checkpointer.checkpoint_dir={bolt}",
          f"tokenizer.path={cfg.base_checkpoint_dir}/vocab.json",
          f"tokenizer.merges_file={cfg.base_checkpoint_dir}/merges.txt", f"epochs={cfg.orpt_epochs}",
          f"loss.beta={cfg.orpt_beta}", f"optimizer.lr={cfg.orpt_lr}", "seed=42",
          f"metric_logger.log_dir={cfg.tensorboard_dir / f'ORPT-{milestone}'}"], directory, cfg)
    if not final.exists():
        raise RuntimeError(f"DPO did not produce {final}")
    cleanup_intermediate_epochs(out, final)
    return final
