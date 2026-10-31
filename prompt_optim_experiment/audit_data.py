"""Read-only audit of SFT examples and ORPT pairs available at each milestone."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .config import ExperimentConfig, task_split


def _trajectory_stats(path: Path, cfg: ExperimentConfig) -> dict:
    if not path.exists():
        return {"status": "missing", "rows": 0, "unique_valid": 0, "sft_examples": 0}
    seen: set[tuple[int, ...]] = set()
    valid_rows = 0
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                ids = tuple(json.loads(row["train_x"]))
                score = float(row["train_y"])
            except (ValueError, KeyError, TypeError):
                continue
            if len(ids) != 4 or any(type(i) is not int for i in ids) or not math.isfinite(score):
                continue
            valid_rows += 1
            seen.add(ids)
    return {"status": "complete" if valid_rows == cfg.init_size + cfg.oracle_budget else "partial",
            "rows": valid_rows, "unique_valid": len(seen),
            "sft_examples": min(valid_rows, cfg.sft_top_n_per_task),
            "orpt_bank_ready": len(seen) >= cfg.init_size - 1 + cfg.mi_max_candidates_per_task}


def audit_data(cfg: ExperimentConfig) -> dict:
    train, _ = task_split(cfg)
    tasks = {task_id: _trajectory_stats(cfg.trajectories_dir / f"{task_id}.csv", cfg)
             for task_id in train}
    milestones = []
    for milestone in cfg.milestones:
        selected = train[:milestone]
        sft_path = cfg.milestones_dir / f"train_data_{milestone}.jsonl"
        dpo_path = cfg.orpt_pairs_dir / f"orpt_pairs_{milestone}.jsonl"
        pair_counts = {}
        for task_id in selected:
            path = cfg.mi_evaluations_dir / f"milestone_{milestone}" / task_id / "pairs.json"
            if path.exists():
                pair_counts[task_id] = len(json.loads(path.read_text()))
        milestones.append({
            "milestone": milestone,
            "completed_trajectories": sum(tasks[t]["status"] == "complete" for t in selected),
            "expected_sft_examples": milestone * cfg.sft_top_n_per_task,
            "available_sft_examples": sum(tasks[t]["sft_examples"] for t in selected),
            "written_sft_examples": (sum(bool(line.strip()) for line in sft_path.open())
                                     if sft_path.exists() else None),
            "orpt_bank_ready_tasks": sum(tasks[t].get("orpt_bank_ready", False) for t in selected),
            "orpt_pairs_measured": sum(pair_counts.values()),
            "written_dpo_pairs": (sum(bool(line.strip()) for line in dpo_path.open())
                                  if dpo_path.exists() else None),
            "orpt_pairs_measured_tasks": len(pair_counts),
            "orpt_pair_cap": milestone * cfg.mi_target_pairs_per_task,
            "tasks_with_zero_measured_pairs": [t for t, n in pair_counts.items() if n == 0],
        })
    return {"experiment_id": cfg.experiment_id, "tasks": tasks, "milestones": milestones}
