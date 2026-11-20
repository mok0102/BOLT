"""Estimate Ackley experiment objective evaluations from a config.

Run from BOLT: python -m synthetic_experiment.oracle_counts --config PATH
The MI estimate assumes every task has a full eligible candidate bank and
every requested background can be sampled. Cached evaluations cost nothing
on a resumed run; this reports a fresh run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .aggregate import arms
from .config import ExperimentConfig


def estimate(cfg: ExperimentConfig) -> dict[str, int]:
    train_trajectories = cfg.num_train_tasks
    heldout_trajectories = cfg.num_heldout_tasks * len(arms(cfg))
    # One training trajectory has at most init_size + oracle_budget unique
    # eligible candidates; one is held out of each background candidate bank.
    candidates = min(cfg.mi_max_candidates_per_task, cfg.init_size + cfg.oracle_budget - 1)
    mi_trajectories = (sum(cfg.milestones) * candidates * cfg.mi_num_backgrounds
                       if cfg.build_orpt else 0)
    train_evals = train_trajectories * (cfg.init_size + cfg.oracle_budget)
    heldout_evals = heldout_trajectories * (cfg.init_size + cfg.oracle_budget)
    mi_evals = mi_trajectories * (cfg.init_size + cfg.mi_bo_steps)
    return {
        "train_trajectories": train_trajectories,
        "train_evaluations": train_evals,
        "heldout_trajectories": heldout_trajectories,
        "heldout_evaluations": heldout_evals,
        "mi_trajectories": mi_trajectories,
        "mi_evaluations": mi_evals,
        "total_evaluations": train_evals + heldout_evals + mi_evals,
        "new_bo_acquisitions": (train_trajectories + heldout_trajectories) * cfg.oracle_budget
                               + mi_trajectories * cfg.mi_bo_steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = ExperimentConfig(**yaml.safe_load(args.config.read_text()))
    for key, value in estimate(cfg).items():
        print(f"{key}: {value:,}")


if __name__ == "__main__":
    main()
