"""Configuration and disjoint task splits for the prompt experiment."""

from __future__ import annotations

import json
import hashlib
import os
import random
from dataclasses import dataclass
from pathlib import Path

import yaml


BOLT_ROOT = Path(__file__).resolve().parents[1]
JOCO_ROOT = Path(__file__).resolve().parent
DEFAULT_CATALOG = JOCO_ROOT / "joco/tasks/stable_diffusion_tasks/data/multitask_objects.json"


@dataclass
class ExperimentConfig:
    experiment_id: str
    catalog_path: Path = DEFAULT_CATALOG
    num_train_tasks: int = 80
    num_heldout_tasks: int = 20
    split_seed: int = 42
    milestones: tuple[int, ...] = (20, 40, 60, 80)
    init_size: int = 100
    oracle_budget: int = 900
    bo_batch_size: int = 10
    bo_seed: int = 42
    diffusion_noise_seed: int = 0
    bo_candidate_pool_size: int = 1000
    bo_optimizer: str = "vanilla"
    whole_word_tokens: bool = False
    llm_output_format: str = "words"
    dkl_hidden_dims: tuple[int, ...] = (1536, 1536)
    dkl_learning_rate: float = 0.01
    dkl_init_epochs: int = 30
    dkl_update_epochs: int = 1
    dkl_lookback: int = 20
    fixed_diffusion_noise: bool = True
    proposal_source: str = "llm"
    sft_top_n_per_task: int = 10
    sft_epochs: int = 1
    sampling_temperature: float = 0.8
    sampling_attempts: int = 6
    build_orpt: bool = False
    orpt_epochs: int = 1
    orpt_beta: float = 0.1
    orpt_lr: float = 1e-5
    orpt_torchtune_config: str = "qwen_2_5_3B_lora_dpo.yaml"
    orpt_torchtune_recipe: str = "lora_dpo_distributed"
    mi_max_candidates_per_task: int = 6
    mi_candidate_sampling: str = "uniform"
    mi_top_pool_fraction: float = 0.05
    mi_top_candidates_fraction: float = 0.5
    mi_num_backgrounds: int = 3
    mi_target_pairs_per_task: int = 2
    mi_bo_steps: int = 1
    mi_tau_q: float = 1.0
    mi_z_min: float = 0.0
    mi_delta: float = 0.0
    mi_seed: int = 42
    torchtune_config: str = "qwen_2_5_3B_lora.yaml"
    torchtune_recipe: str = "lora_finetune_distributed"
    base_checkpoint_dir: Path = BOLT_ROOT / "fine-tuning/query_plans/ckpt/Qwen2.5-3B-Instruct"
    cuda_visible_devices: str | None = None
    bolt_root: Path = BOLT_ROOT

    def __post_init__(self) -> None:
        self.catalog_path = Path(self.catalog_path)
        if not self.catalog_path.is_absolute():
            self.catalog_path = self.bolt_root / self.catalog_path
        self.base_checkpoint_dir = Path(self.base_checkpoint_dir)
        if not self.base_checkpoint_dir.is_absolute():
            self.base_checkpoint_dir = self.bolt_root / self.base_checkpoint_dir
        self.milestones = tuple(sorted(set(self.milestones)))
        self.dkl_hidden_dims = tuple(self.dkl_hidden_dims)
        if self.num_train_tasks < 1 or self.num_heldout_tasks < 1:
            raise ValueError("Both training and heldout task counts must be positive")
        if not self.milestones or self.milestones[-1] != self.num_train_tasks or self.milestones[0] < 1:
            raise ValueError("milestones must end at num_train_tasks")
        if min(self.init_size, self.oracle_budget, self.bo_batch_size, self.bo_candidate_pool_size,
               self.sft_top_n_per_task, self.sft_epochs, self.sampling_attempts) < 1:
            raise ValueError("Experiment sizes and budgets must be positive")
        if self.oracle_budget % self.bo_batch_size or self.bo_candidate_pool_size < self.bo_batch_size:
            raise ValueError("BO budget must be divisible by batch size, and candidate pool must fit a batch")
        if (not self.dkl_hidden_dims or min(self.dkl_hidden_dims) < 1 or
                self.dkl_learning_rate <= 0 or min(self.dkl_init_epochs, self.dkl_update_epochs,
                                                   self.dkl_lookback) < 1):
            raise ValueError("Invalid DKL settings")
        if self.bo_optimizer not in {"vanilla", "turbo"}:
            raise ValueError("bo_optimizer must be vanilla or turbo")
        if self.llm_output_format not in {"words", "token_list"}:
            raise ValueError("llm_output_format must be words or token_list")
        if self.diffusion_noise_seed < 0:
            raise ValueError("diffusion_noise_seed must be nonnegative")
        if self.proposal_source not in {"llm", "random"}:
            raise ValueError("proposal_source must be llm or random")
        if self.build_orpt and self.proposal_source != "llm":
            raise ValueError("ORPT requires proposal_source=llm")
        if self.build_orpt and not self.fixed_diffusion_noise:
            raise ValueError("ORPT paired interventions require fixed_diffusion_noise=true")
        if min(self.orpt_epochs, self.mi_max_candidates_per_task,
               self.mi_num_backgrounds, self.mi_target_pairs_per_task) < 1:
            raise ValueError("ORPT sizes and epochs must be positive")
        if self.mi_candidate_sampling not in {"uniform", "top_and_random"}:
            raise ValueError("mi_candidate_sampling must be uniform or top_and_random")
        if not 0 < self.mi_top_pool_fraction < 1 or not 0 < self.mi_top_candidates_fraction < 1:
            raise ValueError("MI top sampling fractions must be between 0 and 1")
        if self.mi_tau_q <= 0 or self.mi_bo_steps < 0 or self.mi_z_min < 0 or self.mi_delta < 0:
            raise ValueError("Invalid ORPT intervention settings")

    @property
    def run_dir(self) -> Path:
        return self.bolt_root / "runs" / self.experiment_id

    trajectories_dir = property(lambda self: self.run_dir / "trajectories")
    milestones_dir = property(lambda self: self.run_dir / "milestones")
    checkpoints_dir = property(lambda self: self.run_dir / "checkpoints")
    heldout_dir = property(lambda self: self.run_dir / "heldout")
    aggregate_dir = property(lambda self: self.run_dir / "aggregate")
    sampling_dir = property(lambda self: self.run_dir / "sampling")
    tensorboard_dir = property(lambda self: self.run_dir / "tensorboard")
    orpt_pairs_dir = property(lambda self: self.run_dir / "orpt_pairs")
    mi_evaluations_dir = property(lambda self: self.run_dir / "mi_evaluations")

    def milestone_checkpoint_dir(self, milestone: int) -> Path:
        return self.checkpoints_dir / f"BOLT-{milestone}" / f"epoch_{self.sft_epochs - 1}"

    def orpt_checkpoint_dir(self, milestone: int) -> Path:
        return self.checkpoints_dir / f"ORPT-{milestone}" / f"epoch_{self.orpt_epochs - 1}"

    def ensure_dirs(self) -> None:
        for folder in (self.trajectories_dir, self.milestones_dir, self.checkpoints_dir,
                       self.heldout_dir, self.aggregate_dir, self.sampling_dir, self.tensorboard_dir):
            folder.mkdir(parents=True, exist_ok=True)
        if self.build_orpt:
            self.orpt_pairs_dir.mkdir(parents=True, exist_ok=True)
            self.mi_evaluations_dir.mkdir(parents=True, exist_ok=True)


def load_catalog(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text())
    prompt = data["prompt_format"]
    if prompt["optimized_token_count"] != 4 or prompt["fixed_text"]:
        raise ValueError("Catalog must specify exactly four optimized tokens and no fixed text")
    tasks = {row["task_id"]: row for row in data["tasks"]}
    if len(tasks) != len(data["tasks"]):
        raise ValueError("Duplicate task IDs in catalog")
    return tasks


def task_split(cfg: ExperimentConfig) -> tuple[list[str], list[str]]:
    ids = list(load_catalog(cfg.catalog_path))
    if cfg.num_train_tasks + cfg.num_heldout_tasks > len(ids):
        raise ValueError("Train and heldout counts exceed the catalog")
    random.Random(cfg.split_seed).shuffle(ids)
    return ids[:cfg.num_train_tasks], ids[cfg.num_train_tasks:cfg.num_train_tasks + cfg.num_heldout_tasks]


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path).resolve()
    source = path.read_bytes()
    values = yaml.safe_load(source)
    cfg = ExperimentConfig(**values)
    if cfg.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = cfg.cuda_visible_devices
    task_split(cfg)
    cfg.ensure_dirs()
    snapshot = cfg.run_dir / "config.yaml"
    if snapshot.exists() and snapshot.read_bytes() != source:
        saved = yaml.safe_load(snapshot.read_bytes())
        current = dict(values)
        # A GPU assignment changes where the run executes, not the experiment.
        # Keep the original snapshot so the run's recorded settings stay intact.
        saved.pop("cuda_visible_devices", None)
        current.pop("cuda_visible_devices", None)
        if saved != current:
            raise ValueError(f"{snapshot} differs from {path}; choose another experiment_id")
    if not snapshot.exists():
        snapshot.write_bytes(source)
    split_path = cfg.run_dir / "task_split.json"
    train, heldout = task_split(cfg)
    split = {"train": train, "heldout": heldout, "split_seed": cfg.split_seed,
             "catalog_sha256": hashlib.sha256(cfg.catalog_path.read_bytes()).hexdigest()}
    if split_path.exists() and json.loads(split_path.read_text()) != split:
        raise ValueError("Task split changed for an existing experiment")
    split_path.write_text(json.dumps(split, indent=2) + "\n")
    return cfg
