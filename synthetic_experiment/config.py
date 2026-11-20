"""YAML configuration for the Branin BOLT/MI-ORPT experiment."""

from __future__ import annotations

import os
import difflib
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .task_splits import sample_task_values

BOLT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class ExperimentConfig:
    experiment_id: str
    objective: str = "branin"
    milestones: list[int] = field(default_factory=lambda: [10, 20])
    oracle_budget: int = 50
    init_size: int = 10
    bsz: int = 1
    sft_epochs: int = 1
    num_train_tasks: int = 100
    num_heldout_tasks: int = 20
    task_seed: int = 0
    bo_seed: int = 42
    bo_candidate_pool_size: int = 2048
    bo_lengthscale: float = 0.2
    bo_ucb_beta: float = 2.0
    trajectory_parallel_workers: int = 2
    # random makes a dependency-light end-to-end baseline/smoke run. llm
    # samples coordinates from the latest BOLT/ORPT checkpoint.
    proposal_source: str = "random"
    sampling_temperature: float = 0.7
    sft_top_n_per_task: int = 20
    # Optional two-basin SFT experiment. Each center contributes the same
    # number of examples; initial BO observations guarantee the pool exists.
    sft_balanced_mode_centers: list[list[float]] | None = None
    sft_examples_per_mode: int = 10
    sft_mode_radius: float = 1.5
    sft_mode_initial_std: float = 0.25
    score_linear_x1: float = 0.0
    orpt_pair_strategy: str = "mi"
    cross_sft_offsets: list[int] = field(default_factory=lambda: [0, 8, 9])
    sft_reference_data_path: Path | None = None
    bolt_reference_checkpoint_dir: Path | None = None
    torchtune_config: str = "qwen_2_5_3B_lora.yaml"
    torchtune_recipe: str = "lora_finetune_distributed"
    base_checkpoint_dir: Path = field(
        default_factory=lambda: BOLT_ROOT / "fine-tuning/query_plans/ckpt/Qwen2.5-3B-Instruct"
    )
    cuda_visible_devices: str | None = None
    build_orpt: bool = False
    build_stbo: bool = False
    build_pogpe: bool = False
    build_sgpe: bool = False
    build_mtbo: bool = False
    mtbo_top_n_per_task: int = 20
    mtbo_max_train_points: int = 256
    build_optformer: bool = False
    build_llambo: bool = False
    baseline_source_run_dir: Path | None = None
    gp_expert_top_n_per_task: int = 30
    optformer_epochs: int = 1
    optformer_context_length: int = 20
    optformer_windows_per_task: int = 50
    llambo_candidates: int = 8
    llambo_mc_samples: int = 4
    llambo_context_length: int = 20
    llambo_max_input_tokens: int = 1_000_000
    llambo_alpha: float = 0.1
    orpt_epochs: int = 1
    orpt_beta: float = 0.1
    orpt_lr: float = 2e-5
    orpt_torchtune_config: str = "qwen_2_5_3B_lora_dpo.yaml"
    orpt_torchtune_recipe: str = "lora_dpo_distributed"
    mi_num_backgrounds: int = 8
    mi_reference_source: str = "model"
    mi_background_max_quantile: float = 1.0
    mi_target_pairs_per_task: int = 1
    mi_max_candidates_per_task: int = 3
    mi_tau_q: float = 1.0
    mi_z_min: float = 1.96
    mi_delta_t: float = 0.0
    mi_seed: int = 42
    mi_parallel_workers: int = 8
    mi_bo_steps: int = 1
    # MI one-step BO can use a greedier, more local acquisition model than
    # the regular trajectory/evaluation BO without changing that baseline.
    mi_bo_candidate_pool_size: int | None = None
    mi_bo_lengthscale: float = 0.2
    mi_bo_ucb_beta: float = 2.0
    # candidate_acquired_best counts both the intervention and the point
    # subsequently acquired because of it, without letting the shared
    # background incumbent mask candidate differences.
    mi_utility_mode: str = "acquired_score"
    table_k_checkpoints: list[int] | None = None
    bolt_root: Path = BOLT_ROOT
    train_task_t_override: list[float] | None = None
    heldout_task_t_override: list[float] | None = None
    quadratic_init_bounds: list[float] | None = None
    quadratic_init_diagonal_bounds: list[float] | None = None
    quadratic_init_noise_std: float = 0.0

    def __post_init__(self) -> None:
        self.bolt_root = Path(self.bolt_root)
        if self.quadratic_init_bounds is not None:
            bounds = self.quadratic_init_bounds
            if (self.objective != "quadratic" or len(bounds) != 2 or
                    not -10 <= bounds[0] < bounds[1] <= 10):
                raise ValueError("quadratic_init_bounds must be [low, high] within [-10, 10]")
        if self.quadratic_init_diagonal_bounds is not None:
            bounds = self.quadratic_init_diagonal_bounds
            if (self.objective != "quadratic" or self.quadratic_init_bounds is not None or
                    len(bounds) != 2 or not -10 <= bounds[0] < bounds[1] <= 10 or
                    self.quadratic_init_noise_std < 0):
                raise ValueError("invalid quadratic diagonal initial design")
        if self.objective not in {"branin", "metabo_branin", "quadratic", "ackley50", "ackley53"}:
            raise ValueError("objective must be branin, metabo_branin, quadratic, ackley50, or ackley53")
        if self.objective == "quadratic" and (self.score_linear_x1 != 0 or
            self.sft_balanced_mode_centers is not None or self.orpt_pair_strategy == "cross_sft_modes"):
            raise ValueError("quadratic does not support Branin-specific tilt or mode settings")
        if self.objective == "quadratic" and any((self.build_mtbo, self.build_sgpe)):
            raise ValueError("quadratic does not support MTBO or SGPE")
        if self.objective == "metabo_branin" and (self.score_linear_x1 != 0 or
            self.sft_balanced_mode_centers is not None or self.orpt_pair_strategy == "cross_sft_modes"):
            raise ValueError("metabo_branin does not support Branin-specific tilt or mode settings")
        if self.objective == "metabo_branin" and any((self.build_mtbo, self.build_pogpe,
            self.build_sgpe, self.build_optformer, self.build_llambo)):
            raise ValueError("metabo_branin currently supports BOLT, ORPT, and STBO only")
        if self.objective.startswith("ackley") and (self.sft_balanced_mode_centers is not None or
            self.orpt_pair_strategy == "cross_sft_modes" or self.score_linear_x1 != 0):
            raise ValueError("Ackley does not support Branin-specific mode/tilt settings")
        if self.objective == "ackley50" and any((self.build_mtbo, self.build_pogpe,
            self.build_sgpe, self.build_optformer, self.build_llambo)):
            raise ValueError("Ackley-50 currently supports BOLT, ORPT, and STBO only")
        self.milestones = sorted(set(self.milestones))
        if not self.milestones or self.milestones[0] < 1 or self.milestones[-1] > self.num_train_tasks:
            raise ValueError("milestones must be within the training task count")
        if self.init_size < 2 or self.oracle_budget < 1 or self.bsz < 1:
            raise ValueError("init_size >= 2, oracle_budget >= 1, and bsz >= 1 are required")
        if self.trajectory_parallel_workers < 1:
            raise ValueError("trajectory_parallel_workers must be at least 1")
        if self.bo_candidate_pool_size < 1 or self.bo_lengthscale <= 0 or self.bo_ucb_beta < 0:
            raise ValueError("invalid regular BO acquisition settings")
        if self.proposal_source not in {"random", "llm"}:
            raise ValueError("proposal_source must be random or llm")
        if self.orpt_pair_strategy not in {"mi", "cross_sft_modes"}:
            raise ValueError("orpt_pair_strategy must be mi or cross_sft_modes")
        if self.orpt_pair_strategy == "cross_sft_modes" and (
            self.sft_reference_data_path is None or self.bolt_reference_checkpoint_dir is None
            or self.sft_balanced_mode_centers is None or not self.cross_sft_offsets
        ):
            raise ValueError("cross_sft_modes needs source SFT data, BOLT checkpoint, centers, and offsets")
        if self.sft_balanced_mode_centers is not None:
            if (len(self.sft_balanced_mode_centers) != 2
                    or any(len(center) != 2 for center in self.sft_balanced_mode_centers)
                    or self.sft_examples_per_mode < 1
                    or self.sft_top_n_per_task != 2 * self.sft_examples_per_mode
                    or self.init_size < 2 * self.sft_examples_per_mode
                    or self.sft_mode_radius <= 0 or self.sft_mode_initial_std <= 0):
                raise ValueError("balanced SFT needs two 2D centers, matching quotas, and enough initial points")
        if self.build_orpt and (self.mi_num_backgrounds < 2 or self.mi_max_candidates_per_task < 2):
            raise ValueError("MI-ORPT needs at least two backgrounds and two candidates")
        if not 0.0 < self.mi_background_max_quantile <= 1.0:
            raise ValueError("mi_background_max_quantile must be in (0, 1]")
        if self.mi_reference_source not in {"model", "uniform"}:
            raise ValueError("mi_reference_source must be model or uniform")
        if self.mi_tau_q <= 0 or self.mi_target_pairs_per_task < 1:
            raise ValueError("invalid MI distribution/pair settings")
        if self.mi_parallel_workers < 1:
            raise ValueError("mi_parallel_workers must be at least 1")
        if min(self.mtbo_top_n_per_task, self.mtbo_max_train_points,
               self.gp_expert_top_n_per_task, self.optformer_epochs, self.optformer_context_length,
               self.optformer_windows_per_task, self.llambo_candidates, self.llambo_mc_samples,
               self.llambo_context_length, self.llambo_max_input_tokens) < 1:
            raise ValueError("baseline sizes, epochs, and token budget must be positive")
        if self.llambo_alpha < 0:
            raise ValueError("llambo_alpha must be nonnegative")
        if self.mi_bo_steps < 0:
            raise ValueError("mi_bo_steps must be nonnegative")
        if (
            (self.mi_bo_candidate_pool_size is not None and self.mi_bo_candidate_pool_size < 1)
            or self.mi_bo_lengthscale <= 0
            or self.mi_bo_ucb_beta < 0
        ):
            raise ValueError("invalid MI one-step BO acquisition settings")
        if self.mi_utility_mode not in {
            "acquired_score", "candidate_acquired_best", "terminal_best", "improvement"
        }:
            raise ValueError(
                "mi_utility_mode must be acquired_score, candidate_acquired_best, "
                "terminal_best, or improvement"
            )
        self.base_checkpoint_dir = Path(self.base_checkpoint_dir)
        if not self.base_checkpoint_dir.is_absolute():
            self.base_checkpoint_dir = self.bolt_root / self.base_checkpoint_dir
        for name in ("sft_reference_data_path", "bolt_reference_checkpoint_dir"):
            value = getattr(self, name)
            if value is not None:
                value = Path(value)
                setattr(self, name, value if value.is_absolute() else self.bolt_root / value)
        if self.baseline_source_run_dir is not None:
            value = Path(self.baseline_source_run_dir)
            self.baseline_source_run_dir = value if value.is_absolute() else self.bolt_root / value

    @property
    def task_values(self) -> tuple[list[float], list[float]]:
        train, heldout = sample_task_values(self.num_train_tasks, self.num_heldout_tasks, self.task_seed)
        return self.train_task_t_override or train, self.heldout_task_t_override or heldout

    @property
    def train_task_values(self) -> list[float]:
        return self.task_values[0]

    @property
    def heldout_task_values(self) -> list[float]:
        return self.task_values[1]

    @property
    def run_dir(self) -> Path:
        return self.bolt_root / "runs" / self.experiment_id

    trajectories_dir = property(lambda self: self.run_dir / "trajectories")
    checkpoints_dir = property(lambda self: self.run_dir / "checkpoints")
    milestones_dir = property(lambda self: self.run_dir / "milestones")
    orpt_pairs_dir = property(lambda self: self.run_dir / "orpt_pairs")
    heldout_dir = property(lambda self: self.run_dir / "heldout")
    aggregate_dir = property(lambda self: self.run_dir / "aggregate")
    tensorboard_dir = property(lambda self: self.run_dir / "tensorboard")

    def milestone_checkpoint_dir(self, milestone: int) -> Path:
        if self.bolt_reference_checkpoint_dir is not None:
            return self.bolt_reference_checkpoint_dir
        return self.checkpoints_dir / f"BOLT-{milestone}" / f"epoch_{self.sft_epochs - 1}"

    def mtbo_checkpoint(self, milestone: int) -> Path:
        return self.checkpoints_dir / f"MTBO-{milestone}" / "surrogate.npz"

    def optformer_checkpoint_dir(self, milestone: int) -> Path:
        return self.checkpoints_dir / f"OptFormer-{milestone}" / f"epoch_{self.optformer_epochs - 1}"

    def gp_expert_dir(self, milestone: int) -> Path:
        return self.run_dir / "gp_experts" / f"milestone_{milestone}"

    def orpt_checkpoint_dir(self, milestone: int) -> Path:
        return self.checkpoints_dir / f"ORPT-{milestone}" / f"epoch_{self.orpt_epochs - 1}"

    def ensure_dirs(self) -> None:
        for path in (self.trajectories_dir, self.checkpoints_dir, self.milestones_dir, self.aggregate_dir):
            path.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    if not path.is_absolute():
        path = BOLT_ROOT / path
    source = path.read_bytes()
    cfg = ExperimentConfig(**yaml.safe_load(source))
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    snapshot = cfg.run_dir / "config.yaml"
    if snapshot.exists():
        if snapshot.read_bytes() != source:
            old = snapshot.read_text()
            new = source.decode()
            if yaml.safe_load(old) != yaml.safe_load(new):
                changes = "".join(difflib.unified_diff(
                    old.splitlines(keepends=True), new.splitlines(keepends=True),
                    fromfile=str(snapshot), tofile=str(path),
                ))
                print(changes, file=sys.stderr)
                print(
                    "The existing run will be moved to a numbered backup. "
                    "A fresh run with the new config will take its place.",
                    file=sys.stderr,
                )
                try:
                    answer = input("Overwrite the active run? [y/N]: ").strip().lower()
                except EOFError:
                    answer = ""
                if answer not in {"y", "yes"}:
                    raise SystemExit("Stopped without changing the existing run.")
                number = 1
                while True:
                    backup = cfg.run_dir.with_name(f"{cfg.run_dir.name}.backup_{number:03d}")
                    if not backup.exists() and not backup.is_symlink():
                        break
                    number += 1
                cfg.run_dir.rename(backup)
                cfg.run_dir.mkdir()
                snapshot.write_bytes(source)
                print(f"Previous run saved at {backup}; new run started at {cfg.run_dir}")
    else:
        snapshot.write_bytes(source)
    if cfg.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = cfg.cuda_visible_devices
    return cfg
