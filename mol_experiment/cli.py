"""Single entry point for the mol_experiment package: training only. Mirrors
peptide_experiment/cli.py's shape (read-only reference, never imported --
isolation contract), minus the baseline-arm commands (train_mtbo/
train_optformer/train_gp_expert_transfer) -- those baselines have no mol
port yet (mol_experiment/config.py's own module docstring: "out of scope
until a mol MTBO/OptFormer/etc. baseline is actually requested").

Usage (run from the BOLT repo root):
    python -m mol_experiment.cli trajectory_chain \\
        --config mol_experiment/configs/mol_main_bolt.yaml
"""

from __future__ import annotations

import fire

from .config import load_config
from .trajectory_chain import run_trajectory_chain


class CLI:
    def trajectory_chain(self, config: str) -> None:
        cfg = load_config(config)
        run_trajectory_chain(cfg)

    def eval(self, config: str, arm: str, milestone: int, shard: str = "0/1") -> None:
        """Heldout BO for one arm at one milestone. Arms: BOLT, ORPT-H1 (LLM-sampled init) and the
        baselines STBO, MTBO, POGPE, SGPE, OptFormer (shared mutation init; for POGPE/SGPE the
        "milestone" is n_experts, for STBO use 0). Baseline checkpoints are read from the given
        config's run dir, so pass the BOLT run's config. The config must set eval_init_size and
        eval_oracle_budget. Parallelize by launching several processes with different
        CUDA_VISIBLE_DEVICES and --shard k/N."""
        from .eval_bo import run_heldout_eval

        run_heldout_eval(load_config(config), arm, milestone, shard)

    def train_mtbo(self, config: str, milestone: int) -> None:
        """MTBO-<milestone>: shared GP surrogate pooled over tasks [0, milestone) of THIS run's
        trajectories (use the BOLT run's config). Writes checkpoints/MTBO-<milestone>/."""
        from .baselines.gp_transfer import train_mtbo_surrogate

        train_mtbo_surrogate(load_config(config), milestone)

    def train_gp_experts(self, config: str, n_experts: int) -> None:
        """POGPE/SGPE pretrained pool: one GP expert per each of the first n_experts tasks.
        Writes checkpoints/GPExperts-<n_experts>/ (experts + poe_manifest.json)."""
        from .baselines.gp_transfer import train_gp_expert_pool

        train_gp_expert_pool(load_config(config), n_experts)

    def train_optformer(self, config: str, milestone: int) -> None:
        """OptFormer-<milestone> LLM fine-tune. Requires optformer_context_length and
        optformer_windows_per_task in the config (deliberately no defaults)."""
        from .baselines.optformer import train_optformer

        train_optformer(load_config(config), milestone)

    def eval_report(self, bolt_config: str, orpt_config: str, out_dir: str) -> None:
        """Results report over every COMPLETE (arm, milestone) unit: per-task and summary CSVs (eval2's column
        naming), paired comparisons with CIs / sign-flip p / Holm, and three figures (score vs oracle calls,
        ORPT vs every method, scaling with training tasks). Incomplete units are listed, never silently used."""
        from .eval_report import build_report

        build_report(bolt_config, orpt_config, out_dir)

    def eval_summary(self, config: str, arm: str, milestone: int) -> None:
        """Best-objective-at-k table (cfg.table_k_checkpoints) over the heldout
        tasks already evaluated for this arm/milestone; writes summary.json."""
        from .eval_bo import summarize_heldout_eval

        summarize_heldout_eval(load_config(config), arm, milestone)


if __name__ == "__main__":
    fire.Fire(CLI)
