"""Single entry point for the eval chain, for EITHER domain.

UPDATE 2026-11-11: this CLI is no longer mol-dedicated. `--domain
{peptide,mol}` (default: mol, so every previous invocation is unchanged)
selects the domain module at run time via a deferred import in main(), the
same pattern compute/true_budget.py already used, instead of binding
`domains.mol` at import time. domains/peptide.py is live again and has full
interface parity for the figure/table path.

Domain-specific caveats still apply to the *live-compute* subcommands:
generate_raw/incumbent/fixed_target_bo are peptide's engines, and domains.mol
has NO live-compute port (raises NotImplementedError by name -- see
domains/mol.py's own docstring for why: mol's real sampling/BO already exists
in mol_experiment/, just never wired through these engines) and no summary-CSV
writer either. So for mol, main_bo_fig1b and main_results_table are the two
that work: they read already-computed heldout trajectories
(mol_experiment.cli eval's own output,
runs/mol/<experiment_id>/heldout/<arm>-<milestone>/task_XXXX.csv) through a
thin on-disk symlink layer -- see link_heldout below -- into the directory
shape bo_work_dir_for expects. For peptide, every subcommand works.

main_bo_fig1b and main_results_table also take an optional --h0-run-dir, which
adds the ORPT-H0 rollout-horizon ablation to the baseline comparison. Omit it
and the output is byte-identical to before that flag existed.

Run as a module from the BOLT repo root:

    # one-time, after mol_experiment.cli eval has produced heldout/ results:
    # symlink them into the eval_fixed_target_bo/<task_set>/<arm>-<milestone>__target<N>
    # layout main_bo.py / main_results_table.py read (idempotent, safe to re-run).
    python -m experiments.eval2.cli link_heldout \\
        --run-dir runs/mol/mol_main_bolt --target-pool-size 1000
    python -m experiments.eval2.cli link_heldout \\
        --run-dir runs/mol/mol_main_orpt_h1 --target-pool-size 1000

    # figures (pure post-hoc, no GPU)
    python -m experiments.eval2.cli main_bo_fig1b \\
        --config mol_experiment/configs/mol_eval_bolt.yaml \\
        --bolt-run-dir runs/mol/mol_main_bolt --orpt-run-dir runs/mol/mol_main_orpt_h1 \\
        --out-dir experiments/eval2/results/mol

    python -m experiments.eval2.cli main_results_table \\
        --config mol_experiment/configs/mol_eval_bolt.yaml \\
        --bolt-run-dir runs/mol/mol_main_bolt --orpt-run-dir runs/mol/mol_main_orpt_h1 \\
        --out-dir experiments/eval2/results/mol
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from pathlib import Path

from .compute import fixed_target_bo, generate_raw, incumbent, reports
from .core.arms import load_arms
from .core.spec import DOMAIN_SLUG
from .core.pools import bo_k_checkpoints
from .figures import ablation, fewshot, main_bo, main_results_table, scaling


def _csv_list(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    return [item.strip() for item in raw.split(",") if item.strip()]


def _int_list(raw: str | None) -> list[int] | None:
    items = _csv_list(raw)
    return [int(i) for i in items] if items else None


def _parse_run_dirs(pairs: list[str]) -> dict[str, Path]:
    out = {}
    for pair in pairs:
        arm, _, path = pair.partition("=")
        if not path:
            raise argparse.ArgumentTypeError(f"--run-dir expects ARM=PATH, got {pair!r}")
        out[arm] = Path(path)
    return out


def _load(domain, args):
    """Shared setup for the compute subcommands: config, GPU pinning, arms."""
    cfg = domain.load_config(args.config)
    if args.cuda_visible_devices is not None:
        cfg = dataclasses.replace(cfg, cuda_visible_devices=str(args.cuda_visible_devices))
        # load_config() only sets this env var from the config *file's* own
        # cuda_visible_devices (normally unset); this shard's actual GPU
        # arrives one line later via --cuda-visible-devices, so it must be
        # applied here too -- otherwise every in-process torch call this CLI
        # process makes directly (OptFormer/LLAMBO's model load, unlike every
        # other arm's subprocess-launched real BO) silently falls back to
        # physical GPU 0 regardless of which shard it is, which is exactly
        # the mass OOM seen when 4-5 shards' OptFormer/LLAMBO all pile onto
        # GPU 0 at once. Must happen before any CUDA call in this process.
        os.environ["CUDA_VISIBLE_DEVICES"] = cfg.cuda_visible_devices
    specs = load_arms(args.arms_file, arms=_csv_list(args.arms), milestones=_int_list(args.milestones))
    return cfg, specs, _csv_list(args.task_sets) or ["heldout"]


def _add_compute_args(p, with_out_dir: bool = True):
    p.add_argument("--config", required=True, help="Config supplying similarity_threshold / init_size / task universe")
    p.add_argument("--arms-file", required=True, help="e.g. experiments/eval2/arm_specs/main.yaml")
    p.add_argument("--arms", default=None, help="Comma-separated subset of arm names (sharding)")
    p.add_argument("--milestones", default=None, help="Comma-separated subset of milestones (sharding)")
    p.add_argument("--task-sets", default="heldout")
    p.add_argument("--cuda-visible-devices", default=None, help="Pin this shard to one GPU")
    if with_out_dir:
        p.add_argument("--out-dir", required=True, type=Path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate_raw", help="Sample raw proposals from each arm's checkpoint")
    _add_compute_args(p, with_out_dir=False)

    p = sub.add_parser("incumbent", help="Best-of-k proposal quality + rejection rates (fig:fewshot data)")
    _add_compute_args(p)
    p.add_argument("--n-proposals-checkpoints", default=None, help="Default: cfg.table_k_checkpoints")

    p = sub.add_parser("fixed_target_bo", help="Fixed-size rejection-sampled pool + real BO (fig:main-bo data)")
    _add_compute_args(p)
    p.add_argument("--target-pool-sizes", default=None, help="Comma-separated fixed init-pool sizes")
    p.add_argument("--limit-tasks", type=int, default=None, help="Smoke test: first N tasks per task_set only")

    p = sub.add_parser("baselines_report", help="POGPE/SGPE and LLAMBO text reports")
    p.add_argument("--config", required=True)
    p.add_argument("--results-dir", required=True, help="Comma-separated")
    p.add_argument("--bo-calls", type=int, default=None, help="Default: cfg.oracle_budget")

    p = sub.add_parser("main_bo", help="fig:main-bo")
    p.add_argument("--milestone", type=int, required=True)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--run-dir", action="append", required=True, help="Repeatable ARM=PATH")
    p.add_argument("--task-set", default="heldout")
    p.add_argument("--target-pool-size", type=int, default=None, help="Default: cfg.init_size")
    p.add_argument("--out-dir", required=True, type=Path)

    p = sub.add_parser("link_heldout", help="mol only: symlink mol_experiment.cli eval's heldout/ "
                        "output into the eval_fixed_target_bo/ layout main_bo_fig1b/main_results_table read")
    p.add_argument("--run-dir", required=True, type=Path, help="e.g. runs/mol/mol_main_bolt")
    p.add_argument("--task-set", default="heldout")
    p.add_argument("--target-pool-size", type=int, required=True, help="Must match the init pool size "
                    "every unit under <run-dir>/heldout/ was actually evaluated at (eval_init_size)")

    p = sub.add_parser("main_bo_fig1b", help="fig:main-bo, paper-Figure-1(b)-style, "
                        "one line per milestone/n_experts per arm -- see figures/main_bo.py::generate_fig1b")
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--bolt-run-dir", required=True, type=Path)
    p.add_argument("--orpt-run-dir", required=True, type=Path)
    p.add_argument("--task-set", default="heldout")
    p.add_argument("--target-pool-size", type=int, default=None, help="Default: cfg.init_size")
    p.add_argument("--orpt-arm", default="ORPT-H1")
    p.add_argument("--h0-run-dir", default=None, type=Path,
                    help="Optional ORPT-H0 (rollout-horizon ablation) run dir. When given, H0 is "
                         "added to this baseline comparison; omit it to reproduce the previous output exactly.")
    p.add_argument("--h0-arm", default="ORPT-H0")
    p.add_argument("--representative-milestones", default=None,
                    help="Comma-separated BOLT/ORPT milestones shown against every baseline in the "
                    "non-boltorpt PNGs (MTBO/OptFormer are always pinned to --single-milestone regardless). "
                    "Default: figures/main_bo.py's own FIG1B_REPRESENTATIVE_MILESTONES (378).")
    p.add_argument("--single-milestone", type=int, default=900, help="MTBO/OptFormer's fixed comparison point")
    p.add_argument("--out-dir", required=True, type=Path)

    p = sub.add_parser("main_results_table", help="tab:main-results")
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--bolt-run-dir", required=True, type=Path)
    p.add_argument("--orpt-run-dir", required=True, type=Path)
    p.add_argument("--task-set", default="heldout")
    p.add_argument("--target-pool-size", type=int, default=None, help="Default: cfg.init_size")
    p.add_argument("--orpt-arm", default="ORPT-H1")
    p.add_argument("--h0-run-dir", default=None, type=Path,
                    help="Optional ORPT-H0 (rollout-horizon ablation) run dir. When given, H0 is "
                         "added to this baseline comparison; omit it to reproduce the previous output exactly.")
    p.add_argument("--h0-arm", default="ORPT-H0")
    p.add_argument("--out-dir", required=True, type=Path)

    p = sub.add_parser("fewshot", help="fig:fewshot")
    p.add_argument("--milestone", type=int, required=True)
    p.add_argument("--results-dir", required=True, help="Comma-separated")
    p.add_argument("--task-set", default="heldout")
    p.add_argument("--out-dir", required=True, type=Path)

    p = sub.add_parser("scaling", help="fig:scaling (init + finalbo PNGs)")
    p.add_argument("--results-dir", required=True, help="Comma-separated")
    p.add_argument("--task-set", default="heldout")
    p.add_argument("--out-dir", required=True, type=Path)

    p = sub.add_parser("ablation", help="tab:ablation")
    p.add_argument("--milestone", type=int, required=True)
    p.add_argument("--results-dir", required=True, help="Comma-separated")
    p.add_argument("--task-set", default="heldout")
    p.add_argument("--out-dir", required=True, type=Path)

    # --domain belongs to each subcommand, not the top level: every other flag
    # in this CLI is subcommand-scoped, so a top-level one would have to be
    # typed before the subcommand and is an easy mistake. Attaching it here
    # (rather than in each add_parser call) keeps the subparsers above
    # uncluttered. Deliberately NOT also declared at top level -- argparse
    # would let the subparser default silently overwrite a top-level value,
    # which for this flag means quietly running the wrong domain.
    for _subparser in sub.choices.values():
        _subparser.add_argument(
            "--domain", choices=("peptide", "mol"), default="mol",
            help="Which domain to run (default: mol, matching this CLI's previous behaviour)")

    return parser


def main() -> None:
    args = build_parser().parse_args()

    # Deferred import, same pattern as compute/true_budget.py: the domain
    # module is chosen at run time instead of being bound at import time, so
    # this CLI is no longer locked to one domain.
    if args.domain == "peptide":
        from .domains import peptide as domain
    else:
        from .domains import mol as domain
    domain_slug = getattr(domain, "NAME", DOMAIN_SLUG)

    if args.command == "generate_raw":
        cfg, specs, task_sets = _load(domain, args)
        generate_raw.run(domain, cfg, specs, task_sets)

    elif args.command == "incumbent":
        cfg, specs, task_sets = _load(domain, args)
        incumbent.run(domain, cfg, specs, task_sets, args.out_dir,
                      n_proposals_checkpoints=_int_list(args.n_proposals_checkpoints))

    elif args.command == "fixed_target_bo":
        cfg, specs, task_sets = _load(domain, args)
        fixed_target_bo.run(domain, cfg, specs, task_sets, args.out_dir,
                            target_pool_sizes=_int_list(args.target_pool_sizes),
                            limit_tasks=args.limit_tasks)

    elif args.command == "baselines_report":
        cfg = domain.load_config(args.config)
        bo_calls = args.bo_calls if args.bo_calls is not None else max(bo_k_checkpoints(cfg))
        reports.run(_csv_list(args.results_dir), bo_calls)

    elif args.command == "main_bo":
        main_bo.generate(
            domain,
            milestone=args.milestone,
            config_path=args.config,
            run_dirs=_parse_run_dirs(args.run_dir),
            task_set=args.task_set,
            out_dir=args.out_dir,
            target_pool_size=args.target_pool_size,
        )

    elif args.command == "fewshot":
        fewshot.generate(
            milestone=args.milestone,
            results_dirs=_csv_list(args.results_dir),
            task_set=args.task_set,
            out_dir=args.out_dir,
            domain_slug=domain_slug,
        )

    elif args.command == "scaling":
        results_dirs = _csv_list(args.results_dir)
        scaling.generate_init(results_dirs=results_dirs, task_set=args.task_set, out_dir=args.out_dir,
                              domain_slug=domain_slug)
        scaling.generate_finalbo(results_dirs=results_dirs, task_set=args.task_set, out_dir=args.out_dir,
                                 domain_slug=domain_slug)

    elif args.command == "ablation":
        ablation.generate(
            results_dirs=_csv_list(args.results_dir),
            task_set=args.task_set,
            milestone=args.milestone,
            out_dir=args.out_dir,
            domain_slug=domain_slug,
        )

    elif args.command == "link_heldout":
        from .domains.mol import link_heldout

        link_heldout(args.run_dir, args.task_set, args.target_pool_size)

    elif args.command == "main_bo_fig1b":
        kwargs = {}
        if args.representative_milestones is not None:
            kwargs["representative_milestones"] = tuple(_int_list(args.representative_milestones))
        main_bo.generate_fig1b(
            domain,
            config_path=args.config,
            bolt_run_dir=args.bolt_run_dir,
            orpt_run_dir=args.orpt_run_dir,
            task_set=args.task_set,
            out_dir=args.out_dir,
            target_pool_size=args.target_pool_size,
            orpt_arm=args.orpt_arm,
            single_milestone=args.single_milestone,
            h0_run_dir=args.h0_run_dir,
            h0_arm=args.h0_arm,
            **kwargs,
        )

    elif args.command == "main_results_table":
        main_results_table.generate(
            domain,
            config_path=args.config,
            bolt_run_dir=args.bolt_run_dir,
            orpt_run_dir=args.orpt_run_dir,
            task_set=args.task_set,
            out_dir=args.out_dir,
            target_pool_size=args.target_pool_size,
            orpt_arm=args.orpt_arm,
            h0_run_dir=args.h0_run_dir,
            h0_arm=args.h0_arm,
        )


if __name__ == "__main__":
    main()
