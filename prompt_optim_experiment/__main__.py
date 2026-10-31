"""Run with ``python -m prompt_optim_experiment`` from the BOLT directory."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .aggregate import build_summary, plot_summary
from .config import load_catalog, load_config, task_split
from .heldout_eval import run_heldout_eval, select_arms
from .trajectory_chain import build_sft_data, run_trajectory_chain, train_milestone


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-task diffusion prompt BO experiment")
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("show_split", "audit_data", "check_oracle", "trajectory_chain", "trajectory_task", "build_sft_data", "train_milestone", "build_orpt_pairs", "train_orpt", "heldout_eval", "aggregate"):
        child = subs.add_parser(name)
        child.add_argument("--config", required=True)
        if name in {"build_sft_data", "train_milestone", "build_orpt_pairs", "train_orpt"}:
            child.add_argument("--milestone", type=int, required=True)
        if name == "heldout_eval":
            child.add_argument("--arm", default="all", help="One arm, comma-separated arms, learned, or all")
        if name == "check_oracle":
            child.add_argument("--task_id", required=True)
            child.add_argument("--prompt", help="Four words or four CLIP token strings in an array, matching the config; random if omitted")
            child.add_argument("--noise_seed", type=int, help="Override the fixed diffusion noise seed")
        if name == "trajectory_chain":
            child.add_argument("--bo-gpus", help="Comma-separated physical GPU indices for parallel task trajectories")
        if name == "trajectory_task":
            child.add_argument("--task-id", required=True)
            child.add_argument("--gpu", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "trajectory_task":
        # load_config applies the parent config's GPU; workers override it before
        # importing torch or constructing the diffusion oracle.
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.command == "show_split":
        train, heldout = task_split(cfg)
        print(f"train ({len(train)}): {train}")
        print(f"heldout ({len(heldout)}): {heldout}")
    elif args.command == "audit_data":
        import json
        from .audit_data import audit_data
        report = audit_data(cfg)
        print(json.dumps({"experiment_id": report["experiment_id"],
                          "milestones": report["milestones"]}, indent=2))
    elif args.command == "check_oracle":
        import numpy as np
        from .oracle import DiffusionOracle
        from .token_space import decode_prompt, parse_prompt, parse_token_list, random_prompts

        catalog = load_catalog(cfg.catalog_path)
        if args.task_id not in catalog:
            parser.error(f"unknown task_id: {args.task_id}")
        noise_seed = cfg.diffusion_noise_seed if args.noise_seed is None else args.noise_seed
        oracle = DiffusionOracle(args.task_id, noise_seed=noise_seed,
                                 fixed_noise=cfg.fixed_diffusion_noise,
                                 full_vocabulary=cfg.bo_optimizer == "turbo" and not cfg.whole_word_tokens,
                                 whole_word_tokens=cfg.whole_word_tokens)
        parser_fn = parse_token_list if cfg.llm_output_format == "token_list" else parse_prompt
        ids = (parser_fn(oracle.tokenizer, args.prompt, oracle.allowed_set)
               if args.prompt else random_prompts(np.random.default_rng(cfg.bo_seed), oracle.allowed_ids, 1)[0])
        if ids is None:
            parser.error("--prompt must contain exactly four allowed CLIP tokens in the configured format")
        score, image_scores = oracle.evaluate(ids)
        print({"task_id": args.task_id, "noise_seed": noise_seed,
               "prompt": decode_prompt(oracle.tokenizer, ids),
               "token_ids": ids, "score": score, "image_scores": image_scores})
    elif args.command == "trajectory_chain":
        gpus = tuple(args.bo_gpus.split(",")) if args.bo_gpus else ()
        run_trajectory_chain(cfg, config_path=Path(args.config).resolve(), bo_gpus=gpus)
    elif args.command == "trajectory_task":
        from .steps import run_bo

        train, _ = task_split(cfg)
        if args.task_id not in train:
            parser.error("--task-id must be a training task")
        run_bo(cfg, load_catalog(cfg.catalog_path)[args.task_id],
               cfg.trajectories_dir / f"{args.task_id}.csv",
               seed=cfg.bo_seed + train.index(args.task_id))
    elif args.command == "build_sft_data":
        print(build_sft_data(cfg, args.milestone))
    elif args.command == "train_milestone":
        print(train_milestone(cfg, args.milestone))
    elif args.command in {"build_orpt_pairs", "train_orpt"}:
        from .orpt import build_orpt_pairs, train_orpt_milestone
        print(build_orpt_pairs(cfg, args.milestone) if args.command == "build_orpt_pairs"
              else train_orpt_milestone(cfg, args.milestone))
    elif args.command == "heldout_eval":
        selected = select_arms(cfg, args.arm)
        for arm in selected:
            run_heldout_eval(cfg, arm)
    else:
        plot_summary(cfg)
        print(build_summary(cfg))


if __name__ == "__main__":
    main()
