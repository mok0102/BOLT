"""Sequential multi-task trajectories and milestone SFT checkpoints."""

from __future__ import annotations

import gc
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .model_utils import FINE_TUNING_DIR, _load_hf_model, cleanup_intermediate_epochs

from .config import ExperimentConfig, load_catalog, task_split
from .prompts import messages
from .steps import run_bo, sample_initial_prompts
from .token_space import allowed_token_ids, decode_prompt, format_token_list, parse_prompt
from .tune_runner import run_tune


def _tokenizer_and_allowed():
    from transformers import CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    return tokenizer, allowed_token_ids(tokenizer)


def build_sft_data(cfg: ExperimentConfig, milestone: int) -> Path:
    if milestone not in cfg.milestones:
        raise ValueError(f"Unknown milestone: {milestone}")
    train, _ = task_split(cfg)
    catalog = load_catalog(cfg.catalog_path)
    tokenizer, allowed = _tokenizer_and_allowed()
    allowed_set = set(allowed.tolist())
    target = cfg.milestones_dir / f"train_data_{milestone}.jsonl"
    rows = []
    for task_id in train[:milestone]:
        path = cfg.trajectories_dir / f"{task_id}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        # JoCo Turbo may discover CLIP fragments. Keep the highest-scoring
        # prompts the four-word LLM can actually learn to propose.
        frame = pd.read_csv(path).sort_values("train_y", ascending=False)
        added = 0
        for row in frame.itertuples():
            ids = tuple(json.loads(row.train_x))
            if cfg.llm_output_format == "token_list":
                if not set(ids).issubset(allowed_set):
                    continue
                prompt = format_token_list(tokenizer, ids)
            else:
                prompt = decode_prompt(tokenizer, ids)
                if parse_prompt(tokenizer, prompt, allowed) != ids:
                    continue
            rows.append({"messages": messages(catalog[task_id], prompt,
                                              output_format=cfg.llm_output_format)})
            added += 1
            if added == cfg.sft_top_n_per_task:
                break
        if added == 0:
            raise ValueError(f"No round-trip-valid SFT prompt for {task_id}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return target


def train_milestone(cfg: ExperimentConfig, milestone: int) -> Path:
    final = cfg.milestone_checkpoint_dir(milestone)
    if final.exists():
        return final
    data = build_sft_data(cfg, milestone)
    if cfg.proposal_source == "random":
        final.mkdir(parents=True)
        (final / "RANDOM_PROPOSAL_MARKER").write_text(f"sft_data={data}\n")
        return final
    from .model_utils import check_training_size

    directory = cfg.bolt_root / FINE_TUNING_DIR
    check_training_size(data, directory / "torchtune_config" / cfg.torchtune_config, cfg.sft_epochs)
    output = cfg.checkpoints_dir / f"BOLT-{milestone}"
    run_tune(["tune", "run", "--nnodes", "1", "--nproc_per_node", "1", cfg.torchtune_recipe,
          "--config", f"torchtune_config/{cfg.torchtune_config}", f"output_dir={output}",
          f"dataset.data_files={data}", f"checkpointer.checkpoint_dir={cfg.base_checkpoint_dir}",
          f"tokenizer.path={cfg.base_checkpoint_dir}/vocab.json",
          f"tokenizer.merges_file={cfg.base_checkpoint_dir}/merges.txt",
          f"epochs={cfg.sft_epochs}", "seed=42",
          f"metric_logger.log_dir={cfg.tensorboard_dir / f'BOLT-{milestone}'}"], directory, cfg)
    if not final.exists():
        raise RuntimeError(f"SFT did not produce {final}")
    cleanup_intermediate_epochs(output, final)
    return final


def _release_model() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_bo_worker(cfg: ExperimentConfig, config_path: Path, task_id: str, gpu: str) -> None:
    log_path = cfg.trajectories_dir / f"{task_id}.worker.log"
    command = [sys.executable, "-m", "prompt_optim_experiment", "trajectory_task",
               "--config", str(config_path), "--task-id", task_id, "--gpu", gpu]
    print(f"[trajectory] task={task_id} GPU={gpu} log={log_path}", flush=True)
    with log_path.open("a") as log:
        result = subprocess.run(command, cwd=cfg.bolt_root, stdout=log,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"Trajectory failed for {task_id}; see {log_path}")


def _run_gpu_queue(cfg: ExperimentConfig, config_path: Path,
                   task_ids: list[str], gpu: str) -> None:
    for task_id in task_ids:
        _run_bo_worker(cfg, config_path, task_id, gpu)


def run_trajectory_chain(cfg: ExperimentConfig, *, config_path: Path | None = None,
                         bo_gpus: tuple[str, ...] = ()) -> None:
    if bo_gpus and config_path is None:
        raise ValueError("config_path is required for parallel trajectory workers")
    if len(set(bo_gpus)) != len(bo_gpus) or any(not gpu.isdigit() for gpu in bo_gpus):
        raise ValueError("bo_gpus must contain distinct CUDA device indices")
    train, _ = task_split(cfg)
    catalog = load_catalog(cfg.catalog_path)
    tokenizer, allowed = _tokenizer_and_allowed()
    start = 0
    for end in cfg.milestones:
        checkpoint = (cfg.orpt_checkpoint_dir(start) if cfg.build_orpt
                      else cfg.milestone_checkpoint_dir(start)) if start else None
        pending = [task_id for task_id in train[start:end]
                   if not (cfg.trajectories_dir / f"{task_id}.csv").exists()]
        initial_by_task = {}
        loaded = None
        to_sample = [task_id for task_id in pending
                     if not (cfg.trajectories_dir / f"{task_id}.init_plan.json").exists()]
        if to_sample and checkpoint is not None and cfg.proposal_source == "llm":
            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            loaded = _load_hf_model(checkpoint, cfg.base_checkpoint_dir)
            for task_id in to_sample:
                index = train.index(task_id)
                initial_by_task[task_id] = sample_initial_prompts(
                    cfg, checkpoint, catalog[task_id], tokenizer, allowed, cfg.init_size,
                    cfg.bo_seed + index, cfg.sampling_dir / f"train_{task_id}.jsonl", loaded,
                )
        loaded = None
        _release_model()
        if bo_gpus:
            for task_id, (ids, sources) in initial_by_task.items():
                plan_path = cfg.trajectories_dir / f"{task_id}.init_plan.json"
                plan_path.write_text(json.dumps({"task_id": task_id,
                                                 "seed": cfg.bo_seed + train.index(task_id),
                                                 "diffusion_noise_seed": cfg.diffusion_noise_seed,
                                                 "token_ids": ids, "sources": sources}))
            queues = [pending[index::len(bo_gpus)] for index in range(len(bo_gpus))]
            with ThreadPoolExecutor(max_workers=len(bo_gpus)) as pool:
                futures = [pool.submit(_run_gpu_queue, cfg, config_path, queue, gpu)
                           for queue, gpu in zip(queues, bo_gpus) if queue]
                for future in futures:
                    future.result()
        else:
            for task_id in pending:
                index = train.index(task_id)
                initial = initial_by_task.get(task_id)
                run_bo(cfg, catalog[task_id], cfg.trajectories_dir / f"{task_id}.csv",
                       seed=cfg.bo_seed + index,
                       initial_ids=initial[0] if initial else None,
                       initial_sources=initial[1] if initial else None)
        train_milestone(cfg, end)
        if cfg.build_orpt:
            from .orpt import train_orpt_milestone
            train_orpt_milestone(cfg, end)
        start = end
