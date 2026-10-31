"""LLM warm starts and resumable discrete GP-BO trajectories."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .model_utils import _load_hf_model

from .config import ExperimentConfig
from .gp import DeepKernelGP, JoCoTurboBO, candidate_bank
from .oracle import DiffusionOracle
from .prompts import messages
from .token_space import decode_prompt, parse_prompt, parse_token_list, random_prompts


FIELDS = ("task_id", "oracle_call", "phase", "source", "train_x", "prompt", "train_y", "image_scores")


def write_trajectory(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_trajectory(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def sample_initial_prompts(cfg: ExperimentConfig, checkpoint: Path, task: dict, tokenizer,
                           allowed: np.ndarray, n: int, seed: int, log_path: Path,
                           loaded_model=None) -> tuple[list[tuple[int, int, int, int]], list[str]]:
    import torch

    model, llm_tokenizer, device = loaded_model or _load_hf_model(checkpoint, cfg.base_checkpoint_dir)
    rendered = llm_tokenizer.apply_chat_template(
        messages(task, output_format=cfg.llm_output_format), tokenize=False, add_generation_prompt=True)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    found, seen, records = [], set(), []
    allowed_set = set(allowed.tolist())
    for attempt in range(1, cfg.sampling_attempts + 1):
        # Keep generation batches small even when init_size is 100.
        proposals_this_round = max(n - len(found), 4)
        for offset in range(0, proposals_this_round, 8):
            batch_size = min(8, proposals_this_round - offset)
            inputs = llm_tokenizer([rendered] * batch_size, return_tensors="pt", padding=True).to(device)
            with torch.inference_mode():
                output = model.generate(
                    **inputs, do_sample=True, temperature=cfg.sampling_temperature,
                    max_new_tokens=96 if cfg.llm_output_format == "token_list" else 40,
                    pad_token_id=llm_tokenizer.pad_token_id,
                )
            texts = llm_tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for text in texts:
                ids = (parse_token_list(tokenizer, text, allowed_set)
                       if cfg.llm_output_format == "token_list"
                       else parse_prompt(tokenizer, text, allowed_set))
                accepted = ids is not None and ids not in seen and len(found) < n
                records.append({"task_id": task["task_id"], "checkpoint": str(checkpoint),
                                "attempt": attempt, "raw_output": text, "token_ids": ids,
                                "accepted": accepted})
                if accepted:
                    seen.add(ids)
                    found.append(ids)
            if len(found) == n:
                break
        if len(found) == n:
            break
    fallback = random_prompts(np.random.default_rng(seed), allowed, n - len(found), seen)
    for ids in fallback:
        records.append({"task_id": task["task_id"], "checkpoint": str(checkpoint),
                        "attempt": None, "raw_output": None, "token_ids": ids,
                        "accepted": True, "source": "random_fallback"})
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("".join(json.dumps(row) + "\n" for row in records))
    return found + fallback, ["llm"] * len(found) + ["random_fallback"] * len(fallback)


def run_bo(cfg: ExperimentConfig, task: dict, destination: Path, *, seed: int,
           initial_ids: list[tuple[int, int, int, int]] | None = None,
           initial_sources: list[str] | None = None,
           oracle: DiffusionOracle | None = None) -> Path:
    """Evaluate init prompts, then run identical single-task GP BO for every arm."""
    total = cfg.init_size + cfg.oracle_budget
    if destination.exists():
        if len(read_trajectory(destination)) != total:
            raise ValueError(f"Incomplete final trajectory: {destination}")
        return destination
    oracle = oracle or DiffusionOracle(task["task_id"], noise_seed=cfg.diffusion_noise_seed,
                                       fixed_noise=cfg.fixed_diffusion_noise,
                                       full_vocabulary=cfg.bo_optimizer == "turbo" and not cfg.whole_word_tokens,
                                       whole_word_tokens=cfg.whole_word_tokens)
    if cfg.bo_optimizer == "turbo":
        from prompt_optim_experiment.joco.utils.set_seed import set_seed
        set_seed(seed)
    partial = destination.with_suffix(".partial.csv")
    plan_path = destination.with_suffix(".init_plan.json")
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if (plan["task_id"] != task["task_id"] or plan["seed"] != seed or
                plan.get("diffusion_noise_seed", seed) != cfg.diffusion_noise_seed):
            raise ValueError(f"Initialization plan does not match task or seed: {plan_path}")
        initial = [tuple(row) for row in plan["token_ids"]]
        sources = plan["sources"]
        if len(initial) != cfg.init_size or len(sources) != cfg.init_size:
            raise ValueError(f"Initialization plan has wrong size: {plan_path}")
    else:
        if initial_ids is not None:
            initial = initial_ids
        elif cfg.bo_optimizer == "turbo":
            x0 = oracle.objective.sample_discrete_x(cfg.init_size)
            token_ids = oracle.objective.word_embeddings_to_token_ids(
                x0.reshape(-1, 4, oracle.objective.word_embedding_dim))
            initial = [tuple(map(int, row)) for row in token_ids[:, 1:5].cpu().tolist()]
        else:
            initial = random_prompts(np.random.default_rng(seed), oracle.allowed_ids, cfg.init_size)
        if len(initial) != cfg.init_size or (cfg.bo_optimizer != "turbo" and len(set(initial)) != len(initial)):
            raise ValueError("Initial prompts have wrong size or duplicate token sequences")
        if any(len(ids) != 4 or not set(ids).issubset(oracle.allowed_set) for ids in initial):
            raise ValueError("Initial prompts contain invalid CLIP tokens")
        sources = initial_sources or ["random"] * cfg.init_size
        if len(sources) != cfg.init_size:
            raise ValueError("Initial prompt source count differs from init_size")
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps({"task_id": task["task_id"], "seed": seed,
                                         "diffusion_noise_seed": cfg.diffusion_noise_seed,
                                         "token_ids": initial, "sources": sources}))
    rows = read_trajectory(partial) if partial.exists() else []
    if len(rows) > total or any(row["task_id"] != task["task_id"] for row in rows):
        raise ValueError(f"Invalid partial trajectory: {partial}")
    surrogate = None

    def record(ids, phase, source):
        score, image_scores = oracle.evaluate(ids)
        if not np.isfinite(score) or not np.all(np.isfinite(image_scores)):
            raise ValueError(f"Non-finite oracle reward for {task['task_id']} prompt {ids}")
        rows.append({"task_id": task["task_id"], "oracle_call": len(rows) + 1,
                     "phase": phase, "source": source, "train_x": json.dumps(ids),
                     "prompt": decode_prompt(oracle.tokenizer, ids), "train_y": score,
                     "image_scores": json.dumps(image_scores)})
        write_trajectory(partial, rows)

    def log_progress() -> None:
        best = max(float(row["train_y"]) for row in rows)
        print(f"\nNumber of oracle calls:{len(rows)}, Best score:{best}", flush=True)

    while len(rows) < cfg.init_size:
        index = len(rows)
        record(initial[index], "init", sources[index])
    log_progress()
    if len(rows) < total:
        print(f"\nStarting Optimization of Task {task['task_id']} with "
              f"{cfg.bo_optimizer} Using Seed {seed}...", flush=True)

    batch_plan_path = destination.with_suffix(".bo_plan.json")
    while len(rows) < total:
        batch_start = cfg.init_size + ((len(rows) - cfg.init_size) // cfg.bo_batch_size) * cfg.bo_batch_size
        batch_count = min(cfg.bo_batch_size, total - batch_start)
        saved = json.loads(batch_plan_path.read_text()) if batch_plan_path.exists() else None
        if saved and saved["batch_start"] == batch_start:
            selected = [tuple(ids) for ids in saved["token_ids"]]
            if len(selected) != batch_count:
                raise ValueError(f"Invalid BO batch plan: {batch_plan_path}")
        else:
            observed = np.asarray([json.loads(row["train_x"]) for row in rows[:batch_start]], dtype=np.int64)
            scores = np.asarray([float(row["train_y"]) for row in rows[:batch_start]], dtype=float)
            if surrogate is None:
                common = dict(seed=seed, hidden_dims=cfg.dkl_hidden_dims,
                              learning_rate=cfg.dkl_learning_rate,
                              init_epochs=cfg.dkl_init_epochs,
                              update_epochs=cfg.dkl_update_epochs,
                              lookback=cfg.dkl_lookback)
                surrogate = (JoCoTurboBO(oracle.objective, batch_size=cfg.bo_batch_size, **common)
                             if cfg.bo_optimizer == "turbo"
                             else DeepKernelGP(oracle.token_embeddings, **common))
            surrogate.update(observed, scores, cfg.init_size, cfg.bo_batch_size)
            if cfg.bo_optimizer == "turbo":
                next_ids = surrogate.select_batch(observed, scores, batch_count)
            else:
                batch_index = (batch_start - cfg.init_size) // cfg.bo_batch_size
                rng = np.random.default_rng(seed + 1_000_003 * (batch_index + 1))
                candidates = candidate_bank(rng, oracle.allowed_ids, observed, scores,
                                            cfg.bo_candidate_pool_size, 2.0)
                next_ids = surrogate.select_batch(candidates, seed + batch_start, batch_count)
            selected = [tuple(map(int, ids)) for ids in next_ids]
            tmp = batch_plan_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"batch_start": batch_start, "token_ids": selected}))
            tmp.replace(batch_plan_path)
        while len(rows) < batch_start + batch_count:
            index = len(rows) - batch_start
            source = ("joco_turbo_ts_discrete" if cfg.bo_optimizer == "turbo"
                      else "vanilla_dkl_ts_discrete")
            record(selected[index], "bo", source)
        if cfg.bo_optimizer == "turbo" and surrogate is not None:
            batch_scores = [float(row["train_y"]) for row in rows[batch_start:batch_start + batch_count]]
            surrogate.update_state(batch_scores)
        log_progress()
    batch_plan_path.unlink(missing_ok=True)
    partial.replace(destination)
    print(f"\nRun data saved to {destination}", flush=True)
    return destination
