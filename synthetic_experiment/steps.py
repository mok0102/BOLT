"""Shared candidate generation and dependency-light continuous GP-BO steps."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .branin import BRANIN_BOUNDS, BraninTask
from .metabo_branin import MetaBOBraninTask
from .quadratic import QUADRATIC_BOUNDS, QuadraticTask
from .ackley import ACKLEY_DIM, ACKLEY53_DIM, Ackley50Task, Ackley53Task
from .config import ExperimentConfig
from .prompts import messages, parse_point

FINE_TUNING_DIR = "fine-tuning/query_plans"


def _run(cmd: list, cwd: Path, cfg: ExperimentConfig | None = None) -> None:
    print(f"+ ({cwd}) {' '.join(map(str, cmd))}", flush=True)
    env = {**os.environ, "PAGER": "cat", "MANPAGER": "cat", "GIT_PAGER": "cat"}
    if cfg and cfg.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cfg.cuda_visible_devices
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True, env=env, stdin=subprocess.DEVNULL)


def cleanup_intermediate_epochs(root: Path, keep: Path) -> None:
    for path in root.glob("epoch_*"):
        if path.is_dir() and path != keep:
            shutil.rmtree(path)


def _uniform_points(rng: np.random.Generator, n: int, objective: str = "branin") -> np.ndarray:
    if objective == "ackley50":
        return rng.integers(0, 2, size=(n, ACKLEY_DIM)).astype(float)
    if objective == "ackley53":
        return np.column_stack((rng.integers(0, 2, size=(n, ACKLEY_DIM)),
                                rng.uniform(-1, 1, size=(n, 3)))).astype(float)
    if objective == "quadratic":
        return rng.uniform(-10.0, 10.0, size=(n, 3))
    lows = np.array([b[0] for b in BRANIN_BOUNDS])
    highs = np.array([b[1] for b in BRANIN_BOUNDS])
    return rng.uniform(lows, highs, size=(n, 2))


def baseline_initial_points(cfg: ExperimentConfig, rng: np.random.Generator) -> np.ndarray:
    """Shared initial design for nontransfer heldout baselines."""
    if cfg.objective == "quadratic" and cfg.quadratic_init_diagonal_bounds is not None:
        low, high = cfg.quadratic_init_diagonal_bounds
        centers = rng.uniform(low, high, cfg.init_size)
        points = np.repeat(centers[:, None], 3, axis=1)
        if cfg.quadratic_init_noise_std:
            points += rng.normal(0, cfg.quadratic_init_noise_std, points.shape)
        return np.clip(points, -10.0, 10.0)
    if cfg.objective == "quadratic" and cfg.quadratic_init_bounds is not None:
        low, high = cfg.quadratic_init_bounds
        return rng.uniform(low, high, size=(cfg.init_size, 3))
    return _uniform_points(rng, cfg.init_size, cfg.objective)


def _scaled(x: np.ndarray, objective: str = "branin") -> np.ndarray:
    if objective == "ackley50":
        return np.asarray(x, dtype=float) / np.sqrt(ACKLEY_DIM)
    if objective == "ackley53":
        scaled = np.asarray(x, dtype=float).copy()
        scaled[..., ACKLEY_DIM:] = (scaled[..., ACKLEY_DIM:] + 1.0) / 2.0
        return scaled / np.sqrt(ACKLEY53_DIM)
    if objective == "quadratic":
        return (np.asarray(x, dtype=float) + 10.0) / 20.0
    lows = np.array([b[0] for b in BRANIN_BOUNDS])
    spans = np.array([b[1] - b[0] for b in BRANIN_BOUNDS])
    return (x - lows) / spans


def _gp_ucb_candidate(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    pool_size: int,
    *,
    lengthscale: float = 0.2,
    beta: float = 2.0,
    objective: str = "branin",
) -> np.ndarray:
    """Fit a tiny exact RBF GP and maximize UCB over a uniform candidate bank."""
    candidates = _uniform_points(rng, pool_size, objective)
    if objective.startswith("ackley") and len(x):
        incumbent = np.asarray(x[int(np.argmax(y))], dtype=float)
        for row in candidates[:pool_size // 2]:
            row[:] = incumbent
            flips = rng.choice(ACKLEY_DIM, size=int(rng.integers(1, 6)), replace=False)
            row[flips] = 1.0 - row[flips]
            if objective == "ackley53":
                row[ACKLEY_DIM:] = np.clip(
                    incumbent[ACKLEY_DIM:] + rng.normal(0.0, 0.15, size=3), -1.0, 1.0
                )
    sx, sc = _scaled(x, objective), _scaled(candidates, objective)
    kxx = np.exp(-0.5 * np.sum((sx[:, None] - sx[None, :]) ** 2, axis=-1) / lengthscale**2)
    kxc = np.exp(-0.5 * np.sum((sx[:, None] - sc[None, :]) ** 2, axis=-1) / lengthscale**2)
    centered = y - y.mean()
    scale = max(float(y.std()), 1.0)
    try:
        alpha = np.linalg.solve(kxx + 1e-6 * np.eye(len(x)), centered / scale)
        solved = np.linalg.solve(kxx + 1e-6 * np.eye(len(x)), kxc)
    except np.linalg.LinAlgError:
        return candidates[0]
    mean = y.mean() + scale * (kxc.T @ alpha)
    variance = np.maximum(1.0 - np.sum(kxc * solved, axis=0), 1e-12)
    return candidates[int(np.argmax(mean + beta * scale * np.sqrt(variance)))]


def _load_hf_model(checkpoint: Path, base: Path):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(base, trust_remote_code=True)
    model_path = checkpoint
    # Torchtune saves both a merged HF model and a separate LoRA adapter in
    # epoch_0. Transformers interprets adapter_config.json as a PEFT-only
    # checkpoint, so expose the merged weights through an adapter-free view.
    if (checkpoint / "adapter_config.json").exists() and (checkpoint / "model.safetensors.index.json").exists():
        model_path = checkpoint / "hf_full_model"
        model_path.mkdir(exist_ok=True)
        for source in checkpoint.iterdir():
            if source.name.startswith("adapter_") or source.name == model_path.name or not source.is_file():
                continue
            target = model_path / source.name
            if not target.exists():
                target.symlink_to(source.resolve())
    model = AutoModelForCausalLM.from_pretrained(model_path, config=config, torch_dtype=torch.bfloat16, trust_remote_code=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device).eval(), tokenizer, device


def sample_from_checkpoint(
    cfg: ExperimentConfig,
    checkpoint: Path,
    task_t: float,
    n: int,
    seed: int,
    output_path: Path | None = None,
    loaded_model=None,
) -> np.ndarray:
    """Sample coordinates and persist raw/parsing/fallback provenance as JSONL."""
    import torch

    model, tokenizer, device = (
        loaded_model
        if loaded_model is not None
        else _load_hf_model(checkpoint, cfg.base_checkpoint_dir)
    )
    prompt = tokenizer.apply_chat_template(messages(task_t, objective=cfg.objective), tokenize=False, add_generation_prompt=True)
    # transformers versions differ on whether generate() accepts a
    # `generator` model kwarg. Seed torch directly for portable,
    # deterministic sampling instead of forwarding that version-specific
    # argument to generate().
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    found: list[list[float]] = []
    seen = set()
    records: list[dict] = []
    for attempt in range(1, 6):
        inputs = tokenizer([prompt] * max(n, 4), return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=True, temperature=cfg.sampling_temperature,
                                    max_new_tokens=192 if cfg.objective.startswith("ackley") else 32,
                                    pad_token_id=tokenizer.pad_token_id)
        decoded = tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for sample_index, text in enumerate(decoded):
            point = parse_point(text, cfg.objective)
            key = tuple(point) if point else None
            if point is None:
                accepted, reason = False, "parse_or_bounds_failure"
            elif key in seen:
                accepted, reason = False, "duplicate"
            elif len(found) >= n:
                accepted, reason = False, "quota_filled"
            else:
                accepted, reason = True, "accepted"
                seen.add(key)
                found.append(point)
            records.append({
                "source": "llm",
                "checkpoint": str(checkpoint),
                "task_t": task_t,
                "seed": seed,
                "attempt": attempt,
                "sample_index": sample_index,
                "prompt": prompt,
                "raw_output": text,
                "parsed_point": point,
                "accepted": accepted,
                "reason": reason,
            })
        if len(found) >= n:
            break
    rng = np.random.default_rng(seed)
    extra = _uniform_points(rng, n - len(found), cfg.objective)
    for point in extra:
        records.append({
            "source": "random_fallback",
            "checkpoint": str(checkpoint),
            "task_t": task_t,
            "seed": seed,
            "attempt": None,
            "sample_index": None,
            "prompt": prompt,
            "raw_output": None,
            "parsed_point": point.tolist(),
            "accepted": True,
            "reason": "llm_valid_pool_shortfall",
        })
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(record) + "\n" for record in records))
        tmp.replace(output_path)
    dimension = ACKLEY53_DIM if cfg.objective == "ackley53" else ACKLEY_DIM if cfg.objective == "ackley50" else 3 if cfg.objective == "quadratic" else 2
    return np.vstack([np.asarray(found).reshape(-1, dimension), extra])


def initial_points(
    cfg: ExperimentConfig,
    task_t: float,
    seed: int,
    checkpoint: Path | None = None,
    sampling_output_path: Path | None = None,
    loaded_model=None,
) -> np.ndarray:
    if checkpoint is not None and cfg.proposal_source == "llm":
        return sample_from_checkpoint(
            cfg, checkpoint, task_t, cfg.init_size, seed, sampling_output_path, loaded_model
        )
    return baseline_initial_points(cfg, np.random.default_rng(seed))


def write_trajectory(path: Path, task_t: float, x: np.ndarray, y: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["train_x", "train_y", "task_t"])
        writer.writeheader()
        for point, score in zip(x, y):
            writer.writerow({"train_x": json.dumps(point.tolist()), "train_y": float(score), "task_t": task_t})
    tmp.replace(path)
    return path


def run_bo(cfg: ExperimentConfig, task_t: float, destination: Path, *, seed: int, checkpoint: Path | None = None,
           initial_x: np.ndarray | None = None, max_bo_steps: int | None = None) -> Path:
    if destination.exists():
        return destination
    rng = np.random.default_rng(seed)
    sampling_output_path = None
    if checkpoint is not None and cfg.proposal_source == "llm":
        sampling_output_path = globals()["sampling_output_path"](cfg, checkpoint, destination)
    x = np.asarray(
        initial_x if initial_x is not None else initial_points(
            cfg, task_t, seed, checkpoint, sampling_output_path
        ),
        dtype=float,
    )
    task = (Ackley53Task(task_t) if cfg.objective == "ackley53" else
            Ackley50Task(task_t) if cfg.objective == "ackley50" else
            QuadraticTask(task_t) if cfg.objective == "quadratic" else
            MetaBOBraninTask(task_t) if cfg.objective == "metabo_branin" else
            BraninTask(task_t, linear_x1=cfg.score_linear_x1))
    y = np.asarray(task(x), dtype=float)
    steps = cfg.oracle_budget if max_bo_steps is None else max_bo_steps
    partial = destination.with_suffix(".partial.csv")
    print(
        f"[BO] start task_t={task_t:.3f} init={len(x)} steps={steps} "
        f"checkpoint={checkpoint} destination={destination}",
        flush=True,
    )
    write_trajectory(partial, task_t, x, y)
    for step in range(steps):
        point = _gp_ucb_candidate(
            x,
            y,
            rng,
            cfg.bo_candidate_pool_size,
            lengthscale=cfg.bo_lengthscale,
            beta=cfg.bo_ucb_beta,
            objective=cfg.objective,
        )
        x = np.vstack([x, point])
        y = np.append(y, task(point))
        write_trajectory(partial, task_t, x, y)
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == steps:
            print(
                f"[BO] task_t={task_t:.3f} step={step + 1}/{steps} "
                f"best={float(y.max()):.6f}",
                flush=True,
            )
    result = write_trajectory(destination, task_t, x, y)
    partial.unlink(missing_ok=True)
    return result


def sampling_output_path(cfg: ExperimentConfig, checkpoint: Path, destination: Path) -> Path:
    """Stable raw-generation log path shared by serial and batched callers."""

    checkpoint_label = next(
        (part for part in reversed(checkpoint.parts) if re.fullmatch(r"(?:BOLT|ORPT)-\d+", part)),
        "checkpoint",
    )
    try:
        relative = destination.relative_to(cfg.run_dir).with_suffix("")
        output_name = "__".join(relative.parts) + ".jsonl"
    except ValueError:
        output_name = destination.stem + ".jsonl"
    return cfg.run_dir / "sampling" / checkpoint_label / output_name


def checkpoint_milestone(path: Path) -> int:
    match = next((re.fullmatch(r"(?:BOLT|ORPT)-(\d+)", p) for p in reversed(path.parts)
                  if re.fullmatch(r"(?:BOLT|ORPT)-(\d+)", p)), None)
    if not match:
        raise ValueError(f"Cannot determine milestone from {path}")
    return int(match.group(1))
