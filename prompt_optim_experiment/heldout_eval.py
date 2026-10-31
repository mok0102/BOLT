"""Matched heldout BO runs with random and LLM-proposed initial prompts."""

from __future__ import annotations

from .model_utils import _load_hf_model

from .config import ExperimentConfig, load_catalog, task_split
from .steps import run_bo, sample_initial_prompts
from .trajectory_chain import _release_model, _tokenizer_and_allowed


def arms(cfg: ExperimentConfig) -> list[str]:
    kinds = ["BOLT", "ORPT"] if cfg.build_orpt else ["BOLT"]
    return (["STBO"] + (["BASE"] if cfg.proposal_source == "llm" else [])
            + [f"{kind}-{m}" for m in cfg.milestones for kind in kinds])


def select_arms(cfg: ExperimentConfig, selection: str) -> list[str]:
    available = arms(cfg)
    if selection.strip() == "all":
        return available
    if selection.strip() == "learned":
        return [arm for arm in available if arm.startswith(("BOLT-", "ORPT-"))]
    selected = [arm.strip() for arm in selection.split(",")]
    if not selected or any(not arm or arm not in available for arm in selected):
        raise ValueError(f"Unknown arm in {selection!r}; choose from {available}, learned, or all")
    return list(dict.fromkeys(selected))


def run_heldout_eval(cfg: ExperimentConfig, arm: str) -> None:
    if arm not in arms(cfg):
        raise ValueError(f"Unknown arm: {arm}")
    _, heldout = task_split(cfg)
    catalog = load_catalog(cfg.catalog_path)
    checkpoint = (None if arm == "STBO" else cfg.base_checkpoint_dir if arm == "BASE"
                  else cfg.orpt_checkpoint_dir(int(arm.split("-")[1])) if arm.startswith("ORPT-")
                  else cfg.milestone_checkpoint_dir(int(arm.split("-")[1])))
    pending = [task_id for task_id in heldout
               if not (cfg.heldout_dir / arm / f"{task_id}.csv").exists()]
    initial_by_task = {}
    loaded = None
    to_sample = [task_id for task_id in pending
                 if not (cfg.heldout_dir / arm / f"{task_id}.init_plan.json").exists()]
    if to_sample and checkpoint is not None and cfg.proposal_source == "llm":
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        tokenizer, allowed = _tokenizer_and_allowed()
        loaded = _load_hf_model(checkpoint, cfg.base_checkpoint_dir)
        for index, task_id in enumerate(heldout):
            if task_id in to_sample:
                initial_by_task[task_id] = sample_initial_prompts(
                    cfg, checkpoint, catalog[task_id], tokenizer, allowed, cfg.init_size,
                    cfg.bo_seed + 100_000 + index,
                    cfg.sampling_dir / f"{arm}_{task_id}.jsonl", loaded,
                )
    loaded = None
    _release_model()
    for index, task_id in enumerate(heldout):
        if task_id in pending:
            initial = initial_by_task.get(task_id)
            run_bo(cfg, catalog[task_id], cfg.heldout_dir / arm / f"{task_id}.csv",
                   seed=cfg.bo_seed + 100_000 + index,
                   initial_ids=initial[0] if initial else None,
                   initial_sources=initial[1] if initial else None)
