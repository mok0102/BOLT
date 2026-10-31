"""Prepare milestone preference data and launch ORPT DPO fine-tuning."""

from __future__ import annotations

import json
from pathlib import Path

from .model_utils import check_training_size
from .model_utils import FINE_TUNING_DIR, _load_hf_model, cleanup_intermediate_epochs

from .config import ExperimentConfig, load_catalog, task_split
from .mi_orpt.candidate_bank import build_eligible_bank
from .mi_orpt.likelihood import score_reference_sequences
from .mi_orpt.pair_construction import construct_pairs_for_task
from .prompts import messages
from .trajectory_chain import _release_model, _tokenizer_and_allowed
from .tune_runner import run_tune


def build_orpt_pairs(cfg: ExperimentConfig, milestone: int) -> Path:
    if not cfg.build_orpt or milestone not in cfg.milestones:
        raise ValueError("ORPT is disabled or milestone is unknown")
    target = cfg.orpt_pairs_dir / f"orpt_pairs_{milestone}.jsonl"
    if target.exists() and target.stat().st_size:
        return target
    checkpoint = cfg.milestone_checkpoint_dir(milestone)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    train, _ = task_split(cfg)
    catalog = load_catalog(cfg.catalog_path)
    tokenizer, allowed = _tokenizer_and_allowed()
    banks = {task_id: build_eligible_bank(cfg.trajectories_dir / f"{task_id}.csv", tokenizer, allowed,
                                          output_format=cfg.llm_output_format)
             for task_id in train[:milestone]}
    q_paths = {task_id: cfg.mi_evaluations_dir / f"milestone_{milestone}" / task_id / "reference_likelihoods.json"
               for task_id in banks}
    missing = [task_id for task_id, path in q_paths.items() if not path.exists()]
    if missing:
        model, llm_tokenizer, _ = _load_hf_model(checkpoint, cfg.base_checkpoint_dir)
        for task_id in missing:
            q = score_reference_sequences(model, llm_tokenizer, catalog[task_id], banks[task_id],
                                          output_format=cfg.llm_output_format)
            path = q_paths[task_id]
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(q))
            tmp.replace(path)
            print(f"[ORPT reference] milestone={milestone} task={task_id} "
                  f"scored={len(q)}", flush=True)
        model = None
        llm_tokenizer = None
        _release_model()
    records = []
    for index, task_id in enumerate(train[:milestone]):
        q = json.loads(q_paths[task_id].read_text())
        records.extend(construct_pairs_for_task(
            cfg, catalog[task_id], index, milestone, banks[task_id], q))
        print(f"[ORPT pairs] milestone={milestone} task={task_id} total={len(records)}", flush=True)
    if not records:
        raise RuntimeError("No matched-intervention ORPT preference pairs were produced")
    rows = []
    for record in records:
        prefix = messages(catalog[record["task_id"]], output_format=cfg.llm_output_format)
        rows.append({"chosen": prefix + [{"role": "assistant", "content": record["chosen_sequence"]}],
                     "rejected": prefix + [{"role": "assistant", "content": record["rejected_sequence"]}]})
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tmp.replace(target)
    return target


def train_orpt_milestone(cfg: ExperimentConfig, milestone: int) -> Path:
    final = cfg.orpt_checkpoint_dir(milestone)
    if final.exists():
        return final
    pairs = build_orpt_pairs(cfg, milestone)
    source = cfg.milestone_checkpoint_dir(milestone)
    directory = cfg.bolt_root / FINE_TUNING_DIR
    recipe = directory / "torchtune_config" / cfg.orpt_torchtune_config
    check_training_size(pairs, recipe, cfg.orpt_epochs)
    output = cfg.checkpoints_dir / f"ORPT-{milestone}"
    run_tune(["tune", "run", "--nnodes", "1", "--nproc_per_node", "1", cfg.orpt_torchtune_recipe,
          "--config", f"torchtune_config/{cfg.orpt_torchtune_config}", f"output_dir={output}",
          f"dataset.data_files={pairs}", f"checkpointer.checkpoint_dir={source}",
          f"tokenizer.path={cfg.base_checkpoint_dir}/vocab.json",
          f"tokenizer.merges_file={cfg.base_checkpoint_dir}/merges.txt",
          f"epochs={cfg.orpt_epochs}", f"loss.beta={cfg.orpt_beta}",
          f"optimizer.lr={cfg.orpt_lr}", "seed=42",
          f"metric_logger.log_dir={cfg.tensorboard_dir / f'ORPT-{milestone}'}"], directory, cfg)
    if not final.exists():
        raise RuntimeError(f"DPO did not produce {final}")
    cleanup_intermediate_epochs(output, final)
    return final
