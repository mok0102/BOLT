"""OptFormer baseline for mol (paper's LLM-as-optimizer comparison), ported from
peptide_experiment/optformer.py and optformer_optimization.py (read-only references,
never imported): fine-tune the same Qwen base on history-conditioned windows sampled
from the BOLT trajectories [0, milestone), then at held-out time repeatedly prompt
the checkpoint with the running trial history and let it propose the next molecules.
No GP / BoTorch surrogate at all. Produces the same train_x,train_y CSV contract as
mol_run_bo (init rows first, then every scored proposal), so eval_bo's metric applies
unchanged.

Mol-specific choices (each forced by the mol pipeline, not an optional tweak):
- history lines and proposals are SELFIES (the model's contract everywhere in mol);
  a proposal is accepted only if mol_prompt.parse_candidate_selfies parses it and it
  vocab-checks/decodes to a valid canonical SMILES (mol_sampling.
  selfies_to_canonical_smiles_vocab_checked). Unparseable/invalid proposals cannot be
  scored and are dropped, not counted.
- oracle budget counts SUCCESSFULLY scored proposals (non-NaN oracle outputs), the
  same semantics as mol_run_bo's objective.num_calls (init excluded). A step cap
  (cfg.oracle_budget_step_cap or 20x the naive step count, like mol_run_bo) guards a
  model that mostly emits invalid output; hitting it is printed, never hidden.
- the prompt is history-only (see make_optformer_train_data_csv.py's docstring).

oracle / generate_fn / model_provider are injectable so the loop can be tested without
the real (shared, sqlite-cached) oracle or a GPU.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from ..config import BOLT_ROOT, MolExperimentConfig
from ..steps import _run, cleanup_intermediate_epochs, distributed_finetune_launch, materialize_hf_checkpoint

FINE_TUNING_DIR = "fine-tuning/mol"
_FT_MOL = str(BOLT_ROOT / FINE_TUNING_DIR)
if _FT_MOL not in sys.path:
    sys.path.insert(0, _FT_MOL)

from generate_optformer_ft_data import system_prompt  # noqa: E402
from make_optformer_train_data_csv import serialize_window  # noqa: E402
from make_train_data_csv import smiles_to_selfies_vocab_checked  # noqa: E402

MAX_NEW_TOKENS = 512  # SELFIES, same budget as BOLT/ORPT sampling (mol_experiment/steps.py)
TOP_P = 0.95


def optformer_dir(cfg: MolExperimentConfig) -> Path:
    return cfg.run_dir / "optformer"


def optformer_checkpoint_dir(cfg: MolExperimentConfig, milestone: int) -> Path:
    return cfg.checkpoints_dir / f"OptFormer-{milestone}"


def bin_edges_path(cfg: MolExperimentConfig, milestone: int) -> Path:
    return optformer_dir(cfg) / f"score_bin_edges_{milestone}.json"


def _require_optformer_cfg(cfg: MolExperimentConfig) -> None:
    if cfg.optformer_context_length is None or cfg.optformer_windows_per_task is None:
        raise ValueError(
            "optformer_context_length and optformer_windows_per_task must be set explicitly in the config "
            f"(got {cfg.optformer_context_length}, {cfg.optformer_windows_per_task}). Measured: one history line "
            "is ~124 tokens, so context_length=100 means ~12k-token examples (~20x a BOLT SFT example) -- "
            "a compute/quality decision, deliberately not defaulted."
        )


def train_optformer(cfg: MolExperimentConfig, milestone: int) -> Path:
    """OptFormer-<milestone>: windows from the same cumulative trajectories [0, milestone)
    BOLT-<milestone>'s SFT uses, then one torchtune SFT run (cfg.optformer_torchtune_config,
    cfg.optformer_epochs). Same launch/materialize pattern as trajectory_chain.train_milestone."""
    _require_optformer_cfg(cfg)
    ckpt_dir = optformer_checkpoint_dir(cfg, milestone)
    if (ckpt_dir / "model.safetensors.index.json").exists():
        print(f"[optformer milestone {milestone}] checkpoint already exists at {ckpt_dir}, skipping")
        return ckpt_dir

    fine_tuning_dir = cfg.bolt_root / FINE_TUNING_DIR
    out_dir = optformer_dir(cfg)
    train_csv = out_dir / f"train_data_{milestone}.csv"
    train_jsonl = out_dir / f"train_data_{milestone}.jsonl"
    input_csvs = [cfg.trajectories_csv_dir / f"task_{i:04d}.csv" for i in range(milestone)]

    # Idempotent data build: the builder costs ~5 s per task (m=900: ~75 min single-threaded), so
    # a pre-built (train_csv, bin edges) pair -- e.g. built for all milestones in parallel
    # before the sequential SFTs -- is reused instead of rebuilt. A complete build is the
    # CSV + bin edges (the CSV is written last); the jsonl is regenerated only if missing.
    build_done = train_csv.exists() and bin_edges_path(cfg, milestone).exists()
    if build_done:
        print(f"[optformer milestone {milestone}] reusing existing {train_csv} + bin edges")
    if not build_done:
        _run(
            [
                sys.executable, "make_optformer_train_data_csv.py",
                "--input-csv", *input_csvs,
                "--task-index", *[str(i) for i in range(milestone)],
                "--output-csv", train_csv,
                "--bin-edges-output", bin_edges_path(cfg, milestone),
                "--tau-mol", cfg.tau_mol,
                "--num-bins", cfg.optformer_num_score_bins,
                "--context-length", cfg.optformer_context_length,
                "--windows-per-task", cfg.optformer_windows_per_task,
                "--seed", 42,
            ],
            cwd=fine_tuning_dir,
            cfg=cfg,
        )
    if not train_jsonl.exists():
        _run(
            [
                sys.executable, "generate_optformer_ft_data.py",
                "--data-path", train_csv, "--save-path", train_jsonl,
                "--num-bins", cfg.optformer_num_score_bins,
            ],
            cwd=fine_tuning_dir,
            cfg=cfg,
        )
    torchrun_flags, extra_overrides, launch_cfg = distributed_finetune_launch(
        cfg, cfg.optformer_torchtune_config, fine_tuning_dir
    )
    nproc_per_node = len(cfg.mi_parallel_gpus) if cfg.mi_parallel_gpus else 1
    _run(
        [
            "tune", "run", "--nnodes", "1", "--nproc_per_node", str(nproc_per_node), *torchrun_flags,
            cfg.torchtune_recipe,
            "--config", f"torchtune_config/{cfg.optformer_torchtune_config}",
            f"output_dir={ckpt_dir}",
            f"dataset.data_files={train_jsonl}",
            f"tokenizer.path={cfg.base_checkpoint_dir}/vocab.json",
            f"tokenizer.merges_file={cfg.base_checkpoint_dir}/merges.txt",
            f"checkpointer.checkpoint_dir={cfg.base_checkpoint_dir}",
            f"epochs={cfg.optformer_epochs}",
            "seed=42",
            f"metric_logger.log_dir={cfg.tensorboard_dir / f'OptFormer-{milestone}'}",
            *extra_overrides,
        ],
        cwd=fine_tuning_dir,
        cfg=launch_cfg,
    )
    materialize_hf_checkpoint(ckpt_dir, cfg.optformer_epochs - 1, cfg.base_checkpoint_dir)
    if not (ckpt_dir / "model.safetensors.index.json").exists():
        raise RuntimeError(f"Expected OptFormer milestone {milestone} checkpoint at {ckpt_dir}, but it wasn't produced")
    cleanup_intermediate_epochs(ckpt_dir, cfg.optformer_epochs - 1)
    return ckpt_dir


# -- held-out inference ----------------------------------------------------------------

def build_prompt(tokenizer, history_selfies: list[tuple[str, float]], edges: list[float], num_bins: int,
                 context_length: int) -> str:
    """Prompt for one proposal round: the last `context_length` trials, serialized with the SAME
    serialize_window the training windows used (and the same frozen bin edges)."""
    messages = [
        {"role": "system", "content": system_prompt(num_bins)},
        {"role": "user", "content": serialize_window(history_selfies[-context_length:], edges).strip() or "(no trials yet)"},
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{messages[0]['content']}\n\nUser: {messages[1]['content']}\nAssistant:"


def generate_candidates(model, tokenizer, device: str, prompt: str, n: int, temperature: float) -> list[str]:
    """Raw completions (unparsed). Chunked like mol_sampling.generate_for_task."""
    import torch

    from mol_sampling import GENERATE_CHUNK_SIZE, clean_generation

    encoded = {k: v.to(device) for k, v in tokenizer(prompt, return_tensors="pt").items()}
    input_length = encoded["input_ids"].shape[-1]
    answers: list[str] = []
    for start in range(0, n, GENERATE_CHUNK_SIZE):
        chunk = min(GENERATE_CHUNK_SIZE, n - start)
        with torch.inference_mode():
            generated = model.generate(
                **encoded, do_sample=True, temperature=temperature, top_p=TOP_P, max_new_tokens=MAX_NEW_TOKENS,
                num_return_sequences=chunk, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        answers.extend(clean_generation(tokenizer.decode(seq[input_length:], skip_special_tokens=True)) for seq in generated)
        del generated
        # 50 sequences x ~2.3k-token prompts: prefill activations and the allocator cache grew to
        # 50-90 GB per eval process (measured 2026-10-09), so a few shards sharing a GPU caused
        # a stream of CUDA OOMs. Releasing the cache after each round keeps the idle footprint small.
        torch.cuda.empty_cache()
    return answers


def run_optformer_bo(
    cfg: MolExperimentConfig,
    task_idx: int,
    work_dir: Path,
    run_id: str,
    milestone: int,
    checkpoint_path: Path,
    init_path: Path,
    scores_path: Path,
    *,
    model_provider=None,
    oracle=None,
    generate_fn=None,
) -> Path:
    """model_provider: zero-arg callable returning (model, tokenizer, device), memoized by the
    caller across tasks (see eval_bo); None loads checkpoint_path here. generate_fn(prompt, n) ->
    list[str] of raw completions overrides the real LLM call (tests). oracle: object with
    query_oracle(smiles_list, input_kind="smiles") -> list[float]; None builds the real
    EnsembleMolOracle for the task."""
    from mol_init_candidates import filter_vocab_safe
    from mol_prompt import parse_candidate_selfies
    from mol_sampling import load_model_and_tokenizer, selfies_to_canonical_smiles_vocab_checked
    from mol_tasks import get_task

    work_dir.mkdir(parents=True, exist_ok=True)
    dest_csv = work_dir / f"task_{task_idx:04d}.csv"
    if dest_csv.exists():
        print(f"[{run_id} task {task_idx}] trajectory already exists at {dest_csv}, skipping")
        return dest_csv

    smiles = [line for line in init_path.read_text().splitlines() if line.strip()]
    scores = [float(line) for line in scores_path.read_text().splitlines() if line.strip()]
    mask = filter_vocab_safe(smiles)  # same defensive gate mol_run_bo applies, so the CSV layout matches
    history: list[tuple[str, float]] = [(s, y) for s, y, keep in zip(smiles, scores, mask) if keep]
    if not history:
        raise RuntimeError(f"task {task_idx}: every init molecule failed the vocab safety check")

    meta = json.loads(bin_edges_path(cfg, milestone).read_text())
    edges, num_bins = meta["edges"], meta["num_bins"]
    _require_optformer_cfg(cfg)

    if oracle is None:
        from mol_oracle import EnsembleMolOracle

        task = get_task(task_idx)
        oracle = EnsembleMolOracle(target_id=task.target_id, target_sequence=task.sequence)
    if generate_fn is None:
        model, tokenizer, device = model_provider() if model_provider is not None else load_model_and_tokenizer(checkpoint_path)
        prompt_tokenizer = tokenizer
        generate_fn = lambda prompt, n: generate_candidates(model, tokenizer, device, prompt, n, cfg.optformer_temperature)  # noqa: E731
    else:
        prompt_tokenizer = _NoTemplateTokenizer()

    selfies_cache: dict[str, str | None] = {}

    def to_selfies(s: str) -> str | None:
        if s not in selfies_cache:
            selfies_cache[s] = smiles_to_selfies_vocab_checked(s)
        return selfies_cache[s]

    step_cap = cfg.oracle_budget_step_cap or 20 * max(1, -(-cfg.oracle_budget // max(cfg.bsz, 1)))
    n_calls, step = 0, 0
    while n_calls < cfg.oracle_budget:
        if step >= step_cap:
            print(f"[{run_id} task {task_idx}] WARNING: hit step_cap={step_cap} with only {n_calls}/{cfg.oracle_budget} "
                  "scored proposals -- stopping short (the model mostly emitted invalid output). Reported, not hidden.")
            break
        step += 1
        window = [(sel, y) for s, y in history[-cfg.optformer_context_length:] if (sel := to_selfies(s)) is not None]
        prompt = build_prompt(prompt_tokenizer, window, edges, num_bins, cfg.optformer_context_length)
        n_request = min(cfg.bsz, cfg.oracle_budget - n_calls)

        candidate_smiles: list[str] = []
        for raw in generate_fn(prompt, n_request):
            parsed = parse_candidate_selfies(raw)
            canonical = selfies_to_canonical_smiles_vocab_checked(parsed) if parsed is not None else None
            if canonical is not None:
                candidate_smiles.append(canonical)
        if not candidate_smiles:
            continue
        for s, y in zip(candidate_smiles, oracle.query_oracle(candidate_smiles, input_kind="smiles")):
            if y == y:  # drop NaN (unscoreable)
                history.append((s, y))
                n_calls += 1
    print(f"[{run_id} task {task_idx}] finished: {n_calls}/{cfg.oracle_budget} scored proposals in {step} step(s)")

    with dest_csv.open("w", newline="") as f_out:
        writer = csv.writer(f_out)
        writer.writerow(["train_x", "train_y"])
        writer.writerows(history)
    return dest_csv


class _NoTemplateTokenizer:
    """Stand-in used only when generate_fn is injected (tests): no chat template, so build_prompt
    falls back to its plain-text prompt."""

    chat_template = None
