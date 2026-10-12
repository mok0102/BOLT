"""Mol analogue of fine-tuning/peptides/make_optformer_train_data_csv.py (read-only
reference, never imported -- isolation contract): builds OptFormer training data
(history-conditioned windows) from BOLT mol trajectory CSVs. Each row is
(history_text, target_selfies): the window of the preceding `context_length`
feasible trials of one task, serialized as "<SELFIES> -> <score bin>" lines, and
the SELFIES of the trial actually tried next.

Differences from peptide, all forced by the mol pipeline:
- feasibility is Tanimoto-to-seed >= tau_mol (make_train_data_csv.is_similar_enough),
  not Levenshtein similarity to a reference sequence;
- trial strings are SELFIES, not raw SMILES: the LLM must emit SELFIES (the same
  contract mol_prompt.parse_candidate_selfies enforces for BOLT/ORPT), and a
  trial whose SMILES fails the SELFIES-VAE vocab check
  (make_train_data_csv.smiles_to_selfies_vocab_checked) is dropped so no
  training target is something the model could never legally emit;
- like peptide's OptFormer, the prompt is history-only (no target protein / seed
  in the prompt): the task is implicit in the history. Whether mol should
  also show the protein/seed is an open design question, not decided here.

Score binning (same as peptide): quantile cut points over the pooled feasible
scores of every task passed in, computed once, frozen, and written to
--bin-edges-output so held-out inference reuses the exact same edges.

--context-length and --windows-per-task have no defaults: see
config.py::optformer_context_length for why (~124 tokens per history line).
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import random
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from make_train_data_csv import (  # noqa: E402
    PANDAS_DEFAULT_NA_TOKENS,
    is_similar_enough,
    smiles_to_selfies_vocab_checked,
)
from mol_tasks import get_task  # noqa: E402  (make_train_data_csv puts optimization/mol on sys.path)

DEFAULT_NUM_BINS = 100
DEFAULT_TAU_MOL = 0.4


def load_feasible_trajectory(input_csv: Path, seed_smiles: str, tau_mol: float) -> list[tuple[str, float]]:
    """Feasible (selfies, score) rows from one task's trajectory CSV, in original
    chronological order, duplicates kept (a real trajectory can re-try a
    molecule, and these windows are meant to reflect a real trial history)."""
    rows: list[tuple[str, float]] = []
    with input_csv.open(newline="") as f_in:
        reader = csv.DictReader(f_in)
        missing = {"train_x", "train_y"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Expected input CSV to contain columns train_x,train_y: {input_csv}")
        for row in reader:
            smiles = (row.get("train_x") or "").strip()
            if smiles in PANDAS_DEFAULT_NA_TOKENS:
                continue
            try:
                score = float(row["train_y"])
            except ValueError:
                continue
            if not math.isfinite(score):
                continue
            if not is_similar_enough(smiles, seed_smiles, tau_mol):
                continue
            selfies_str = smiles_to_selfies_vocab_checked(smiles)
            if selfies_str is None:
                continue
            rows.append((selfies_str, score))
    return rows


def compute_score_bin_edges(scores: list[float], num_bins: int) -> list[float]:
    """num_bins-1 interior quantile cut points splitting `scores` into num_bins
    equal-frequency bins (bin_for_score() bisects against these)."""
    if len(scores) < num_bins:
        raise ValueError(f"Need at least num_bins={num_bins} pooled feasible scores, got {len(scores)}")
    sorted_scores = sorted(scores)
    n = len(sorted_scores)
    return [sorted_scores[min(n - 1, (i * n) // num_bins)] for i in range(1, num_bins)]


def bin_for_score(score: float, edges: list[float]) -> int:
    return bisect.bisect_right(edges, score)


def serialize_window(window: list[tuple[str, float]], edges: list[float]) -> str:
    return "\n".join(f"{selfies_str} -> {bin_for_score(score, edges)}" for selfies_str, score in window)


def build_windows(
    trajectories: dict[int, list[tuple[str, float]]],
    edges: list[float],
    context_length: int,
    windows_per_task: int,
    rng: random.Random,
) -> list[dict]:
    rows: list[dict] = []
    for task_label, traj in trajectories.items():
        if not traj:
            print(f"[make_optformer_train_data_csv] task {task_label}: 0 feasible trajectory rows, skipping")
            continue
        n = len(traj)
        for s in rng.sample(range(n), min(windows_per_task, n)):
            context = traj[max(0, s - context_length):s]
            rows.append({"history_text": serialize_window(context, edges), "target_selfies": traj[s][0]})
    return rows


def write_csv(rows: list[dict], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=["history_text", "target_selfies"])
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build OptFormer training windows from BOLT mol trajectory CSVs.")
    parser.add_argument("--input-csv", type=Path, nargs="+", required=True)
    parser.add_argument("--task-index", type=int, nargs="+", required=True, help="mol task_idx, one per --input-csv.")
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--bin-edges-output", type=Path, required=True)
    parser.add_argument("--tau-mol", type=float, default=DEFAULT_TAU_MOL)
    parser.add_argument("--num-bins", type=int, default=DEFAULT_NUM_BINS)
    parser.add_argument("--context-length", type=int, required=True)
    parser.add_argument("--windows-per-task", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.task_index) != len(args.input_csv):
        raise ValueError(f"Expected one --task-index per --input-csv, got {len(args.task_index)} vs {len(args.input_csv)}")
    rng = random.Random(args.seed)

    trajectories: dict[int, list[tuple[str, float]]] = {}
    pooled_scores: list[float] = []
    for task_idx, input_csv in zip(args.task_index, args.input_csv):
        traj = load_feasible_trajectory(input_csv, get_task(task_idx).seed_smiles, args.tau_mol)
        trajectories[task_idx] = traj
        pooled_scores.extend(score for _s, score in traj)
        print(f"[make_optformer_train_data_csv] task {task_idx} ({input_csv}): {len(traj)} feasible trajectory rows")

    edges = compute_score_bin_edges(pooled_scores, args.num_bins)
    args.bin_edges_output.parent.mkdir(parents=True, exist_ok=True)
    args.bin_edges_output.write_text(json.dumps({"num_bins": args.num_bins, "edges": edges}, indent=2))
    print(f"Wrote {args.bin_edges_output} ({len(edges)} edges, {args.num_bins} bins)")

    rows = build_windows(trajectories, edges, args.context_length, args.windows_per_task, rng)
    write_csv(rows, args.output_csv)
    print(f"Wrote {args.output_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
