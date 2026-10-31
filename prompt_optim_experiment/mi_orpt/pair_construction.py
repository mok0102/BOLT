"""Build task-conditioned DPO preferences from paired GP interventions."""

from __future__ import annotations

import json
import math

import numpy as np

from ..config import ExperimentConfig
from ..oracle import DiffusionOracle
from .background_sampler import sample_backgrounds
from .one_step_evaluator import rollout_utility


def paired_difference_stats(values: list[float]) -> tuple[float, float]:
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, float("inf")
    return mean, float(np.std(values, ddof=1) / math.sqrt(len(values)))


def select_candidates(cfg: ExperimentConfig, bank: list[dict], rng: np.random.Generator) -> list[dict]:
    count = cfg.mi_max_candidates_per_task
    if cfg.mi_candidate_sampling == "uniform":
        return [bank[int(i)] for i in rng.choice(len(bank), count, replace=False)]

    n_top = max(1, min(count - 1, int(round(count * cfg.mi_top_candidates_fraction))))
    ranked = sorted(range(len(bank)), key=lambda i: (-bank[i]["score"], i))
    top_pool_size = max(n_top, int(np.ceil(len(bank) * cfg.mi_top_pool_fraction)))
    top_pool_size = min(top_pool_size, len(bank) - (count - n_top))
    top_pool, rest_pool = ranked[:top_pool_size], ranked[top_pool_size:]
    # Always include the incumbent best; draw the other top candidates and
    # lower-ranked candidates without replacement.
    top_indices = [top_pool[0]]
    if n_top > 1:
        top_indices.extend(map(int, rng.choice(top_pool[1:], n_top - 1, replace=False)))
    rest_indices = list(map(int, rng.choice(rest_pool, count - n_top, replace=False)))
    return [bank[i] for i in rng.permutation(top_indices + rest_indices)]


def construct_pairs_for_task(cfg: ExperimentConfig, task: dict, task_index: int,
                             milestone: int, bank: list[dict], q: dict[str, float]) -> list[dict]:
    if len(bank) < cfg.init_size - 1 + cfg.mi_max_candidates_per_task:
        raise ValueError(f"Bank too small for ORPT: {task['task_id']}")
    root = cfg.mi_evaluations_dir / f"milestone_{milestone}" / task["task_id"]
    root.mkdir(parents=True, exist_ok=True)
    diagnostics = root / "pairs.json"
    if diagnostics.exists():
        return json.loads(diagnostics.read_text())
    rng = np.random.default_rng(cfg.mi_seed + 10_000 * milestone + task_index)
    candidates = select_candidates(cfg, bank, rng)
    backgrounds = sample_backgrounds(cfg, bank, candidates, q, rng)
    seeds = [int(rng.integers(2**31 - 1)) for _ in backgrounds]
    cache_path = root / "oracle_score_cache.json"
    cache = {item["ids"]: item["score"] for item in bank}
    if cache_path.exists():
        cache.update({tuple(json.loads(key)): float(value)
                      for key, value in json.loads(cache_path.read_text()).items()})
    oracle = DiffusionOracle(task["task_id"], noise_seed=cfg.diffusion_noise_seed,
                             fixed_noise=cfg.fixed_diffusion_noise,
                             full_vocabulary=cfg.bo_optimizer == "turbo" and not cfg.whole_word_tokens,
                             whole_word_tokens=cfg.whole_word_tokens)
    utilities = [
        [rollout_utility(cfg, background, candidate, oracle, cache, cache_path, seed)
         for background, seed in zip(backgrounds, seeds)]
        for candidate in candidates
    ]
    pairs = []
    for newer in range(len(candidates)):
        for older in range(newer):
            delta, se = paired_difference_stats([a - b for a, b in zip(utilities[newer], utilities[older])])
            if abs(delta) <= cfg.mi_delta or abs(delta) / (se + 1e-12) < cfg.mi_z_min:
                continue
            good, bad = (candidates[newer], candidates[older]) if delta > 0 else (candidates[older], candidates[newer])
            pairs.append({"task_id": task["task_id"], "chosen_sequence": good["prompt"],
                          "rejected_sequence": bad["prompt"],
                          "chosen_ids": list(good["ids"]), "rejected_ids": list(bad["ids"]),
                          "chosen_score": good["score"], "rejected_score": bad["score"],
                          "delta": delta, "se": se, "mi_bo_steps": cfg.mi_bo_steps})
    pairs.sort(key=lambda item: abs(item["delta"]) / (item["se"] + 1e-12), reverse=True)
    pairs = pairs[:cfg.mi_target_pairs_per_task]
    diagnostics.write_text(json.dumps(pairs, indent=2))
    return pairs
