"""Run H discrete GP steps after an intervention, caching oracle scores."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..config import ExperimentConfig
from ..gp import DeepKernelGP, JoCoTurboBO, candidate_bank
from ..oracle import DiffusionOracle


def rollout_utility(cfg: ExperimentConfig, background: list[dict], candidate: dict,
                    oracle: DiffusionOracle, cache: dict[tuple[int, ...], float],
                    cache_path: Path, seed: int) -> float:
    """Share the background and GP candidate seeds across interventions."""
    observed = np.asarray([item["ids"] for item in [*background, candidate]], dtype=np.int64)
    scores = np.asarray([item["score"] for item in [*background, candidate]], dtype=float)
    utility = float(scores.max())
    if cfg.bo_optimizer == "turbo" and cfg.mi_bo_steps:
        from prompt_optim_experiment.joco.utils.set_seed import set_seed
        set_seed(seed)
    common = dict(seed=seed, hidden_dims=cfg.dkl_hidden_dims,
                  learning_rate=cfg.dkl_learning_rate, init_epochs=cfg.dkl_init_epochs,
                  update_epochs=cfg.dkl_update_epochs, lookback=cfg.dkl_lookback)
    surrogate = ((JoCoTurboBO(oracle.objective, batch_size=cfg.bo_batch_size, **common)
                  if cfg.bo_optimizer == "turbo"
                  else DeepKernelGP(oracle.token_embeddings, **common))
                 if cfg.mi_bo_steps else None)
    for step in range(cfg.mi_bo_steps):
        surrogate.update(observed, scores, len(background) + 1, cfg.bo_batch_size)
        if cfg.bo_optimizer == "turbo":
            selected = surrogate.select_batch(observed, scores, cfg.bo_batch_size)
        else:
            rng = np.random.default_rng(seed + 1_000_003 * (step + 1))
            candidates = candidate_bank(rng, oracle.allowed_ids, observed, scores,
                                        cfg.bo_candidate_pool_size, 2.0)
            selected = surrogate.select_batch(candidates, seed + step, cfg.bo_batch_size)
        batch_scores = []
        for row in selected:
            ids = tuple(map(int, row))
            if ids not in cache:
                score, _ = oracle.evaluate(ids)
                if not math.isfinite(score):
                    raise ValueError(f"Non-finite MI oracle score for {ids}")
                cache[ids] = score
                tmp = cache_path.with_suffix(".tmp")
                tmp.write_text(json.dumps({json.dumps(key): value for key, value in cache.items()}))
                tmp.replace(cache_path)
            batch_scores.append(cache[ids])
        utility = max(utility, *batch_scores)
        observed = np.vstack([observed, selected])
        scores = np.append(scores, batch_scores)
        if cfg.bo_optimizer == "turbo":
            surrogate.update_state(batch_scores)
    return float(utility)
