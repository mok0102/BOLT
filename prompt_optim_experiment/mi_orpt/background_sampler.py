"""Matched backgrounds sampled under the BOLT reference policy."""

from __future__ import annotations

import numpy as np

from ..config import ExperimentConfig


def sample_backgrounds(cfg: ExperimentConfig, bank: list[dict], candidates: list[dict],
                       q: dict[str, float], rng: np.random.Generator) -> list[list[dict]]:
    reserved = {item["ids"] for item in candidates}
    pool = [item for item in bank if item["ids"] not in reserved]
    if len(pool) < cfg.init_size - 1:
        raise ValueError("Not enough distinct bank points for an ORPT background")
    logits = np.asarray([q[item["prompt"]] for item in pool]) / cfg.mi_tau_q
    weights = np.exp(np.clip(logits - logits.max(), -700, 0))
    weights /= weights.sum()
    return [[pool[int(i)] for i in rng.choice(len(pool), cfg.init_size - 1,
                                               replace=False, p=weights)]
            for _ in range(cfg.mi_num_backgrounds)]
