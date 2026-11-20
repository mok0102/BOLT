"""Zero-shot LLAMBO-style candidate generation and in-context EI ranking."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from .branin import BraninTask
from .quadratic import QuadraticTask
from .ackley import Ackley53Task
from .config import ExperimentConfig
from .prompts import parse_point, point_text, task_context
from .steps import _load_hf_model, _uniform_points, baseline_initial_points, write_trajectory

_NUMBER = re.compile(r'(?<![\d.])-?\d+(?:\.\d+)?')


def _ei(mu: float, sigma: float, best: float, xi: float) -> float:
    margin = mu - best - xi
    if sigma <= 1e-9:
        return max(margin, 0.0)
    z = margin / sigma
    return margin * 0.5 * (1 + math.erf(z / math.sqrt(2))) + sigma * math.exp(-0.5 * z*z) / math.sqrt(2 * math.pi)


def _history(x: np.ndarray, y: np.ndarray, limit: int, objective: str = "branin") -> tuple[str, float]:
    recent_x, recent_y = x[-limit:], y[-limit:]
    lo, hi = float(recent_y.min()), float(recent_y.max())
    normalized = np.full(len(recent_y), 50.0) if hi - lo < 1e-9 else 100 * (recent_y - lo) / (hi - lo)
    text = '\n'.join(f'{point_text(point, objective)} -> {int(round(score))}' for point, score in zip(recent_x, normalized))
    return text, float(normalized.max()) / 100


def _generate(model, tokenizer, device, system: str, user: str, n: int, max_tokens: int) -> tuple[list[str], int]:
    import torch
    prompt = tokenizer.apply_chat_template([{'role': 'system', 'content': system},
                                            {'role': 'user', 'content': user}], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors='pt').to(device)
    input_length = inputs.input_ids.shape[1]
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=True, temperature=0.7, top_p=0.95,
                                num_return_sequences=n, max_new_tokens=max_tokens,
                                pad_token_id=tokenizer.pad_token_id)
    texts = tokenizer.batch_decode(output[:, input_length:], skip_special_tokens=True)
    return texts, input_length


def run_llambo_bo(cfg: ExperimentConfig, task_t: float, destination: Path, *, seed: int) -> Path:
    if destination.exists():
        return destination
    model, tokenizer, device = _load_hf_model(cfg.base_checkpoint_dir, cfg.base_checkpoint_dir)
    import torch
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x = baseline_initial_points(cfg, rng)
    task = (Ackley53Task(task_t) if cfg.objective == "ackley53" else
            QuadraticTask(task_t) if cfg.objective == "quadratic" else BraninTask(task_t))
    y = np.asarray(task(x), dtype=float)
    partial = destination.with_suffix('.partial.csv')
    write_trajectory(partial, task_t, x, y)
    input_tokens = 0
    rounds = 0
    fallback_count = 0
    reason = 'oracle_budget_reached'
    while len(x) - cfg.init_size < cfg.oracle_budget:
        if input_tokens >= cfg.llambo_max_input_tokens:
            reason = 'token_budget_exhausted'
            break
        if rounds >= 2 * cfg.oracle_budget:
            reason = 'max_rounds_reached'
            break
        rounds += 1
        history, best = _history(x, y, cfg.llambo_context_length, cfg.objective)
        context = task_context(task_t, cfg.objective).split('\n')[0]
        user = f'{context}\nPrevious points and normalized scores (0-100):\n{history}'
        candidates = []
        counts = ((None, (cfg.llambo_candidates + 1)//2),
                  (min(100, round(100 + 100*cfg.llambo_alpha)), cfg.llambo_candidates//2))
        for target, count in counts:
            if count == 0:
                continue
            name = 'Ackley-53' if cfg.objective == 'ackley53' else 'quadratic' if cfg.objective == 'quadratic' else 'Branin'
            instruction = (f'Propose a new {name} point expected to beat the best shown.' if target is None else
                           f'Propose a new {name} point expected to achieve normalized score {target}.')
            if cfg.objective == 'ackley53':
                system = ('You optimize a 53-dimensional Ackley task with 50 binary coordinates '
                          'and 3 continuous coordinates in [-1,1]. ' + instruction +
                          ' Return only one JSON array of 50 integers (0 or 1) followed by 3 real numbers.')
            elif cfg.objective == 'quadratic':
                system = ('You optimize a three-dimensional quadratic function whose coefficients depend on task_t. '
                          'Each coordinate must be in [-10,10]. ' + instruction + ' Return only [x1, x2, x3].')
            else:
                system = ('You optimize a two-dimensional Branin function. x1 must be in [-5,10], '
                          'x2 in [0,15]. ' + instruction + ' Return only [x1, x2].')
            texts, cost = _generate(model, tokenizer, device, system, user, count,
                                    192 if cfg.objective == 'ackley53' else
                                    48 if cfg.objective == 'quadratic' else 32)
            input_tokens += cost
            candidates.extend(point for text in texts if (point := parse_point(text, cfg.objective)) is not None)
        if not candidates:
            if cfg.objective != 'ackley53':
                continue
            point = _uniform_points(rng, 1, cfg.objective)[0]
            fallback_count += 1
            x = np.vstack([x, point])
            y = np.append(y, task(point))
            write_trajectory(partial, task_t, x, y)
            continue
        ranked = []
        for point in candidates:
            system = (f'Predict the normalized {"Ackley-53" if cfg.objective == "ackley53" else "quadratic" if cfg.objective == "quadratic" else "Branin"} score (0-100) for the candidate from the '
                      'observed points. Return only one number between 0 and 100.')
            texts, cost = _generate(model, tokenizer, device, system,
                                    f'{user}\nCandidate: {point_text(point, cfg.objective)}\nPredicted score:',
                                    cfg.llambo_mc_samples, 8)
            input_tokens += cost
            predictions = []
            for text in texts:
                match = _NUMBER.search(text)
                if match:
                    predictions.append(max(0.0, min(100.0, float(match.group()))) / 100)
            if predictions:
                ranked.append((_ei(float(np.mean(predictions)), float(np.std(predictions)), best,
                                   cfg.llambo_alpha), point))
        if not ranked:
            if cfg.objective != 'ackley53':
                continue
            point = _uniform_points(rng, 1, cfg.objective)[0]
            fallback_count += 1
        else:
            point = max(ranked, key=lambda pair: pair[0])[1]
        x = np.vstack([x, point])
        y = np.append(y, task(point))
        write_trajectory(partial, task_t, x, y)
    result = write_trajectory(destination, task_t, x, y)
    partial.unlink(missing_ok=True)
    destination.with_suffix('.meta.json').write_text(json.dumps({'oracle_calls': len(x) - cfg.init_size,
        'input_tokens': input_tokens, 'fallback_count': fallback_count,
        'terminated_reason': reason}, indent=2))
    return result
