from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..prompts import point_text


@dataclass(frozen=True)
class EligibleCandidate:
    seq: str
    x: tuple[float, ...]
    y: float


def build_eligible_bank(path: Path, objective: str = "branin") -> list[EligibleCandidate]:
    unique = {}
    for row in pd.read_csv(path).itertuples():
        try:
            point = ast.literal_eval(row.train_x)
            x = tuple(float(value) for value in point)
            y = float(row.train_y)
        except (ValueError, TypeError, SyntaxError, IndexError):
            continue
        dimension = 53 if objective == "ackley53" else 50 if objective == "ackley50" else 3 if objective == "quadratic" else 2
        if len(point) != dimension or not all(map(math.isfinite, (*x, y))):
            continue
        if objective == "ackley50" and any(value not in (0.0, 1.0) for value in x):
            continue
        if objective == "ackley53" and (any(value not in (0.0, 1.0) for value in x[:50]) or
                                        any(abs(value) > 1.0 for value in x[50:])):
            continue
        if objective == "quadratic" and any(abs(value) > 10.0 for value in x):
            continue
        seq = point_text(x, objective)
        unique.setdefault(seq, EligibleCandidate(seq, x, y))
    return list(unique.values())


def min_bank_size_needed(m: int, num_reserved: int = 2) -> int:
    return m - 1 + num_reserved
