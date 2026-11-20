"""Three-dimensional quadratic family with linearly task-dependent coefficients.

The function form follows Perrone et al. (NeurIPS 2018), while this experiment
uses a learnable scalar task context instead of independently sampled coefficients.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


QUADRATIC_BOUNDS = ((-10.0, 10.0),) * 3


def coefficients_for_t(task_t: float) -> tuple[float, float, float]:
    t = float(task_t)
    if not np.isfinite(t) or not 0.0 <= t < 1.0:
        raise ValueError("task_t must be finite and in [0, 1)")
    # Different slopes move the minimizer -a1/a2 as t changes. All coefficients
    # remain in the paper's [0.1, 10] range for t in [0, 1).
    return 1.0 + t, 0.1 + 9.9 * t, 0.1 + 9.9 * t


@dataclass(frozen=True)
class QuadraticTask:
    task_t: float
    maximize: bool = True

    def __post_init__(self) -> None:
        coefficients_for_t(self.task_t)

    @property
    def coefficients(self) -> tuple[float, float, float]:
        return coefficients_for_t(self.task_t)

    @property
    def bounds(self):
        return QUADRATIC_BOUNDS

    @property
    def task_id(self) -> str:
        return f"quadratic_t={self.task_t:.17g}"

    @property
    def optimal_point(self) -> np.ndarray:
        a2, a1, _ = self.coefficients
        return np.full(3, np.clip(-a1 / a2, -10.0, 10.0))

    @property
    def optimum_value(self) -> float:
        return float(self.raw(self.optimal_point))

    def raw(self, x: ArrayLike):
        points = np.asarray(x, dtype=np.float64)
        if points.ndim == 0 or points.shape[-1] != 3:
            raise ValueError(f"x must have shape (3,) or (..., 3), got {points.shape}")
        a2, a1, a0 = self.coefficients
        values = 0.5 * a2 * np.sum(points**2, axis=-1) + a1 * np.sum(points, axis=-1) + a0
        return float(values) if values.ndim == 0 else values

    def __call__(self, x: ArrayLike):
        values = self.raw(x)
        return -values if self.maximize else values
