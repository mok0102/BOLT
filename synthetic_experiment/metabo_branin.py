"""Branin task family with MetaBO-style input translations and scalings.

Each scalar task_t deterministically identifies four transformation parameters.
The ranges follow Volpp et al. (ICLR 2020), Fig. 2.  This is the task family,
not an implementation of MetaBO's PPO-trained acquisition function.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .branin import BRANIN_BOUNDS


BRANIN_MINIMUM = 5.0 / (4.0 * np.pi)
_LOWS = np.array([bound[0] for bound in BRANIN_BOUNDS])
_SPANS = np.array([bound[1] - bound[0] for bound in BRANIN_BOUNDS])


def transform_for_t(task_t: float) -> tuple[np.ndarray, np.ndarray]:
    """Map t to reproducible independent uniform shifts and scales."""
    t = float(task_t)
    if not np.isfinite(t) or not 0.0 <= t < 1.0:
        raise ValueError("task_t must be finite and in [0, 1)")
    digest = hashlib.sha256(np.float64(t).tobytes()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:16], "little"))
    return rng.uniform(-0.1, 0.1, 2), rng.uniform(0.9, 1.1, 2)


@dataclass(frozen=True)
class MetaBOBraninTask:
    task_t: float
    maximize: bool = True

    def __post_init__(self) -> None:
        transform_for_t(self.task_t)

    @property
    def translation(self) -> np.ndarray:
        return transform_for_t(self.task_t)[0]

    @property
    def scaling(self) -> np.ndarray:
        return transform_for_t(self.task_t)[1]

    @property
    def bounds(self):
        return BRANIN_BOUNDS

    @property
    def task_id(self) -> str:
        return f"metabo_branin_t={self.task_t:.17g}"

    @property
    def optimum_value(self) -> float:
        return BRANIN_MINIMUM

    @property
    def optimal_points(self) -> np.ndarray:
        x1 = np.array([-np.pi, np.pi, 3.0 * np.pi])
        x2 = 5.1 / (4.0 * np.pi**2) * x1**2 - 5.0 / np.pi * x1 + 6.0
        canonical = np.column_stack((x1, x2))
        u = (canonical - _LOWS) / _SPANS
        transformed = _LOWS + _SPANS * (self.translation + self.scaling * u)
        return transformed[np.all((transformed >= _LOWS) & (transformed <= _LOWS + _SPANS), axis=1)]

    def raw(self, x: ArrayLike):
        points = np.asarray(x, dtype=np.float64)
        if points.ndim == 0 or points.shape[-1] != 2:
            raise ValueError(f"x must have shape (2,) or (..., 2), got {points.shape}")
        u = (points - _LOWS) / _SPANS
        z = _LOWS + _SPANS * ((u - self.translation) / self.scaling)
        x1, x2 = z[..., 0], z[..., 1]
        values = (x2 - 5.1 / (4.0 * np.pi**2) * x1**2 + 5.0 / np.pi * x1 - 6.0)**2
        values = values + 10.0 * (1.0 - 1.0 / (8.0 * np.pi)) * np.cos(x1) + 10.0
        return float(values) if values.ndim == 0 else values

    def __call__(self, x: ArrayLike):
        values = self.raw(x)
        return -values if self.maximize else values
