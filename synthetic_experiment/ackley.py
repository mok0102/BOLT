"""Ackley benchmarks with 50 binary and optionally 3 continuous coordinates.

Wan et al. (ICML 2021), Appendix C.2, define Ackley-53 on 50 binary
coordinates and three continuous coordinates. The binary-only variant
removes the continuous coordinates and uses dimension 50. Both unshifted
variants have global minimum zero at the all-zero vector.

On the binary-only domain, cos(2*pi*x_i) is always one, so the unmodified
value depends only on the number of one bits. Multi-task variants add a
task-dependent linear term to the binary coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


ACKLEY_DIM = 50
ACKLEY_BOUNDS = ((0, 1),) * ACKLEY_DIM
ACKLEY53_DIM = 53
ACKLEY53_BOUNDS = ACKLEY_BOUNDS + ((-1.0, 1.0),) * 3
TASK_LINEAR_STRENGTH = 0.2


def _ackley_values(points: NDArray[np.float64]) -> float | NDArray[np.float64]:
    mean_square = np.mean(points**2, axis=-1)
    mean_cosine = np.mean(np.cos(2.0 * np.pi * points), axis=-1)
    values = -20.0 * np.exp(-0.2 * np.sqrt(mean_square)) - np.exp(mean_cosine) + 20.0 + np.e
    values = np.where(np.all(points == 0, axis=-1), 0.0, values)
    return float(values) if values.ndim == 0 else values


def ackley_binary(x: ArrayLike) -> float | NDArray[np.float64]:
    """Return the raw Ackley value for one or more vectors in ``{0, 1}^50``.

    Accepts shape ``(50,)`` or ``(..., 50)``. A single vector returns a float.
    Input values must be exactly binary; continuous inputs are not rounded.
    """
    points = np.asarray(x, dtype=np.float64)
    if points.ndim == 0 or points.shape[-1] != ACKLEY_DIM:
        raise ValueError(f"x must have shape (50,) or (..., 50), got {points.shape}")
    if not np.isfinite(points).all() or not np.isin(points, (0.0, 1.0)).all():
        raise ValueError("Ackley-50 coordinates must be finite binary values (0 or 1)")

    return _ackley_values(points)


def ackley_mixed(x: ArrayLike) -> float | NDArray[np.float64]:
    """Ackley-53 on ``{0,1}^50 × [-1,1]^3`` (single or batched input)."""
    points = np.asarray(x, dtype=np.float64)
    if points.ndim == 0 or points.shape[-1] != ACKLEY53_DIM:
        raise ValueError(f"x must have shape (53,) or (..., 53), got {points.shape}")
    if (not np.isfinite(points).all() or
        not np.isin(points[..., :ACKLEY_DIM], (0.0, 1.0)).all() or
        np.any(np.abs(points[..., ACKLEY_DIM:]) > 1.0)):
        raise ValueError("Ackley-53 requires 50 binary values followed by 3 values in [-1, 1]")
    return _ackley_values(points)


@dataclass(frozen=True)
class Ackley50Task:
    """Binary Ackley plus an optional task-dependent linear bit term.

    For ``task_t=t``, the raw objective is
    ``Ackley(x) + 0.2 * sum(cos(2*pi*(t+i/50))*x[i])``.
    ``task_t=None`` is the unmodified binary-only benchmark.
    """

    task_t: float | None = None
    maximize: bool = True

    def __post_init__(self) -> None:
        if self.task_t is not None and (not np.isfinite(self.task_t) or not 0 <= self.task_t <= 1):
            raise ValueError("task_t must be finite and in [0, 1]")

    @property
    def task_weights(self) -> NDArray[np.float64]:
        if self.task_t is None:
            return np.zeros(ACKLEY_DIM, dtype=np.float64)
        indices = np.arange(ACKLEY_DIM)
        return np.cos(2 * np.pi * (self.task_t + indices / ACKLEY_DIM))

    def _optimal_binary(self, dimension: int) -> tuple[NDArray[np.int8], float]:
        weights = self.task_weights
        order = np.argsort(weights)
        candidates = np.arange(ACKLEY_DIM)[None, :] < np.arange(ACKLEY_DIM + 1)[:, None]
        if dimension == ACKLEY53_DIM:
            points = np.column_stack((candidates, np.zeros((ACKLEY_DIM + 1, 3))))
            base = ackley_mixed(points)
        else:
            base = ackley_binary(candidates)
        totals = base + TASK_LINEAR_STRENGTH * np.r_[0.0, np.cumsum(weights[order])]
        count = int(np.argmin(totals))
        optimum = np.zeros(ACKLEY_DIM, dtype=np.int8)
        optimum[order[:count]] = 1
        return optimum, float(totals[count])

    @property
    def optimal_bits(self) -> NDArray[np.int8]:
        return self._optimal_binary(ACKLEY_DIM)[0]

    @property
    def optimum_value(self) -> float:
        return self._optimal_binary(ACKLEY_DIM)[1]

    @property
    def task_id(self) -> str:
        return "ackley_binary_50" if self.task_t is None else f"ackley_binary_50_t={self.task_t:.17g}"

    @property
    def bounds(self) -> tuple[tuple[int, int], ...]:
        return ACKLEY_BOUNDS

    def raw(self, x: ArrayLike) -> float | NDArray[np.float64]:
        points = np.asarray(x)
        if points.ndim == 0 or points.shape[-1] != ACKLEY_DIM:
            raise ValueError(f"x must have shape (50,) or (..., 50), got {points.shape}")
        if not np.isfinite(points).all() or not np.isin(points, (0, 1)).all():
            raise ValueError("Ackley-50 coordinates must be finite binary values (0 or 1)")
        return ackley_binary(points) + TASK_LINEAR_STRENGTH * np.sum(
            points * self.task_weights, axis=-1
        )

    def __call__(self, x: ArrayLike) -> float | NDArray[np.float64]:
        values = self.raw(x)
        return -values if self.maximize else values


def sample_ackley50_tasks(
    num_tasks: int, *, seed: int | None = None, maximize: bool = True
) -> list[Ackley50Task]:
    """Draw reproducible task contexts, analogous to ``sample_branin_tasks``."""
    if num_tasks < 0:
        raise ValueError("num_tasks must be nonnegative")
    rng = np.random.default_rng(seed)
    return [Ackley50Task(task_t=float(t), maximize=maximize)
            for t in rng.uniform(0.0, 1.0, num_tasks)]


@dataclass(frozen=True)
class Ackley53Task(Ackley50Task):
    """Mixed Ackley-53 with the same optional additive binary task term."""

    @property
    def optimal_bits(self) -> NDArray[np.int8]:
        return self._optimal_binary(ACKLEY53_DIM)[0]

    @property
    def optimum_value(self) -> float:
        return self._optimal_binary(ACKLEY53_DIM)[1]

    @property
    def task_id(self) -> str:
        return "ackley_mixed_53" if self.task_t is None else f"ackley_mixed_53_t={self.task_t:.17g}"

    @property
    def bounds(self) -> tuple[tuple[float, float], ...]:
        return ACKLEY53_BOUNDS

    def raw(self, x: ArrayLike) -> float | NDArray[np.float64]:
        points = np.asarray(x, dtype=np.float64)
        if points.ndim == 0 or points.shape[-1] != ACKLEY53_DIM:
            raise ValueError(f"x must have shape (53,) or (..., 53), got {points.shape}")
        if (not np.isfinite(points).all() or
            not np.isin(points[..., :ACKLEY_DIM], (0.0, 1.0)).all() or
            np.any(np.abs(points[..., ACKLEY_DIM:]) > 1.0)):
            raise ValueError("Ackley-53 requires 50 binary values followed by 3 values in [-1, 1]")
        return ackley_mixed(points) + TASK_LINEAR_STRENGTH * np.sum(
            points[..., :ACKLEY_DIM] * self.task_weights, axis=-1
        )


def sample_ackley53_tasks(
    num_tasks: int, *, seed: int | None = None, maximize: bool = True
) -> list[Ackley53Task]:
    """Draw reproducible mixed Ackley task contexts."""
    if num_tasks < 0:
        raise ValueError("num_tasks must be nonnegative")
    rng = np.random.default_rng(seed)
    return [Ackley53Task(task_t=float(t), maximize=maximize)
            for t in rng.uniform(0.0, 1.0, num_tasks)]
