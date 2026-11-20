"""Shared serialization contract for SFT, DPO, sampling, and likelihood."""

from __future__ import annotations

import json
import re
from decimal import Decimal, ROUND_HALF_UP


SYSTEM_PROMPT = (
    "You optimize a two-dimensional Branin function. Return only one point "
    "as [x1, x2], with x1 in [-5, 10] and x2 in [0, 15]."
)
ACKLEY50_SYSTEM_PROMPT = (
    "You optimize a 50-dimensional binary Ackley task. Return exactly one "
    "JSON array of 50 integers, each 0 or 1. The task is identified by task_t."
)
ACKLEY53_SYSTEM_PROMPT = (
    "You optimize a mixed 53-dimensional Ackley task. Return exactly one JSON "
    "array: first 50 entries are integers 0 or 1, followed by 3 real numbers "
    "in [-1, 1]. The task is identified by task_t."
)
METABO_BRANIN_SYSTEM_PROMPT = (
    "You optimize a two-dimensional Branin function whose input is translated "
    "and scaled for each task_t. Return only one point as [x1, x2], with "
    "x1 in [-5, 10] and x2 in [0, 15]."
)
QUADRATIC_SYSTEM_PROMPT = (
    "You optimize a three-dimensional quadratic function whose coefficients "
    "depend on task_t. Return only one "
    "point as [x1, x2, x3], with each coordinate in [-10, 10]."
)


def format_float(value: float) -> str:
    """Format a prompt number to exactly two decimals using schoolbook rounding."""

    return str(Decimal(str(float(value))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def format_task_t(value: float) -> str:
    """Format the task context to exactly three decimal places."""

    return str(Decimal(str(float(value))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def task_context(task_t: float, objective: str = "branin") -> str:
    if objective == "quadratic":
        return f"task_t={float(task_t):.8f}\nPropose a good initial point for this task."
    return f"task_t={format_task_t(task_t)}\nPropose a good initial point for this task."


def point_text(point, objective: str = "branin") -> str:
    if objective == "ackley50":
        return json.dumps([int(v) for v in point], separators=(",", ","))
    if objective == "ackley53":
        return json.dumps([int(v) for v in point[:50]] +
                          [round(float(v), 6) for v in point[50:]], separators=(",", ","))
    if objective == "quadratic":
        return f"[{format_float(point[0])}, {format_float(point[1])}, {format_float(point[2])}]"
    return f"[{format_float(point[0])}, {format_float(point[1])}]"


def parse_point(text: str, objective: str = "branin") -> list[float] | None:
    if objective == "quadratic":
        match = re.search(r"\[\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\]", text)
        if not match:
            return None
        try:
            point = [float(match.group(i)) for i in (1, 2, 3)]
        except ValueError:
            return None
        return point if all(-10.0 <= value <= 10.0 for value in point) else None
    if objective == "ackley50":
        match = re.search(r"\[[^\[\]]*\]", text)
        if match is None:
            return None
        try:
            point = json.loads(match.group())
        except (ValueError, TypeError):
            return None
        return point if isinstance(point, list) and len(point) == 50 and all(type(v) is int and v in (0, 1) for v in point) else None
    if objective == "ackley53":
        match = re.search(r"\[[^\[\]]*\]", text)
        if match is None:
            return None
        try:
            point = json.loads(match.group())
        except (ValueError, TypeError):
            return None
        if (not isinstance(point, list) or len(point) != 53 or
            not all(type(v) is int and v in (0, 1) for v in point[:50]) or
            not all(type(v) in (int, float) and -1 <= v <= 1 for v in point[50:])):
            return None
        return point
    match = re.search(r"\[\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\]", text)
    if not match:
        # DPO checkpoints can occasionally serialize the two coordinates as
        # adjacent singleton lists, e.g. "[9.46]\n[2.57]". Treat that as the
        # same point while retaining the usual bounds validation below.
        match = re.search(
            r"\[\s*([-+0-9.eE]+)\s*\]\s*\[\s*([-+0-9.eE]+)\s*\]",
            text,
        )
    if not match:
        return None
    try:
        point = [float(match.group(1)), float(match.group(2))]
    except ValueError:
        return None
    if -5.0 <= point[0] <= 10.0 and 0.0 <= point[1] <= 15.0:
        return point
    return None


def messages(task_t: float, point=None, objective: str = "branin") -> list[dict[str, str]]:
    system = (ACKLEY50_SYSTEM_PROMPT if objective == "ackley50" else
              ACKLEY53_SYSTEM_PROMPT if objective == "ackley53" else
              QUADRATIC_SYSTEM_PROMPT if objective == "quadratic" else
              METABO_BRANIN_SYSTEM_PROMPT if objective == "metabo_branin" else SYSTEM_PROMPT)
    result = [{"role": "system", "content": system},
              {"role": "user", "content": task_context(task_t, objective)}]
    if point is not None:
        result.append({"role": "assistant", "content": point_text(point, objective)})
    return result
