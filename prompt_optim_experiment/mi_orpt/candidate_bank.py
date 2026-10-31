"""Eligible, round-trip-safe prompts from a completed task trajectory."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..token_space import decode_prompt, format_token_list, parse_prompt


def build_eligible_bank(path: Path, tokenizer, allowed,
                        output_format: str = "words") -> list[dict]:
    bank = []
    seen = set()
    allowed_set = set(allowed.tolist()) if not isinstance(allowed, set) else allowed
    for row in pd.read_csv(path).itertuples():
        ids = tuple(map(int, json.loads(row.train_x)))
        if ids in seen:
            continue
        if output_format == "token_list":
            if not set(ids).issubset(allowed_set):
                continue
            prompt = format_token_list(tokenizer, ids)
        else:
            prompt = decode_prompt(tokenizer, ids)
            if parse_prompt(tokenizer, prompt, allowed) != ids:
                continue
        seen.add(ids)
        bank.append({"ids": ids, "prompt": prompt, "score": float(row.train_y)})
    return bank
