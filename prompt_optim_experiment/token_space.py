"""A discrete four-word subset of the SD 1.5 CLIP tokenizer vocabulary."""

from __future__ import annotations

import ast
import json
import re

import numpy as np


def allowed_token_ids(tokenizer) -> np.ndarray:
    """Whole English word tokens that round-trip as one CLIP token."""
    selected = []
    for token, token_id in tokenizer.get_vocab().items():
        if not re.fullmatch(r"[a-z]{2,16}</w>", token):
            continue
        word = token[:-4]
        if tokenizer(word, add_special_tokens=False).input_ids == [token_id]:
            selected.append(token_id)
    if not selected:
        raise ValueError("No usable CLIP word tokens")
    return np.asarray(sorted(selected), dtype=np.int64)


def decode_prompt(tokenizer, ids) -> str:
    return tokenizer.decode(list(map(int, ids)), clean_up_tokenization_spaces=False).strip()


def format_token_list(tokenizer, ids) -> str:
    """Represent four exact CLIP vocabulary entries without text retokenization."""
    ids = tuple(map(int, ids))
    if len(ids) != 4:
        raise ValueError("A prompt must contain exactly four CLIP token IDs")
    return json.dumps(tokenizer.convert_ids_to_tokens(list(ids)), ensure_ascii=False)


def parse_token_list(tokenizer, text: str, allowed: np.ndarray | set[int]) -> tuple[int, int, int, int] | None:
    try:
        tokens = json.loads(text.strip())
    except (TypeError, ValueError):
        try:
            tokens = ast.literal_eval(text.strip())
        except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
            return None
    if not isinstance(tokens, list) or len(tokens) != 4 or any(not isinstance(token, str) for token in tokens):
        return None
    vocab = tokenizer.get_vocab()
    allowed_set = allowed if isinstance(allowed, set) else set(allowed.tolist())
    ids = tuple(vocab.get(token) for token in tokens)
    if any(token_id is None or token_id not in allowed_set for token_id in ids):
        return None
    return ids


def parse_prompt(tokenizer, text: str, allowed: np.ndarray | set[int]) -> tuple[int, int, int, int] | None:
    text = text.strip().splitlines()[0].strip().strip('"\'`') if text.strip() else ""
    text = re.sub(r"^(?:prompt\s*:\s*)", "", text, flags=re.IGNORECASE)
    if not re.fullmatch(r"[A-Za-z]+(?:\s+[A-Za-z]+){3}", text):
        return None
    ids = tokenizer(text.lower(), add_special_tokens=False).input_ids
    allowed_set = allowed if isinstance(allowed, set) else set(allowed.tolist())
    if len(ids) != 4 or not set(ids).issubset(allowed_set):
        return None
    return tuple(map(int, ids))


def random_prompts(rng: np.random.Generator, allowed: np.ndarray, n: int,
                   exclude: set[tuple[int, ...]] | None = None) -> list[tuple[int, int, int, int]]:
    seen = set(exclude or ())
    result = []
    while len(result) < n:
        ids = tuple(map(int, rng.choice(allowed, 4)))
        if ids not in seen:
            seen.add(ids)
            result.append(ids)
    return result
