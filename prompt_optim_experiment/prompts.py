"""Training and sampling prompts for task-conditioned four-token initialization."""

from __future__ import annotations


SYSTEM_PROMPT = (
    "You propose an initial prompt for Stable Diffusion image generation. "
    "Output exactly four space-separated English words and nothing else. "
    "Each word must be one CLIP tokenizer token. There is no fixed suffix."
)
TOKEN_LIST_SYSTEM_PROMPT = (
    "You propose four exact CLIP vocabulary tokens for Stable Diffusion image generation. "
    "Output only a JSON array of four token strings, for example "
    '["photo</w>", "brown</w>", "dog</w>", "grass</w>"]. '
    "Preserve the CLIP token spelling and </w> suffix exactly."
)


def messages(task: dict, prompt: str | None = None,
             output_format: str = "words") -> list[dict[str, str]]:
    if output_format not in {"words", "token_list"}:
        raise ValueError(f"Unknown LLM output format: {output_format}")
    rows = [
        {"role": "system", "content": TOKEN_LIST_SYSTEM_PROMPT if output_format == "token_list" else SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Target object: {task['imagenet_class']} (ImageNet class {task['imagenet_class_index']}). "
            + ("Propose four CLIP tokens likely to generate this object."
               if output_format == "token_list" else "Propose a four-word prompt likely to generate this object.")
        )},
    ]
    if prompt is not None:
        rows.append({"role": "assistant", "content": prompt})
    return rows
