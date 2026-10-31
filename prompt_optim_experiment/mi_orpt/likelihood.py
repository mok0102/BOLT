"""Reference-policy likelihood q(prompt | target object)."""

from __future__ import annotations

from ..prompts import messages


def score_reference_sequences(model, llm_tokenizer, task: dict,
                              bank: list[dict], output_format: str = "words") -> dict[str, float]:
    import torch

    prefix_messages = messages(task, output_format=output_format)
    prefix_text = llm_tokenizer.apply_chat_template(
        prefix_messages, tokenize=False, add_generation_prompt=True)
    prefix = llm_tokenizer(prefix_text, add_special_tokens=False,
                           return_tensors="pt").input_ids.to(model.device)
    prefix_len = prefix.shape[1]
    scores = {}
    with torch.inference_mode():
        for item in bank:
            full_text = llm_tokenizer.apply_chat_template(
                messages(task, item["prompt"], output_format=output_format), tokenize=False)
            ids = llm_tokenizer(full_text, add_special_tokens=False,
                                return_tensors="pt").input_ids.to(model.device)
            if ids.shape[1] <= prefix_len or not torch.equal(ids[:, :prefix_len], prefix):
                raise ValueError("Reference chat prefix differs from assistant boundary")
            logits = model(ids).logits[:, prefix_len - 1:-1].float()
            targets = ids[:, prefix_len:]
            scores[item["prompt"]] = logits.log_softmax(-1).gather(
                -1, targets.unsqueeze(-1)).sum().item()
    return scores
