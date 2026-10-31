"""Model loading and training helpers used by this experiment."""

from pathlib import Path
import shutil

import yaml


FINE_TUNING_DIR = "fine-tuning/query_plans"


def cleanup_intermediate_epochs(root: Path, keep: Path) -> None:
    for path in root.glob("epoch_*"):
        if path.is_dir() and path != keep:
            shutil.rmtree(path)


def _load_hf_model(checkpoint: Path, base: Path):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, config=config, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device).eval(), tokenizer, device


def check_training_size(data: Path, recipe: Path, epochs: int) -> None:
    rows = sum(bool(line.strip()) for line in data.read_text().splitlines())
    settings = yaml.safe_load(recipe.read_text())
    batch = int(settings["batch_size"])
    accumulation = int(settings.get("gradient_accumulation_steps", 1))
    if epochs < 1 or (rows // batch) // accumulation < 1:
        raise RuntimeError(f"No optimizer steps: {rows} rows, batch={batch}, accumulation={accumulation}")
