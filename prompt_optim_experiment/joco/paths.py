from pathlib import Path

# Resolve benchmark data independently of the caller's working directory.
PATH_TO_IMAGENET_DATA = str(Path(__file__).resolve().parent / "tasks" / "stable_diffusion_tasks" / "data")

# https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
PATH_TO_STABLE_DIFFUSION_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"

# https://huggingface.co/openai/clip-vit-large-patch14
PATH_TO_CLIP_TOKENIZER = "openai/clip-vit-large-patch14"

# https://huggingface.co/facebook/opt-125m
PATH_TO_OPT_EMBEDDING_MODEL = "facebook/opt-125m"

# https://huggingface.co/martin-ha/toxic-comment-model
PATH_TO_TOXIC_COMMENT_MODEL = "martin-ha/toxic-comment-model"

# https://huggingface.co/j-hartmann/emotion-english-distilroberta-base
PATH_TO_EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"

# https://huggingface.co/gpt2
PATH_TO_GPT2 = "gpt2"

# https://huggingface.co/tiiuae/falcon-rw-1b
PATH_TO_FALCON_MODEL = "tiiuae/falcon-rw-1b"
