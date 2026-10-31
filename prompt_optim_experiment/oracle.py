"""ResNet18 reward from JoCo's Stable Diffusion objective."""

from __future__ import annotations


import numpy as np

from .token_space import allowed_token_ids


class DiffusionOracle:
    def __init__(self, task_id: str, *, noise_seed: int, fixed_noise: bool,
                 full_vocabulary: bool = False, whole_word_tokens: bool = False):
        import torch

        if full_vocabulary and whole_word_tokens:
            raise ValueError("full_vocabulary and whole_word_tokens are mutually exclusive")
        if not torch.cuda.is_available():
            raise RuntimeError("DiffusionOracle requires a CUDA GPU")
        from prompt_optim_experiment.joco.tasks.stable_diffusion_tasks.object_objective import GenerateObject

        self.objective = GenerateObject(task_id=task_id, discrete_prompt=True,
                                        fixed_diffusion_noise=fixed_noise,
                                        diffusion_noise_seed=noise_seed,
                                        whole_word_tokens=whole_word_tokens)
        self.tokenizer = self.objective.tokenizer
        self.allowed_ids = (np.asarray(self.objective.all_token_idxs, dtype=np.int64)
                            if full_vocabulary or whole_word_tokens
                            else allowed_token_ids(self.tokenizer))
        self.allowed_set = set(self.allowed_ids.tolist())
        self.token_embeddings = self.objective.word_embedder.weight.detach().float().cpu().numpy()

    def evaluate(self, ids: tuple[int, int, int, int]) -> tuple[float, list[float]]:
        import torch

        ids = tuple(map(int, ids))
        if len(ids) != 4 or not set(ids).issubset(self.allowed_set):
            raise ValueError("Oracle input must be four allowed CLIP token IDs")
        device = self.objective.torch_device
        with torch.no_grad():
            token_tensor = torch.tensor([ids], device=device)
            x = self.objective.word_embedder(token_tensor).reshape(1, -1)
            y = self.objective.x_to_y(x)
            score = self.objective.y_to_score(y)
        image_scores = self.objective.oracle_image_scores[-1]
        return float(score), list(map(float, image_scores))
