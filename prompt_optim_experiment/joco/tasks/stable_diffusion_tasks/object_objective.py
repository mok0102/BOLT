"""Stable Diffusion objective for an ImageNet object from multitask_objects.json."""

from prompt_optim_experiment.joco.tasks.stable_diffusion_tasks.multitask_objects import OBJECT_TASKS
from prompt_optim_experiment.joco.tasks.stable_diffusion_tasks.stable_diffusion_objective import StableDiffusionObjective


class GenerateObject(StableDiffusionObjective):
    def __init__(self, task_id, **kwargs):
        if task_id not in OBJECT_TASKS:
            raise ValueError(f"Unknown object task: {task_id}")
        self.object_task = OBJECT_TASKS[task_id]
        super().__init__(**kwargs)

    def set_task_specific_vars(self):
        self.optimal_class = self.object_task["imagenet_class"]
        self.avoid_class = None
        self.prepend_to_text = ""
        self.exact_imagenet_class = True
        self.direct_discrete_tokens = True
        # The original three tasks have class-specific exclusion CSVs; new
        # object tasks use the full tokenizer vocabulary instead.
        self.exclude_high_similarity_tokens = False
