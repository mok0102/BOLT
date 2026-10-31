"""Definitions for single-object Stable Diffusion optimization tasks."""

import json
from pathlib import Path


OBJECTS_PATH = Path(__file__).resolve().parent / "data" / "multitask_objects.json"


def load_object_tasks():
    data = json.loads(OBJECTS_PATH.read_text())
    if data["prompt_format"]["optimized_token_count"] != 4 or data["prompt_format"]["fixed_text"]:
        raise ValueError("Object tasks require exactly four optimized tokens and no fixed text")
    tasks = {task["task_id"]: task for task in data["tasks"]}
    if len(tasks) != len(data["tasks"]):
        raise ValueError("Duplicate object task IDs")
    classes = (OBJECTS_PATH.parent / "imagenet_classes.txt").read_text().splitlines()
    for task in tasks.values():
        index = task["imagenet_class_index"]
        if not 0 <= index < len(classes) or classes[index] != task["imagenet_class"]:
            raise ValueError(f"Invalid ImageNet class mapping for {task['task_id']}")
    return tasks


OBJECT_TASKS = load_object_tasks()
