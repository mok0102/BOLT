"""Launch torchtune with its compatible torchao isolated from Diffusers."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from .config import ExperimentConfig


def run_tune(cmd: list, cwd: Path, cfg: ExperimentConfig) -> None:
    overlay = cfg.bolt_root / ".cache" / "torchao_tune_011"
    if not (overlay / "torchao" / "__init__.py").exists():
        raise FileNotFoundError(
            f"Missing isolated torchao 0.11 for torchtune: {overlay}. "
            "Install torchao==0.11.0 into this directory without dependencies."
        )
    env = {**os.environ, "PAGER": "cat", "MANPAGER": "cat", "GIT_PAGER": "cat"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(overlay), env.get("PYTHONPATH"))))
    if cfg.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cfg.cuda_visible_devices
    print(f"+ ({cwd}) {' '.join(map(str, cmd))} [torchao 0.11 isolated]", flush=True)
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True, env=env, stdin=subprocess.DEVNULL)
