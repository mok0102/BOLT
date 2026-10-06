"""CPU-thread cap for the spawned pool workers (warm_pool / warm_scoring_pool /
warm_sampling_pool / warm_task_pool).

Why (measured 2026-10-06, probe on the real one-step-BO call, 8 workers, same tasks):
with no cap every worker starts ~243 threads (torch/OpenMP/BLAS default to the core
count), so 8 workers on this 224-core machine oversubscribe it (load average 330-480)
and each one-step call burned ~187 CPU-core-seconds for ~8 s of wall time. Capping at 2
threads cut that to ~2.2 CPU-core-seconds per call and made the same 8 workers ~4.3x
faster (18 -> 78 tasks/h in pair construction); it is also why 8 GPUs ran pair
construction 2x SLOWER than 4 (17.5 vs 34 tasks/h). These workloads are tiny per-call
tensor ops plus CPU-side oracle/RDKit work, so extra intra-op threads buy nothing.

Environment variables alone are NOT enough, and an earlier version relied on them (found
the hard way, 2026-10-06): a spawned worker first re-imports the launching script as
__mp_main__, and mi_orpt/build_pairs.py (and others) import torch at module level, so
torch has already read OMP_NUM_THREADS (as unset -> one thread per core) by the time the
pool initializer runs. So limit_cpu_threads() ALSO resizes the live thread pools:
torch.set_num_threads() and threadpoolctl (numpy/scipy BLAS) for libraries that are already
loaded. The env vars still cover libraries imported afterwards. Override with the environment
variable MOL_WORKER_CPU_THREADS (exported in the launching shell; spawned workers
inherit it). Numerics are unchanged in distribution (thread count only changes
floating-point reduction order), but results are not bit-identical to uncapped runs.
"""

from __future__ import annotations

import os
import sys

DEFAULT_CPU_THREADS = 2
_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def limit_cpu_threads() -> int:
    n = int(os.environ.get("MOL_WORKER_CPU_THREADS", DEFAULT_CPU_THREADS))
    if n < 1:
        raise ValueError(f"MOL_WORKER_CPU_THREADS must be >= 1, got {n}")
    for v in _VARS:
        os.environ[v] = str(n)
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(n)
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=n)
    except ImportError:
        pass
    return n
