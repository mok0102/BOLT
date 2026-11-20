# Branin task family

## Parametrized quadratic tasks

Set `objective: quadratic` (see `configs/quadratic_30train_10heldout_h1.yaml`)
for the three-dimensional function from Perrone et al., NeurIPS 2018:
`f_t(x) = 0.5*a2,t*||x||^2 + a1,t*sum(x) + a0,t`.
The coefficients are `a2=1+t`, `a1=0.1+9.9t`, and `a0=0.1+9.9t`, all within
the paper's `[0.1, 10]` range. Only `task_t` is included in the model prompt;
different slopes make the optimum `-a1/a2` move with `t`. The paper instead
samples coefficients independently and optionally provides all three as context.
Numerical BO
uses the box `[-10, 10]^3`, and regret uses the exact constrained minimum.
The paper defines the objective on R^3 but does not specify a finite box in
Section 4.2. This configuration uses 30 training tasks and 10 held-out tasks
within the existing BOLT/ORPT pipeline; it is not the paper's leave-one-out
ABLR experiment.

### Quadratic baselines

`configs/quadratic_baselines_30train_10heldout.yaml` runs POGPE, OptFormer,
and LLAMBO against the same heldout tasks and BO budget as BOLT/ORPT. POGPE
and OptFormer train from the completed source trajectories in the main run.
STBO is already stored in that run. From the BOLT root, run:

```bash
bash synthetic_experiment/sh_quadratic_baselines.sh all
```

Use `train`, `eval`, or `plots` instead of `all` for one stage. The script
resumes completed checkpoints and heldout task CSVs. OptFormer requires
`tune`/torchtune in the Python environment; set `PYTHON_BIN` if needed.

## MetaBO-style Branin task family

Set `objective: metabo_branin` (see
`configs/metabo_branin_example.yaml`) to use the translated and scaled Branin
family from Volpp et al., ICLR 2020, Fig. 2. For each task identifier `t`, a
deterministic hash seeds two translations in `[-0.1, 0.1]` and two scalings in
`[0.9, 1.1]`. The transform acts on unit-box input coordinates as
`z = (u - translation) / scaling`, where `u` is the candidate's unit-box
coordinate; canonical Branin is evaluated at `z` after mapping back to its
original bounds. Thus task optima move with `t`, while the minimum value is
`5/(4*pi)` for all tasks. The hash preserves the existing scalar task context;
nearby values of `t` need not give nearby landscapes. This adds the paper's
synthetic task family to the existing BOLT/STBO pipeline. It does not implement
the paper's PPO-trained neural acquisition function.

This module defines a Branin family in which the canonical parameters
`a`, `b`, `c`, `r`, and `s` are shared by every task and only
`t ~ Uniform[0, 1)` changes between tasks.

```python
from synthetic_experiment import BraninTask, sample_branin_tasks

# A specific task context.
task = BraninTask(task_t=0.3)
score = task([0.0, 0.0])       # negative Branin: larger is better for BOLT
raw_value = task.raw([0.0, 0.0])  # conventional Branin: smaller is better

# A reproducible task set. Each object exposes task.task_t and task.task_id.
train_tasks = sample_branin_tasks(100, seed=0)
heldout_tasks = sample_branin_tasks(20, seed=1)
```

The input domain is `x1 in [-5, 10]`, `x2 in [0, 15]`, available from
`BRANIN_BOUNDS`. The evaluator accepts either one point of shape `(2,)` or a
batch of points with shape `(..., 2)`.

## Binary Ackley-50 task family

The paper's full **Ackley-53** is also available as `ackley_mixed` and
`Ackley53Task`: the first 50 coordinates are binary (`0` or `1`), and the
final three are continuous in `[-1, 1]`. The unshifted optimum is the all-zero
53-vector. For multi-task runs, `task_t` changes the binary-coordinate
landscape through the additive term below; the continuous optimum stays
`[0, 0, 0]`.
Use `objective: ackley53` and
[configs/ackley53_h1_example.yaml](configs/ackley53_h1_example.yaml) to run
the full mixed benchmark.

`ackley_binary` applies the [Ackley-53 definition from Wan et al., Appendix C.2](https://www.robots.ox.ac.uk/~mosb/public/pdf/6580/Wan%20et%20al_2021_Think%20Global%20and%20Act%20Local.pdf)
to its first 50 binary coordinates only. The three continuous coordinates are
removed, so the average in the Ackley formula uses `d=50`. Its optimum is the
all-zero vector with raw value zero. The score used by BOLT/ORPT is its negative.

For multi-task experiments, both task wrappers use the additive term
`0.2 * sum_i cos(2π(t + i/50)) * x_i` for zero-based binary coordinate `i`.
Thus `F_t(x) = F_Ackley(x) + task_term(x,t)`. This additive term is an
extension for BOLT/ORPT training; it is not part of the paper's Ackley-53.
It changes the optimum without constructing an XOR target pattern. The exact
optimum and value for each task are available as `task.optimal_bits` and
`task.optimum_value`.

```python
from synthetic_experiment import Ackley50Task, ackley_binary, sample_ackley50_tasks

task = Ackley50Task(task_t=0.3)
assert task.raw(task.optimal_bits) == task.optimum_value
train_tasks = sample_ackley50_tasks(50, seed=0)
```

Set `objective: ackley50` to run the binary BO, BOLT, ORPT, and STBO paths.
An example is [configs/ackley50_h1_example.yaml](configs/ackley50_h1_example.yaml).
Other heldout baselines still assume Branin and are rejected by the config.
From the `BOLT` directory, run the example with:

```bash
python -m synthetic_experiment trajectory_chain --config synthetic_experiment/configs/ackley50_h1_example.yaml
python -m synthetic_experiment heldout_eval --config synthetic_experiment/configs/ackley50_h1_example.yaml --arm all
python -m synthetic_experiment aggregate --config synthetic_experiment/configs/ackley50_h1_example.yaml
```

### Ackley-53 smoke and oracle count

The [Ackley-53 smoke config](configs/ackley53_smoke.yaml) uses five training
tasks and five heldout tasks on distinct, evenly spaced `t` grids within
`[0, 1)`. It currently uses LLM proposals and five training milestones. MI
backgrounds come from the lower-scoring half of each task's trajectory and
use a uniform reference distribution so pair construction can be checked
without a slow model-likelihood pass on a CPU-only host. The full experiment
config keeps the model-likelihood reference.

```bash
python -m synthetic_experiment.oracle_counts --config synthetic_experiment/configs/ackley53_smoke.yaml
python -m synthetic_experiment trajectory_chain --config synthetic_experiment/configs/ackley53_smoke.yaml
python -m synthetic_experiment heldout_eval --config synthetic_experiment/configs/ackley53_smoke.yaml --arm all
python -m synthetic_experiment aggregate --config synthetic_experiment/configs/ackley53_smoke.yaml
```

The count command also accepts the full `ackley53_h1_example.yaml`. It reports
all objective evaluations, including repeated evaluation of MI background
points, and separately reports new BO acquisitions. MI counts assume complete
candidate banks and all requested backgrounds are available; actual counts can
be lower if the pair builder skips a task.

## Heldout baselines

The 50-task inline configuration enables STBO, MTBO, POGPE, SGPE, OptFormer, and LLAMBO
alongside BOLT/ORPT. All produce the same `train_x`/`train_y` CSV format with
`init_size + oracle_budget` rows when the run completes. STBO and LLAMBO write to
`heldout/STBO` and `heldout/LLAMBO`; MTBO, POGPE, and OptFormer include the milestone
in their arm directory. `train_y` is negative Branin, so larger is better. Baselines use the same heldout task
values and seeds. STBO uses uniform initial points and the deployment GP-UCB
loop. MTBO fits one shared RBF GP to top observations pooled across completed
training tasks, then adapts its predictions to target-task observations during
BO. POGPE trains one frozen exact RBF GP per completed training task, then
combines their predictive densities by a product of experts. SGPE uses the same pretrained experts plus an RBF GP fitted to the heldout initial points; the target expert has the same total weight as the pretrained pool. OptFormer trains
a separate history-conditioned Qwen checkpoint per milestone and proposes BO
points directly. LLAMBO uses the unfine-tuned base Qwen for history-conditioned
candidate generation, in-context score predictions, and expected improvement.

From the `BOLT` directory, after the trajectory chain has produced training
trajectories, run for milestone 50:

```bash
CONFIG=synthetic_experiment/configs/synthetic_50train_20heldout_inline_example_smaller.yaml
python -m synthetic_experiment train_mtbo --config "$CONFIG" --milestone 50
python -m synthetic_experiment train_pogpe --config "$CONFIG" --milestone 50
# SGPE uses the same expert pool; train_sgpe is an equivalent command.
python -m synthetic_experiment train_optformer --config "$CONFIG" --milestone 50
python -m synthetic_experiment heldout_eval --config "$CONFIG" --arm STBO
python -m synthetic_experiment heldout_eval --config "$CONFIG" --arm MTBO-50
python -m synthetic_experiment heldout_eval --config "$CONFIG" --arm POGPE-50
python -m synthetic_experiment heldout_eval --config "$CONFIG" --arm SGPE-50
python -m synthetic_experiment heldout_eval --config "$CONFIG" --arm OptFormer-50
python -m synthetic_experiment heldout_eval --config "$CONFIG" --arm LLAMBO
python -m synthetic_experiment aggregate --config "$CONFIG"
```

Repeat MTBO, POGPE, SGPE, and OptFormer training/evaluation for each milestone to plot
their scaling curves. STBO and LLAMBO need only one evaluation each. POGPE, SGPE,
and MTBO training also start automatically on their first heldout evaluation. OptFormer
requires its training command first. LLAMBO may stop before `oracle_budget`
when its input-token or retry budget is exhausted; a sidecar `.meta.json`
records the reason. The synthetic `eval2` README shows the plotting commands.
