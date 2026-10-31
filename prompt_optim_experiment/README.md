# Discrete diffusion prompt initialization across 100 object tasks

This experiment follows the `synthetic_experiment` layout: a sequential task trajectory chain, milestone BOLT SFT checkpoints, heldout evaluation, and aggregation. From the BOLT root, the catalog is `prompt_optim_experiment/joco/tasks/stable_diffusion_tasks/data/multitask_objects.json`. The default configuration shuffles its 100 object tasks with seed 42, uses 80 for training and 20 for heldout, and saves the exact split in `runs/<experiment_id>/task_split.json`.

The LLM sees the target ImageNet object and proposes an initial prompt containing exactly **four CLIP word tokens**. No fixed text is appended. Candidates are represented and saved as four tokenizer IDs. Turbo BO then searches JoCo's full discrete CLIP vocabulary, including tokens the LLM would not propose. The oracle uses JoCo's SD 1.5 generator and ResNet18 reward, with three fixed latent noises per task by default. The candidate's score is the mean of the three image log rewards.

The `*whole_word.yaml` configurations restrict both Turbo and Vanilla to 32,814 round-trip-safe CLIP word tokens. They set `llm_output_format: token_list`: SFT responses, ORPT preference responses, and sampled LLM proposals are four exact CLIP vocabulary entries such as `["photo</w>", "brown</w>", "dog</w>", "grass</w>"]`. The sampler maps each entry directly to its CLIP ID without retokenizing the decoded prompt. This also preserves prompts containing CLIP fragments if `token_list` is used with a full-vocabulary run.

For ORPT candidate selection, `mi_candidate_sampling: top_and_random` draws half the candidates from the highest-scoring 5% of each task's trajectory bank and half from the remainder. The best observed prompt is always included. Backgrounds still sample without replacement according to the reference LLM likelihood `q` with temperature `mi_tau_q`; their selection does not use oracle-score rank.

`diffusion_noise_seed: 0` matches `run_joco.py --seed 0 --fixed_diffusion_noise true` for oracle noise. The Turbo option calls the bundled JoCo `GPModelDKL`, `update_model`, `generate_batch`, `TurboState`, and `discrete_candidates`, with BOLT supplying the initial pool. Its seed controls BO randomness. Because the initial pool may differ, the realized trajectory need not be identical to a separately seeded JoCo run.

Every arm uses per-task single-surrogate BO after initialization. With `bo_optimizer: turbo`, the BO update and acquisition functions are the bundled JoCo discrete Turbo path: `GPModelDKL` with predictive log likelihood, training batches of 64, ten posterior Thompson samples per acquisition, and JoCo's adaptive `TurboState`. With `bo_optimizer: vanilla`, BOLT retains its separate four-word discrete adaptation. `STBO` receives random initial prompts, `BASE` samples the unfine-tuned LLM, and `BOLT-m` samples the checkpoint trained after the first `m` training tasks. ORPT's one-step interventions use the configured BO mode and one batch of ten candidates.

## ORPT variant

`configs/objects_50train_10heldout_orpt.yaml` enables ORPT. Its matched-intervention flow follows `query_plan_experiment/mi_orpt`: after each BOLT milestone, the builder scores eligible training prompts under that BOLT reference policy, reserves intervention candidates uniformly from the eligible bank, samples shared backgrounds excluding those candidates, and tests each candidate with the same background and GP candidate seeds. Utility is the best observed score across the whole initial pool and the GP rollout. The paired utility difference alone determines the DPO preference when it passes the magnitude and standard-error thresholds; a candidate's direct score does not override that label. The default intervention includes one GP step. The DPO model starts from the corresponding BOLT checkpoint. Later training tasks use the previous ORPT checkpoint for initialization. Heldout evaluation adds `ORPT-10` through `ORPT-50` arms.

The ORPT implementation is in `mi_orpt/`: `candidate_bank.py` collects eligible prompts, `likelihood.py` scores the reference policy, `background_sampler.py` selects matched GP starting sets, `one_step_evaluator.py` runs the GP interventions, and `pair_construction.py` builds preferences. `orpt.py` coordinates these modules and launches DPO training.

Run the ORPT configuration with:

```bash
./prompt_optim_experiment/sh_orpt.sh
```

Run the corresponding Turbo + ORPT configuration with `./prompt_optim_experiment/sh_turbo_orpt.sh`. It uses its own experiment ID; results from vanilla trajectories are not reused because the candidate policy differs.

The ORPT pair builder makes additional diffusion calls. With the default 6 candidates, 3 backgrounds, and one ten-candidate GP batch, its upper bound is 27,000 extra oracle calls across all five milestones (81,000 images), before score-cache reuse. Its reference likelihoods, oracle score cache, and per-task pair diagnostics are stored in `mi_evaluations/`, so a stopped run can resume. Adjust `mi_bo_steps`, candidate count, and background count in the ORPT config to change the intervention budget.

## Run

From `BOLT`, with the Qwen checkpoint, Torchtune, Python dependencies (including gpytorch, botorch, and diffusers), Stable Diffusion weights, and a CUDA GPU available:

```bash
CONFIG=prompt_optim_experiment/configs/objects_80train_20heldout.yaml
python -m prompt_optim_experiment show_split --config "$CONFIG"
python -m prompt_optim_experiment check_oracle --config "$CONFIG" --task_id banana --prompt "yellow ripe tropical fruit"
python -m prompt_optim_experiment trajectory_chain --config "$CONFIG"
python -m prompt_optim_experiment heldout_eval --config "$CONFIG" --arm STBO
python -m prompt_optim_experiment heldout_eval --config "$CONFIG" --arm BASE
python -m prompt_optim_experiment heldout_eval --config "$CONFIG" --arm BOLT-80
python -m prompt_optim_experiment aggregate --config "$CONFIG"
```

`prompt_optim_experiment/sh.sh` runs the complete chain and all heldout arms. Set `cuda_visible_devices` and the model path in the config before running. The default budget is 100 initialization candidates plus 90 GP batches of ten candidates per task, totaling 1,000 oracle calls. One oracle call generates three images. The full 80/20 chain with all six heldout arms therefore evaluates 200,000 prompts and generates about 600,000 images, excluding ORPT interventions, training, or validation overhead.

To run independent task trajectories on separate GPUs within each milestone, set
`BO_GPUS=0,1` when launching `sh.sh`, or pass `--bo-gpus 0,1` to
`trajectory_chain`. Each GPU processes one task at a time; SFT/ORPT training
still starts after all tasks in that milestone finish and uses the config's
`cuda_visible_devices`. Worker output is saved as
`runs/<experiment_id>/trajectories/<task_id>.worker.log`. Existing completed
trajectories are skipped and partial trajectories resume. Stop an existing
trajectory-chain process before restarting with parallel workers.

## Files and reproducibility

Use `python -m prompt_optim_experiment audit_data --config prompt_optim_experiment/configs/objects_50train_10heldout_orpt.yaml` to inspect completed trajectories, usable SFT rows, unique four-token prompts in each ORPT bank, and the actual number of constructed preference pairs at every milestone. The ORPT pair cap is an upper bound: matched backgrounds and the reliability threshold can yield fewer pairs or none.

- `runs/<experiment_id>/trajectories/<task_id>.csv`: training observations and individual three-image scores.
- `runs/<experiment_id>/milestones/train_data_<m>.jsonl`: SFT examples selected by reward from training tasks only.
- `runs/<experiment_id>/checkpoints/BOLT-<m>/`: milestone model.
- `runs/<experiment_id>/heldout/<arm>/<task_id>.csv`: matched heldout trajectories.
- `runs/<experiment_id>/aggregate/heldout_per_task.csv`, `summary.csv`, and `heldout_best.png`: best-so-far results with standard errors across heldout tasks.
- `*.init_plan.json` and `*.partial.csv`: exact initial candidates and resumable progress. Raw LLM generations, validation failures, and random fallbacks are saved under `sampling/`.

Training and heldout tasks are disjoint. The same heldout task uses the same diffusion noise seed in every arm. A run directory pins the config, task split, and catalog hash; change `experiment_id` when changing any setting. The current implementation has been checked with a stub oracle, but actual CUDA image generation and Torchtune training have to be run in the GPU environment.
# torchao versions for Diffusers and torchtune

Diffusers uses the main BOLT environment's `torchao` (currently 0.17). The
SFT/DPO `tune` subprocesses use an isolated `torchao==0.11.0` copy at
`BOLT/.cache/torchao_tune_011`; this leaves the main environment unchanged.
If that cache directory is missing, prepare it with:

```bash
uv pip install --target BOLT/.cache/torchao_tune_011 \
  --python BOLT/optimization/query_plans/.venv/bin/python \
  --no-deps 'torchao==0.11.0'
```

