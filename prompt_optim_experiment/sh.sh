#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
CONFIG=${1:-prompt_optim_experiment/configs/objects_20train_5heldout_turbo_orpt_whole_word_smoke.yaml}

# python -m prompt_optim_experiment show_split --config "$CONFIG"
# BO_ARGS=()
# if [[ -n "${BO_GPUS:-}" ]]; then
#   BO_ARGS=(--bo-gpus "$BO_GPUS")
# fi
# python -m prompt_optim_experiment trajectory_chain --config "$CONFIG" "${BO_ARGS[@]}"
python -m prompt_optim_experiment heldout_eval --config "$CONFIG" --arm "${ARMS:-learned}"
python -m prompt_optim_experiment aggregate --config "$CONFIG"
