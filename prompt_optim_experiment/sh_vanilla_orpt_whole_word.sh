#!/usr/bin/env bash
set -euo pipefail

"$(dirname "${BASH_SOURCE[0]}")/sh.sh" \
  prompt_optim_experiment/configs/objects_50train_10heldout_vanilla_orpt_whole_word.yaml
