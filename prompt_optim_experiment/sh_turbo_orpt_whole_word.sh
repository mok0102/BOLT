#!/usr/bin/env bash
set -euo pipefail

"$(dirname "${BASH_SOURCE[0]}")/sh.sh" \
  prompt_optim_experiment/configs/objects_20train_5heldout_turbo_orpt_whole_word_smoke.yaml
