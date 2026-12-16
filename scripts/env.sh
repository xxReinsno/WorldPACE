#!/usr/bin/env bash
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo/packages/cosmos3/.venv/bin/activate" || return 1
export PYTHONPATH="$repo:$repo/packages/cosmos3"
export WORLDPACE_HOME="${WORLDPACE_HOME:-$repo/workspace}"
export WAN_VAE_PATH="$WORLDPACE_HOME/models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"
export COSMOS3_TEXT_TOKENIZER="$WORLDPACE_HOME/models/Cosmos3-Nano"
export COSMOS3_BASE_DCP="$WORLDPACE_HOME/checkpoints/cosmos3/Cosmos3-Nano"
export TORCH_HOME="$WORLDPACE_HOME/cache/torch"
export COSMOS3_BATCH_SIZE="${COSMOS3_BATCH_SIZE:-4}"
