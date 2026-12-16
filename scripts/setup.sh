#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
pin=7cfaf7854b2114eda5deb36250a7e8f00c64d69e
fw=packages/cosmos3
if [[ ! -d "$fw/.git" ]]; then
  git clone --no-checkout https://github.com/NVIDIA/cosmos-framework.git "$fw"
  git -C "$fw" checkout --detach "$pin"
fi
[[ "$(git -C "$fw" rev-parse HEAD)" == "$pin" ]] || { echo "Unexpected framework revision"; exit 1; }
uv sync --python 3.13 --directory "$fw" --frozen --all-extras --group cu130-train
uv pip install --python "$fw/.venv/bin/python" h5py 'av>=18,<19' lpips pytest
