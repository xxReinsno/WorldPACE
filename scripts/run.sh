#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
name=${1:?Provide a run name}
[[ "$name" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
python -m paforcing3.preflight --data --require-native
folder="$WORLDPACE_HOME/results/cosmos3-paforcing/$name"
if [[ ! -f "$folder/manifest.json" ]]; then
  python -m paforcing3.pipeline prepare --name "$name"
fi
python -m paforcing3.pipeline run --launch-dir "$folder"
