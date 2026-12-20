#!/bin/bash
set -eu
dest="$(cd "$(dirname "$0")" && pwd)"
cd "$dest/../../packages/energy-expert"
export PYTHONPATH="$PWD" PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
models=(SeasonalNaive AutoRidge)
for k in 2 3; do
  python "$dest/seeded.py" dataset/PVOD/station00.csv \
    --models "${models[@]}" --h 96 --step 96 --context 672 \
    --season-length 96 --num-samples 3 --top-k "$k" --output "$dest/run$k"
  models+=(AutoRandomForest)
done
python "$dest/export.py"
