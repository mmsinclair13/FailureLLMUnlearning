#!/usr/bin/env bash
set -euo pipefail

# Intermediate checkpoint saving is disabled in iterative.py.
# The final model and tokenizer are saved after training.

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate py310

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT="$PWD"
PYTHON="$CONDA_PREFIX/bin/python"

RUN_ID="news_ga_gdr_$(date -u +%Y%m%dT%H%M%SZ)"
TARGET="$HOME/.cache/huggingface/hub/models--muse-bench--MUSE-news_target/snapshots/a2f39769e9a0b98ec1cdd12f65e9962502208935"
MODEL_OUT="${MODEL_OUT:-$ROOT/ckpt/news/ga_gdr/$RUN_ID}"
RESULT_OUT="$ROOT/results/news/ga_gdr/$RUN_ID"

mkdir -p "$MODEL_OUT" "$RESULT_OUT"

printf 'Final model: %s\nTraining log: %s/training.log\n' \
    "$MODEL_OUT" "$RESULT_OUT"

cd "$ROOT/baselines"

"$PYTHON" -u -c '
import runpy
from transformers import set_seed
set_seed(42)
runpy.run_path("unlearn.py", run_name="__main__")
' \
    --algo ga_gdr \
    --model_dir "$TARGET" \
    --tokenizer_dir meta-llama/Llama-2-7b-hf \
    --data_file "$ROOT/data/news/raw/forget.txt" \
    --retain_data_file "$ROOT/data/news/raw/retain1.txt" \
    --out_dir "$MODEL_OUT" \
    --max_len 2048 \
    --epochs 10 \
    --lr 1e-5 \
    --alpha 1 \
    --per_device_batch_size 2 \
    2>&1 | tee "$RESULT_OUT/training.log"

printf 'TRAINING COMPLETED\nFinal model: %s\n' "$MODEL_OUT"
