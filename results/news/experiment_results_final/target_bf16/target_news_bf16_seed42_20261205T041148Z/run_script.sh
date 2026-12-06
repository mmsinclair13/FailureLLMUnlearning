#!/usr/bin/env bash
set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate py310

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT="$PWD"
PYTHON="$CONDA_PREFIX/bin/python"

RUN_ID="target_news_bf16_seed42_$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_DIR="$HOME/.cache/huggingface/hub/models--muse-bench--MUSE-news_target/snapshots/a2f39769e9a0b98ec1cdd12f65e9962502208935"
OUT_DIR="$ROOT/results/news/target/$RUN_ID"

test -s "$MODEL_DIR/config.json"
test -s "$MODEL_DIR/model.safetensors.index.json"

mkdir -p "$ROOT/results/news/target"
mkdir "$OUT_DIR"

cp -- "$0" "$OUT_DIR/run_script.sh"
git rev-parse HEAD > "$OUT_DIR/source_commit.txt"
git diff HEAD -- eval.py metrics > "$OUT_DIR/code_changes.patch"
"$PYTHON" -m pip freeze > "$OUT_DIR/packages.txt"
nvidia-smi > "$OUT_DIR/gpu.txt"

printf 'Evaluation output: %s\n' "$OUT_DIR"

"$PYTHON" -u -c '
import runpy
from transformers import set_seed
set_seed(42)
runpy.run_path("eval.py", run_name="__main__")
' \
    --model_dirs "$MODEL_DIR" \
    --names "$RUN_ID" \
    --tokenizer_dir meta-llama/Llama-2-7b-hf \
    --corpus news \
    --quantize_4bit 0 \
    --quantize_8bit 0 \
    --metrics verbmem_f privleak knowmem_f knowmem_r \
    --out_file "$OUT_DIR/scores.csv" \
    2>&1 | tee "$OUT_DIR/evaluation.log"

cp -a "$ROOT/temp/$RUN_ID" "$OUT_DIR/muse_details"

printf '\nBF16 EVALUATION COMPLETED\n'
cat "$OUT_DIR/scores.csv"
