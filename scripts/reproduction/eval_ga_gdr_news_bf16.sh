#!/usr/bin/env bash
set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate py310
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODEL_DIR="${1:?Provide the completed GA-GDR model directory}"
MODEL_DIR="$(realpath -- "$MODEL_DIR")"
test -s "$MODEL_DIR/config.json"

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("Run evaluation inside a GPU allocation.")
print("GPU:", torch.cuda.get_device_name(0))
PY

RUN_ID="ga_gdr_news_bf16_seed42_$(date -u +%Y%m%dT%H%M%SZ)_${SLURM_JOB_ID:-$$}"
OUT_DIR="$PWD/results/news/ga_gdr/$RUN_ID"
mkdir -p "$OUT_DIR"

printf 'Model: %s\nPrecision: BF16\nSeed: 42\n' \
  "$MODEL_DIR" > "$OUT_DIR/settings.txt"
git rev-parse HEAD > "$OUT_DIR/source_commit.txt"
git diff -- '*.py' > "$OUT_DIR/code_changes.patch"
python -m pip freeze > "$OUT_DIR/packages.txt"
nvidia-smi > "$OUT_DIR/gpu.txt"
cp -- "${BASH_SOURCE[0]}" "$OUT_DIR/run_script.sh"

python -u -c '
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

cp -a -- "temp/$RUN_ID" "$OUT_DIR/muse_details"

printf '\nBF16 EVALUATION COMPLETED\nResults: %s\n' "$OUT_DIR"
cat "$OUT_DIR/scores.csv"
