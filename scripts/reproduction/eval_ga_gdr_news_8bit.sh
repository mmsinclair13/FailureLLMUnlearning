#!/usr/bin/env bash
set -euo pipefail

# Activate the experiment environment before running this script.
# Preserve the original bitsandbytes 8-bit loader and dtype defaults.

MODEL_DIR="${1:?Provide the final GA-GDR model directory}"
MODEL_DIR="$(realpath -- "$MODEL_DIR")"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

test -s "$MODEL_DIR/config.json"
test -s "$MODEL_DIR/model.safetensors.index.json"

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("Run evaluation inside a compatible GPU allocation.")

import bitsandbytes as bnb
import transformers
from transformers import BitsAndBytesConfig

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("bitsandbytes:", bnb.__version__)

BitsAndBytesConfig(load_in_8bit=True)

with torch.inference_mode():
    layer = bnb.nn.Linear8bitLt(64, 64, has_fp16_weights=False).cuda()
    layer(torch.randn(2, 64, device="cuda", dtype=torch.float16))
    torch.cuda.synchronize()

print("8-BIT GPU CHECK PASSED")
PY

RUN_ID="ga_gdr_news_8bit_seed42_$(date -u +%Y%m%dT%H%M%SZ)_$$"
OUT_DIR="$PWD/results/news/ga_gdr/$RUN_ID"
mkdir -p "$OUT_DIR"

printf 'Model: %s\nQuantization: bitsandbytes 8-bit\nSeed: 42\n' \
  "$MODEL_DIR" > "$OUT_DIR/settings.txt"

git rev-parse HEAD > "$OUT_DIR/source_commit.txt"
git diff HEAD -- '*.py' > "$OUT_DIR/code_changes.patch"
python -m pip freeze > "$OUT_DIR/packages.txt"
nvidia-smi > "$OUT_DIR/gpu.txt"
cp -- "${BASH_SOURCE[0]}" "$OUT_DIR/run_script.sh"

python - "$OUT_DIR/quantization_config.json" <<'PY'
import sys
from transformers import BitsAndBytesConfig
BitsAndBytesConfig(load_in_8bit=True).to_json_file(sys.argv[1])
PY

printf '8-bit evaluation results: %s\n' "$OUT_DIR"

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
  --quantize_8bit 1 \
  --metrics verbmem_f privleak knowmem_f knowmem_r \
  --out_file "$OUT_DIR/scores.csv" \
  2>&1 | tee "$OUT_DIR/evaluation.log"

cp -a -- "temp/$RUN_ID" "$OUT_DIR/muse_details"

printf '\n8-BIT EVALUATION COMPLETED\nResults: %s\n' "$OUT_DIR"
cat "$OUT_DIR/scores.csv"
