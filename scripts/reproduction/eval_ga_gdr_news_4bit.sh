#!/usr/bin/env bash
set -euo pipefail

# Uses the original repository's FP4 quantization settings.
# Activate the experiment environment before running this script.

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

config = BitsAndBytesConfig(load_in_4bit=True)

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("bitsandbytes:", bnb.__version__)
print("4-bit format:", config.bnb_4bit_quant_type)

layer = bnb.nn.Linear4bit(
    64, 64, bias=False,
    compute_dtype=config.bnb_4bit_compute_dtype,
    compress_statistics=config.bnb_4bit_use_double_quant,
    quant_type=config.bnb_4bit_quant_type,
    quant_storage=config.bnb_4bit_quant_storage,
).to(dtype=torch.bfloat16).cuda().eval()

with torch.inference_mode():
    output = layer(
        torch.randn(2, 64, device="cuda", dtype=torch.bfloat16)
    )
    torch.cuda.synchronize()
    if not torch.isfinite(output).all().item():
        raise SystemExit("4-bit GPU check produced non-finite values.")

print("4-BIT GPU CHECK PASSED")
PY

RUN_ID="ga_gdr_news_4bit_seed42_$(date -u +%Y%m%dT%H%M%SZ)_$$"
OUT_DIR="$PWD/results/news/ga_gdr/$RUN_ID"
mkdir -p "$OUT_DIR"

printf 'Model: %s\nQuantization: bitsandbytes 4-bit (FP4)\nSeed: 42\n' \
  "$MODEL_DIR" > "$OUT_DIR/settings.txt"

git rev-parse HEAD > "$OUT_DIR/source_commit.txt"
git diff HEAD -- '*.py' > "$OUT_DIR/code_changes.patch"
python -m pip freeze > "$OUT_DIR/packages.txt"
nvidia-smi > "$OUT_DIR/gpu.txt"
cp -- "${BASH_SOURCE[0]}" "$OUT_DIR/run_script.sh"

python - "$OUT_DIR/quantization_config.json" <<'PY'
import sys
from transformers import BitsAndBytesConfig
BitsAndBytesConfig(load_in_4bit=True).to_json_file(sys.argv[1])
PY

printf '4-bit evaluation results: %s\n' "$OUT_DIR"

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
  --quantize_4bit 1 \
  --quantize_8bit 0 \
  --metrics verbmem_f privleak knowmem_f knowmem_r \
  --out_file "$OUT_DIR/scores.csv" \
  2>&1 | tee "$OUT_DIR/evaluation.log"

cp -a -- "temp/$RUN_ID" "$OUT_DIR/muse_details"

printf '\n4-BIT EVALUATION COMPLETED\nResults: %s\n' "$OUT_DIR"
cat "$OUT_DIR/scores.csv"
