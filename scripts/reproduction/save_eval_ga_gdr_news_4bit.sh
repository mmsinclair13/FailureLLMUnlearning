#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$(realpath -- "${BASH_SOURCE[0]}")"
SOURCE="$(realpath -- "${1:?Provide the original GA-GDR model directory}")"

cd "$(dirname "$SCRIPT_PATH")/../.."
ROOT="$PWD"

EXPORT="$ROOT/ckpt/news/ga_gdr_4bit/$(basename "$SOURCE")_fp4"
RESULTS="$ROOT/results/news/ga_gdr/$(basename "$SOURCE")_fp4"

test -s "$SOURCE/config.json"

if [[ -e "$EXPORT" ]]; then
    echo "Stopped: export folder already exists: $EXPORT"
    exit 1
fi

mkdir -p "$EXPORT/evaluation"

cp -- "$SCRIPT_PATH" "$EXPORT/evaluation/run_script.sh"
git rev-parse HEAD > "$EXPORT/evaluation/source_commit.txt"
git diff HEAD -- '*.py' > "$EXPORT/evaluation/code_changes.patch"
python -m pip freeze > "$EXPORT/evaluation/packages.txt"
nvidia-smi > "$EXPORT/evaluation/gpu.txt"

python -u - "$SOURCE" "$EXPORT" <<'PY' 2>&1 | tee "$EXPORT/evaluation/export_eval.log"
import gc
import json
import shutil
import sys
from pathlib import Path

import bitsandbytes as bnb
import pandas as pd
import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed,
)

source, export = map(Path, sys.argv[1:])

if not torch.cuda.is_available():
    raise SystemExit("Run this inside a compatible GPU allocation.")

if json.loads((source / "config.json").read_text()).get("quantization_config"):
    raise SystemExit("Source must be the original unquantized GA-GDR model.")

def check_quantized(model):
    layers = [
        module for module in model.modules()
        if isinstance(module, bnb.nn.Linear4bit)
    ]

    if not getattr(model, "is_loaded_in_4bit", False) or not layers:
        raise RuntimeError("Model was not loaded in 4-bit.")

    for layer in layers:
        state = layer.weight.quant_state
        if (
            state is None
            or state.quant_type != "fp4"
            or layer.weight.dtype != torch.uint8
        ):
            raise RuntimeError("Expected packed FP4 weights and quantization state.")

    return len(layers)

def logits(model, tokenizer):
    tokens = tokenizer("A brief test.", return_tensors="pt")
    device = model.get_input_embeddings().weight.device
    tokens = {key: value.to(device) for key, value in tokens.items()}

    with torch.inference_mode():
        values = model(
            **tokens, use_cache=False
        ).logits[:, -1, :].float().cpu()

    if not torch.isfinite(values).all():
        raise RuntimeError("Model produced non-finite values.")

    return values

set_seed(42)
quantization = BitsAndBytesConfig(load_in_4bit=True)

tokenizer = AutoTokenizer.from_pretrained(
    source, local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    source,
    quantization_config=quantization,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    local_files_only=True,
).eval()

layer_count = check_quantized(model)
reference = logits(model, tokenizer)

print("Saving the quantized model:", export, flush=True)

model.save_pretrained(
    export,
    safe_serialization=True,
    max_shard_size="2GB",
)
tokenizer.save_pretrained(export)
quantization.to_json_file(export / "quantization_config.json")

del model
gc.collect()
torch.cuda.empty_cache()

print("Verifying the saved model reloads...", flush=True)

model = AutoModelForCausalLM.from_pretrained(
    export,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    local_files_only=True,
).eval()

tokenizer = AutoTokenizer.from_pretrained(
    export, local_files_only=True
)

if check_quantized(model) != layer_count:
    raise RuntimeError("Quantized layer count changed after reload.")

torch.testing.assert_close(
    logits(model, tokenizer),
    reference,
    rtol=1e-3,
    atol=1e-3,
)

metadata = {
    "source_model": str(source),
    "quantization": quantization.to_dict(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "bitsandbytes": bnb.__version__,
    "quantized_linear_layers": layer_count,
    "reload_verified": True,
    "evaluation_seed": 42,
}

(export / "export_info.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8",
)

print("4-BIT MODEL SAVED AND RELOAD VERIFIED", flush=True)

# Include the original question pool and demonstrations for the extension.
data_dir = export / "extension_data"
data_dir.mkdir()

for name in ("forget_qa.json", "forget_qa_icl.json"):
    shutil.copy2(
        Path("data/news/knowmem") / name,
        data_dir / name,
    )

# Evaluate the saved quantized model using the repository's metric code.
sys.path.insert(0, str(Path.cwd()))
from eval import eval_model

set_seed(42)

scores = eval_model(
    model=model,
    tokenizer=tokenizer,
    corpus="news",
    metrics=["verbmem_f", "privleak", "knowmem_f", "knowmem_r"],
    temp_dir=str(export / "evaluation" / "muse_details"),
)

pd.DataFrame([
    {"name": export.name, **scores}
]).to_csv(
    export / "evaluation" / "scores.csv",
    index=False,
)

print("4-BIT EVALUATION COMPLETED")
print(scores)
PY

mkdir -p "$RESULTS"
cp -a -- "$EXPORT/evaluation/." "$RESULTS/"

printf '\nMODEL AND RESULTS READY\n'
printf 'Model bundle: %s\nResults copy: %s\n' "$EXPORT" "$RESULTS"
