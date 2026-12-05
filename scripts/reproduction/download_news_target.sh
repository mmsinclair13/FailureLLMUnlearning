#!/usr/bin/env bash
set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate py310

python - <<'PY'
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="muse-bench/MUSE-news_target",
    revision="a2f39769e9a0b98ec1cdd12f65e9962502208935",
)

print("TARGET MODEL DOWNLOAD COMPLETE")
print("Saved at:", path)
PY
