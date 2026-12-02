#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
category="${1:-${CATEGORY:-Cell_Phones_and_Accessories}}"

read -r max_rows cov_lambda default_knowledge pos2layer default_requests < <(python - "$category" <<'PY'
import json
import sys
from pathlib import Path

configs = json.loads(Path("reproduction/table1.json").read_text())
category = sys.argv[1]
if category not in configs:
    sys.exit(f"Unknown category: {category}. Choose from {', '.join(configs)}.")
spec = configs[category]
print(
    spec["max_rows"], spec["lambda"], spec["simulated_histories_per_item"],
    ",".join(map(str, spec["pos2layer"])),
    spec["request_path"],
)
PY
)

cov_lambda="${COV_LAMBDA:-$cov_lambda}"
number_knowledge="${NUMBER_KNOWLEDGE:-$default_knowledge}"
pos2layer="${POS2LAYER:-$pos2layer}"
if [[ ! "$pos2layer" =~ ^[0-5](,[0-5]){0,3}$ ]]; then
  echo "POS2LAYER must be a comma-separated list of decoder layers 0–5, in SID position order." >&2
  exit 1
fi
IFS=, read -r -a layers <<< "$pos2layer"

checkpoint="${PRETRAINED_MODEL_PATH:-data/ckpt/TIGER_${category}/genrec_default_ori.pth}"
covariance_data="${COVARIANCE_DATA_FILE:-data/Edit/${category}/edit_requests_COV.json}"
if [[ "$number_knowledge" != "$default_knowledge" ]]; then
  default_requests="data/Edit/${category}/edit_requests_cold_test_augmented_${number_knowledge}.json"
fi
edit_requests="${EDIT_REQUESTS_FILE:-$default_requests}"
output_dir="${OUTPUT_DIR:-results}"
requests_stem="$(basename "$edit_requests" .json)"
edit_name="${requests_stem%_${number_knowledge}}_layers-${pos2layer//,/-}"
delta_path="${output_dir}/${category}/deltaW_${edit_name}_${cov_lambda}_${number_knowledge}.pt"

echo "Editing ${category} with layers [${pos2layer}], lambda=${cov_lambda}, histories=${number_knowledge}"
python edit_main.py \
  --category="$category" \
  --pretrained_model_path="$checkpoint" \
  --cov_lambda="$cov_lambda" \
  --number_knowledge="$number_knowledge" \
  --pos2layer "${layers[@]}" \
  --covariance_data_file="$covariance_data" \
  --edit_requests_file="$edit_requests" \
  --edit_name="$edit_name" \
  --output_dir="$output_dir" \
  --cache_dir=data/cache/ \
  --log_dir=outputs/logs/ \
  --tensorboard_log_dir=outputs/tensorboard/ \
  --max_rows="$max_rows"

python rec_main.py \
  --category="$category" \
  --pretrained_model_path="$checkpoint" \
  --deltaW_path="$delta_path" \
  --cache_dir=data/cache/ \
  --log_dir=outputs/logs/ \
  --tensorboard_log_dir=outputs/tensorboard/ \
  --pos2layer="[$pos2layer]" \
  --max_rows="$max_rows"
