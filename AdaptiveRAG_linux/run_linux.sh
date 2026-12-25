#!/usr/bin/env bash
# Usage:  bash run_linux.sh <limit> <run_name> [extra run.py args...]
# Results land in outputs/<run_name>/pubmedqa_adaptive_{predictions.jsonl,metrics.json}
# Example: bash run_linux.sh 10  test10
#          bash run_linux.sh 300 pubmedqa_300_v2_1
#          bash run_linux.sh 300 pubmedqa_300_medcpt --reranker_enabled true
set -euo pipefail
cd "$(dirname "$0")"

LIMIT="${1:-10}"
NAME="${2:-pubmedqa_${LIMIT}_linux}"
shift 2 || true

# Pick the GPU (override: GPU=1 bash run_linux.sh ...)
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export TOKENIZERS_PARALLELISM=false

mkdir -p logs outputs
python run.py \
  --dataset pubmedqa --limit "$LIMIT" \
  --device cuda --llm_backend vllm \
  --num_gpus 1 --tp_size 1 \
  --output_dir "outputs/$NAME" \
  "$@" 2>&1 | tee "logs/$NAME.log"
