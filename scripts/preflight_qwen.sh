#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/activate_qwen.sh
AFM_QWEN_GPU="${1:-0}"
AFM_QWEN_MODE="${2:-lora}"
AFM_QWEN_STAMP="$(date +%Y%m%d_%H%M%S)_$$"
CUDA_VISIBLE_DEVICES="$AFM_QWEN_GPU" python train_qwen.py \
  --config "configs/qwen/pilot_${AFM_QWEN_MODE}_seed20261104.json" \
  --preflight --output "reports/qwen/preflight_${AFM_QWEN_MODE}_${AFM_QWEN_STAMP}"
