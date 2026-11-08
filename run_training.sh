#!/usr/bin/env bash
# Run from a server terminal with CUDA access and installed requirements.
# PYTHON=/absolute/path/to/python bash run_training.sh
# RESUME=1 PYTHON=/absolute/path/to/python bash run_training.sh
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "$HOME/miniforge3/envs/afm-exp1/bin/python" ]]; then
        PYTHON="$HOME/miniforge3/envs/afm-exp1/bin/python"
    elif [[ -x .venv/bin/python ]]; then
        PYTHON="$PWD/.venv/bin/python"
    else
        PYTHON=python3
    fi
fi

"$PYTHON" - <<'PY'
import json
import sys
import numpy
import PIL
import torch

print(json.dumps({
    "python_executable": sys.executable,
    "python": sys.version,
    "numpy": numpy.__version__,
    "pillow": PIL.__version__,
    "torch": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
}, indent=2), flush=True)
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable: run in a terminal with GPU access and a CUDA-enabled PyTorch environment.")
print("GPU:", torch.cuda.get_device_name(0), flush=True)
# Initialize CUDA now, before creating the run directory.
torch.zeros(1, device="cuda")
PY

resume_args=()
if [[ "${RESUME:-0}" == 1 ]]; then
    resume_args=(--resume runs/context_multishape/last.pt)
fi

mkdir -p reports/server_training
log="reports/server_training/$(date +%Y%m%d_%H%M%S)_${BASHPID}.log"
exec > >(tee "$log") 2>&1
printf 'Started: %s\nPython: %s\nLog: %s\n' "$(date -Is)" "$PYTHON" "$log"
"$PYTHON" -u train.py --output runs/context_multishape "${resume_args[@]}"
"$PYTHON" -u evaluate.py --checkpoint runs/context_multishape/best.pt --output runs/eval_context_multishape
printf 'Finished: %s\nMetrics: runs/eval_context_multishape/all_metrics.json\n' "$(date -Is)"
