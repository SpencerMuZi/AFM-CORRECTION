#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
AFM_QWEN_ROOT="$PWD"
export CONDA_PKGS_DIRS="$AFM_QWEN_ROOT/.cache/conda"
export PIP_CACHE_DIR="$AFM_QWEN_ROOT/.cache/pip"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
AFM_QWEN_ENV="$AFM_QWEN_ROOT/.envs/afm-qwen"
if [ ! -d "$AFM_QWEN_ENV/conda-meta" ]; then
  conda create --prefix "$AFM_QWEN_ENV" python=3.12 pip -y
fi
conda activate "$AFM_QWEN_ENV"
AFM_QWEN_WHEELS="$AFM_QWEN_ROOT/.cache/wheelhouse"
AFM_QWEN_TORCH_WHEEL="$AFM_QWEN_WHEELS/torch-2.9.1+cu128-cp312-cp312-manylinux_2_28_x86_64.whl"
mkdir -p "$AFM_QWEN_WHEELS"
if [ -f "$AFM_QWEN_TORCH_WHEEL" ]; then
  # Reuse the verified core wheel and completed official CUDA downloads.
  shopt -s nullglob
  AFM_QWEN_CUDA_WHEELS=("$AFM_QWEN_WHEELS"/nvidia_*.whl)
  python -m pip install "$AFM_QWEN_TORCH_WHEEL" "${AFM_QWEN_CUDA_WHEELS[@]}" \
    torchvision==0.24.1 --find-links "$AFM_QWEN_WHEELS" --index-url https://download.pytorch.org/whl/cu128
else
  python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
fi
python -m pip install -r requirements-qwen.txt
python -m pip check
mkdir -p reports/qwen/environment
python -m pip freeze > reports/qwen/environment/installed.txt
export HF_HOME="$AFM_QWEN_ROOT/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
python -m unittest discover -s tests -v
python scripts/check_qwen_stack.py
printf '\nEnvironment ready: %s\n' "$AFM_QWEN_ENV"
