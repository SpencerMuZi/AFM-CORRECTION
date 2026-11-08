# Source this file from bash: source scripts/activate_qwen.sh
AFM_QWEN_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate "$AFM_QWEN_PROJECT/.envs/afm-qwen"
export HF_HOME="$AFM_QWEN_PROJECT/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
