# Source from bash; reuse the verified package environment, not a Qwen model.
AFM_DINO_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$AFM_DINO_PROJECT/scripts/activate_qwen.sh"
