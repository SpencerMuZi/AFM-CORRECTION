#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -x "$HOME/miniforge3/envs/afm-exp1/bin/python" ]]; then
  afm_python="$HOME/miniforge3/envs/afm-exp1/bin/python"
else
  afm_python="$(command -v python)"
fi
mode="${1:-dry-run}"
if (($#)); then shift; fi
variants=(driftnet_matched gated_control gated_fixed10 gated_dynamic gated_overlap gated_context
          gated_attention gated_dualscale gated_dynamic_context gated_dynamic_overlap gated_identity gated_joint)
families=(periodic_grating aperiodic_grating isolated_lines hole_array steps_mesa fractal curved_lines particles)
common=(--config-dir configs/drift_v5 --gpus 0 1 --jobs-per-gpu 3
        --variants "${variants[@]}" --seeds 20261104 20261105 20261106
        --evaluation-splits test_id test_drift_ood test_zero --evaluation-families "${families[@]}"
        --output runs/drift_v5)
case "$mode" in
  dry-run) exec "$afm_python" run_ablations.py "${common[@]}" --dry-run "$@" ;;
  prepare) exec "$afm_python" prepare_drift_v5.py "$@" ;;
  smoke)
    "$afm_python" prepare_drift_v5.py
    exec "$afm_python" check_gpu_load.py --config-dir configs/drift_v5 --protocol joint --min-free-mib 16384 \
      --variants "${variants[@]}" --steps 30 "$@" ;;
  run)
    "$afm_python" prepare_drift_v5.py
    "$afm_python" - <<'PY'
from check_gpu_load import gpu_snapshot, check_gpu_admission
state = gpu_snapshot()
check_gpu_admission(state, ['0', '1'], min_free_mib=16384)
for gpu in state:
    if gpu['gpu'] in ('0', '1'):
        print(f"GPU {gpu['gpu']}: {gpu['total_mib'] - gpu['used_mib']} MiB free; shared training allowed", flush=True)
PY
    "$afm_python" -u run_ablations.py "${common[@]}" "$@"
    "$afm_python" evaluate_v5_references.py --device cuda
    exec "$afm_python" summarize_drift_v5.py ;;
  references) exec "$afm_python" evaluate_v5_references.py "$@" ;;
  summary) exec "$afm_python" summarize_drift_v5.py "$@" ;;
  *) echo "Usage: bash run_drift_v5.sh {dry-run|prepare|smoke|run|references|summary} [options]" >&2; exit 2 ;;
esac
