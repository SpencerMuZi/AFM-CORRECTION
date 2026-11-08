#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -x "$HOME/miniforge3/envs/afm-exp1/bin/python" ]]; then
  afm_python="$HOME/miniforge3/envs/afm-exp1/bin/python"
elif command -v python >/dev/null 2>&1; then
  afm_python="$(command -v python)"
else
  echo "Activate the afm-exp1 environment first." >&2; exit 1
fi
mode="${1:-run}"
if (($#)); then shift; fi
variants=(baseline row_ncc hybrid_row gated_hybrid overlap_ncc radius16
          dense_lags pyramid local_head affine_head ncc_affine_head shear_loss)
families=(periodic_grating aperiodic_grating isolated_lines hole_array steps_mesa fractal curved_lines particles)
common=(--config-dir configs/drift_v4 --gpus 0 1 --jobs-per-gpu 3 --variants "${variants[@]}"
        --evaluation-splits test_id test_drift_ood test_zero --evaluation-families "${families[@]}"
        --output runs/drift_v4)
case "$mode" in
  dry-run)
    exec "$afm_python" run_ablations.py "${common[@]}" --dry-run "$@" ;;
  prepare)
    exec "$afm_python" prepare_drift_probes.py "$@" ;;
  smoke)
    "$afm_python" prepare_drift_probes.py
    exec "$afm_python" check_gpu_load.py --config-dir configs/drift_v4 --protocol drift \
      --variants "${variants[@]}" --steps 30 "$@" ;;
  run)
    "$afm_python" prepare_drift_probes.py
    exec "$afm_python" -u run_ablations.py "${common[@]}" "$@" ;;
  summary)
    exec "$afm_python" summarize_drift_v4.py "$@" ;;
  *)
    echo "Usage: bash run_drift_v4.sh {dry-run|prepare|smoke|run|summary} [extra CLI options]" >&2; exit 2 ;;
esac
