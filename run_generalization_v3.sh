#!/usr/bin/env bash
# No training runs until invoked by the user. Default protocol: source holdouts.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if command -v python >/dev/null 2>&1; then
  afm_python="$(command -v python)"
elif [[ -x "$HOME/miniforge3/envs/afm-exp1/bin/python" ]]; then
  afm_python="$HOME/miniforge3/envs/afm-exp1/bin/python"
else
  echo "Activate the afm-exp1 environment first." >&2
  exit 1
fi

mode="${1:-dev}"
if (($#)); then shift; fi
variants=(baseline aug_reference surface_only zero_only small_only balanced
          random25 random50 mixstyle25 mixstyle50 row_encoder row_ncc)
common=(--config-dir configs/generalization_v3 --gpus 0 1 --jobs-per-gpu 3
        --variants "${variants[@]}")
case "$mode" in
  dev|dry-run)
    extra=()
    if [[ "$mode" == dry-run ]]; then extra=(--dry-run); fi
    exec "$afm_python" -u run_ablations.py "${common[@]}" \
      --output runs/generalization_v3_dev \
      --holdout-families steps_mesa curved_lines --evaluation-splits val \
      "${extra[@]}" "$@"
    ;;
  full)
    exec "$afm_python" -u run_ablations.py "${common[@]}" \
      --output runs/generalization_v3_full "$@"
    ;;
  preflight)
    # Exercise random synthesis and feature statistics on the two CUDA devices.
    # --preflight performs backward only, without optimizer updates or weights.
    CUDA_VISIBLE_DEVICES=0 "$afm_python" train.py --config configs/generalization_v3/random50.json \
      --preflight --workers 0 --output reports/generalization_v3_cuda_preflight/random50 "$@" &
    first_pid=$!
    CUDA_VISIBLE_DEVICES=1 "$afm_python" train.py --config configs/generalization_v3/mixstyle50.json \
      --preflight --workers 0 --output reports/generalization_v3_cuda_preflight/mixstyle50 "$@" &
    second_pid=$!
    code=0
    wait "$first_pid" || code=1
    wait "$second_pid" || code=1
    exit "$code"
    ;;
  *)
    echo "Usage: bash run_generalization_v3.sh {dry-run|preflight|dev|full} [extra Python CLI options]" >&2
    exit 2
    ;;
esac
