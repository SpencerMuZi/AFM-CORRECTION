#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
python_bin="${AFM_PYTHON:-/home/lichongkai/miniforge3/envs/icme2027/bin/python}"
exec "$python_bin" -u -m main_experiments.v7.launch "$@"
