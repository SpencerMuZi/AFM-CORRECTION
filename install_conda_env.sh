#!/usr/bin/env bash
# Install account-wide conda and this project's training environment.
# Run in a normal server terminal: bash install_conda_env.sh
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
conda_prefix="$HOME/miniforge3"
env_prefix="$conda_prefix/envs/afm-exp1"

if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    printf 'This installer expects Linux x86_64.\n' >&2
    exit 1
fi

if [[ ! -x "$conda_prefix/bin/conda" ]]; then
    if [[ -e "$conda_prefix" ]]; then
        printf 'Existing path has no conda executable; inspect it before retrying: %s\n' "$conda_prefix" >&2
        exit 1
    fi
    installer_dir="$(mktemp -d)"
    trap 'rm -rf -- "$installer_dir"' EXIT
    miniforge_version=26.9.4-1
    installer="Miniforge3-${miniforge_version}-Linux-x86_64.sh"
    release_url="https://github.com/conda-forge/miniforge/releases/download/${miniforge_version}"
    printf 'Downloading Miniforge; destination: %s\n' "$conda_prefix"
    curl --fail --silent --show-error --location --retry 2 --connect-timeout 10 --max-time 900 \
        "$release_url/$installer" -o "$installer_dir/$installer"
    curl --fail --silent --show-error --location --retry 2 --connect-timeout 10 --max-time 60 \
        "$release_url/$installer.sha256" -o "$installer_dir/$installer.sha256"
    (cd "$installer_dir" && sha256sum --check "$installer.sha256")
    bash "$installer_dir/$installer" -b -p "$conda_prefix"
fi

conda_bin="$conda_prefix/bin/conda"
if [[ ! -x "$env_prefix/bin/python" ]]; then
    "$conda_bin" create --yes --prefix "$env_prefix" \
        --override-channels --channel conda-forge python=3.12 pip
fi
python_bin="$env_prefix/bin/python"
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Expected Python 3.12"'
"$python_bin" -m pip install --upgrade pip
"$python_bin" -m pip install 'torch>=2.4,<3' --index-url https://download.pytorch.org/whl/cu128
"$python_bin" -m pip install -r "$project_dir/requirements-data.txt"
"$python_bin" -m pip install 'tqdm>=4.66,<5'
"$python_bin" -m pip check

# Make conda available throughout this account in future Bash sessions.
"$conda_bin" config --file "$conda_prefix/.condarc" --set auto_activate false
"$conda_bin" init bash

report_dir="$project_dir/reports/conda_setup"
mkdir -p "$report_dir"
"$python_bin" -m pip freeze > "$report_dir/pip-freeze.txt"
"$conda_bin" env export --prefix "$env_prefix" > "$report_dir/environment.yml"
"$python_bin" - "$report_dir/environment_check.json" <<'PY'
import datetime
import json
from pathlib import Path
import sys
import numpy
import PIL
import torch

report = {
    "checked_at": datetime.datetime.now().astimezone().isoformat(),
    "python_executable": sys.executable,
    "python": sys.version,
    "numpy": numpy.__version__,
    "pillow": PIL.__version__,
    "torch": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    "cuda_amp_backward_passed": False,
}
try:
    if not report["cuda_available"]:
        raise RuntimeError("Dependencies installed, but CUDA is inaccessible in this terminal.")
    x = torch.randn(64, 64, device="cuda", requires_grad=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        loss = (x @ x.T).square().mean()
    loss.backward()
    torch.cuda.synchronize()
    if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(x.grad).all()):
        raise RuntimeError("CUDA/AMP check produced nonfinite values.")
    report["cuda_amp_backward_passed"] = True
except Exception as exc:
    report["error"] = str(exc)
finally:
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
if not report["cuda_amp_backward_passed"]:
    raise SystemExit(2)
PY

printf '\nInstallation and CUDA checks passed. Activate in this terminal:\n'
printf 'source "%s/etc/profile.d/conda.sh"\nconda activate afm-exp1\n' "$conda_prefix"
printf '\nStart training and evaluation:\nPYTHON="%s" bash "%s/run_training.sh"\n' "$python_bin" "$project_dir"
