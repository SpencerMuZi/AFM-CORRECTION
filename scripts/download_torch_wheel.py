"""Download the fixed official PyTorch wheel with verified resumable ranges."""
import json
from pathlib import Path
from urllib.parse import unquote

from download_qwen_ranges import download_verified_file

root = Path(__file__).resolve().parents[1]
source = json.loads((root / "reports/qwen/environment/torch_wheel_source.json").read_text())
name = unquote(source["url"].rsplit("/", 1)[-1])
cache = root / ".cache/torch-ranges"
download_verified_file(source["url"], source["sha256"], source["size"], name,
                       cache / source["sha256"], root / ".cache/wheelhouse" / name,
                       cache / "parts", 16, 32 * 1024**2)
