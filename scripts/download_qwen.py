"""Download one pinned, public base checkpoint into the project HF cache."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from afm_qwen.common import read_config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    from huggingface_hub import snapshot_download
    cfg = read_config(args.config)["model"]
    location = snapshot_download(cfg["model_id"], revision=cfg["revision"], allow_patterns=[
        "*.json", "*.safetensors", "*.txt", "*.jinja"])
    print(location)


if __name__ == "__main__":
    main()
