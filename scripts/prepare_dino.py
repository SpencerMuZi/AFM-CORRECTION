"""Download pinned public DINOv2-S/14 weights; never alter the experiment env."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MODEL = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


def main():
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download
    target = ROOT / "assets/dinov2_small"
    target.mkdir(parents=True, exist_ok=True)
    manifest = target / "manifest.json"
    if manifest.exists():
        d = json.loads(manifest.read_text())
        assert d["model_id"] == MODEL and d["revision"] == REVISION
        for name, digest in d["files"].items():
            assert hashlib.sha256((target / name).read_bytes()).hexdigest() == digest
        print("Pinned DINO assets already verified:", target)
        return
    snapshot_download(MODEL, revision=REVISION, local_dir=target,
                      allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"])
    config = json.loads((target / "config.json").read_text())
    assert (config["hidden_size"], config["patch_size"], config["num_hidden_layers"]) == (384, 14, 12)
    d = dict(model_id=MODEL, revision=REVISION,
             files={name: hashlib.sha256((target/name).read_bytes()).hexdigest()
                    for name in ("config.json", "model.safetensors", "preprocessor_config.json")})
    manifest.write_text(json.dumps(d, indent=2)+"\n")
    print(json.dumps(d, indent=2))


if __name__ == "__main__":
    main()
