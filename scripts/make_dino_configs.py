"""Five matched DINO transfer controls, three seeds, independent run namespace."""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.make_generalization_configs import make_config as geometry_config

VARIANTS = ("numeric", "random_frozen", "frozen", "random_finetune", "finetune")
SEEDS = (20261104, 20261105, 20261106)
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


def make_config(variant, stage, seed):
    cfg = copy.deepcopy(geometry_config("robust", stage, seed))
    cfg["model"].update(architecture="dino_v1", mode=variant, freeze_geometry=False,
                        model_id="facebook/dinov2-small", revision=REVISION,
                        asset_dir="assets/dinov2_small", initialization_seed=seed)
    for name in ("context_bound_px", "image_height", "image_width", "rank"):
        cfg["model"].pop(name, None)
    cfg["training"]["steps"] = dict(overfit=200, pilot=1000, lomo=1000, formal=20000)[stage]
    cfg["training"].pop("adapter_lr")
    cfg["training"]["backbone_lr"] = 1e-5
    cfg["protocol"].update(variant=variant, primary_samples=cfg["training"]["steps"]*(1 if stage=="overfit" else 8),
        description="DINOv2 transfer; all variants use the same robust numeric training data, losses, primary budget and selection; no test-driven selection")
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=ROOT/"configs/dino")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    for stage in ("overfit", "pilot", "lomo", "formal"):
        for seed in SEEDS:
            for variant in VARIANTS:
                cfg = make_config(variant, stage, seed)
                path = args.output/f"{stage}_{variant}_seed{seed}.json"
                if path.exists() and json.loads(path.read_text()) != cfg:
                    raise FileExistsError(f"Refusing to replace changed config: {path}")
                path.write_text(json.dumps(cfg, indent=2)+"\n")
                count += 1
    print(f"Prepared {count} configurations: {args.output}")


if __name__ == "__main__":
    main()
