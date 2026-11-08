"""Create fresh synthetic audit surfaces in a new directory, never in data/."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afm_exp.synthesis import make_surface, make_sample, stable_seed
from afm_qwen.common import atomic_json, sha256


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=ROOT / "data")
    ap.add_argument("--output", type=Path, default=ROOT / "audit/generalization_v3_20261106")
    ap.add_argument("--seed", type=int, default=2026110601)
    ap.add_argument("--surfaces-per-family", type=int, default=8)
    args = ap.parse_args()
    if args.surfaces_per_family < 1:
        ap.error("surfaces-per-family must be positive")
    if args.output.exists():
        raise FileExistsError("Use a NEW audit directory; existing data are immutable")
    cfg = json.loads((args.source / "generation_config.json").read_text())
    (args.output / "manifests").mkdir(parents=True)
    (args.output / "samples").mkdir()
    shutil.copyfile(args.source / "generation_config.json", args.output / "generation_config.json")
    for split in ("train", "val"):
        # Keep training provenance unchanged, including exact manifest bytes.
        shutil.copyfile(args.source / "manifests" / f"{split}.jsonl",
                        args.output / "manifests" / f"{split}.jsonl")
        (args.output / "samples" / split).symlink_to((args.source / "samples" / split).resolve(),
                                                   target_is_directory=True)
    counts = {}
    for split in ("test_id", "test_shape_ood", "test_drift_ood", "test_zero"):
        families = cfg["heldout_families"] if split == "test_shape_ood" else cfg["train_families"]
        if split == "test_zero":
            families = cfg["train_families"] + cfg["heldout_families"]
        records = []
        for family in families:
            for number in range(args.surfaces_per_family):
                surface_id = f"audit{args.seed}__{split}__{family}__{number:04d}"
                seed = stable_seed(args.seed, "prospective-audit-v1", split, family, number)
                clean, _ = make_surface(family, cfg, seed)
                for drift in range(1 if split == "test_zero" else 2):
                    sample_id = f"{surface_id}__d{drift:02d}"
                    arrays, info = make_sample(clean, cfg, stable_seed(seed, "scan", drift),
                                               mode="ood" if split == "test_drift_ood" else "id",
                                               force_zero=split == "test_zero")
                    relative = Path("samples") / split / sample_id / "sample.npz"
                    (args.output / relative).parent.mkdir(parents=True)
                    np.savez_compressed(args.output / relative, **arrays)
                    records.append(dict(id=sample_id, split=split, family=family, surface_id=surface_id,
                                        surface_seed=seed, surface_sha256=hashlib.sha256(clean.tobytes()).hexdigest(),
                                        npz=str(relative), **info))
        manifest = args.output / "manifests" / f"{split}.jsonl"
        manifest.write_text("".join(json.dumps(r) + "\n" for r in records))
        counts[split] = len(records)
    atomic_json(dict(seed=args.seed, counts=counts,
                     manifests={p.name: sha256(p) for p in (args.output / "manifests").glob("*.jsonl")},
                     purpose="Prospective audit; freeze methods/checkpoints before reading audit results",
                     limitation="New surfaces from existing synthetic families, not new real AFM acquisitions"),
                args.output / "audit_protocol.json")
    print(json.dumps(dict(output=str(args.output), counts=counts), indent=2))


if __name__ == "__main__":
    main()
