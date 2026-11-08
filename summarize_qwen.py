"""Summarize validation-only pilots or completed formal test reports."""
import argparse
import json
from pathlib import Path

import numpy as np

from afm_qwen.common import ROOT, atomic_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT / "runs/qwen")
    args = ap.parse_args()
    pilot = []
    for path in sorted((args.root / "pilot").glob("*/best/metadata.json")):
        d = json.loads(path.read_text())
        pilot.append(dict(name=path.parents[1].name, best_step=d["step"], score=d["best_score"]))
    formal = []
    for path in sorted((args.root / "formal").glob("*/evaluation/all_metrics.json")):
        d = json.loads(path.read_text())
        formal.append(dict(name=path.parents[1].name, mode=d["config"]["model"]["mode"],
                           seed=d["config"]["training"]["seed"], checkpoint_step=d["step"],
                           metrics={s: v["macro_dx_mae_px"] for s, v in d["splits"].items()},
                           budget=d["budget"], inference=d.get("inference")))
    aggregate = {}
    for mode in sorted({r["mode"] for r in formal}):
        rows = [r for r in formal if r["mode"] == mode]
        aggregate[mode] = dict(n_seeds=len(rows), metrics={
            split: dict(mean=float(np.mean(values)), seed_std=float(np.std(values, ddof=1)) if len(values)>1 else None)
            for split in ("test_id", "test_shape_ood", "test_drift_ood", "test_zero")
            if (values := [r["metrics"][split] for r in rows if split in r["metrics"]])})
    result = dict(pilot_val_only=pilot, formal=formal, aggregate=aggregate)
    atomic_json(result, args.root / "summary.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
