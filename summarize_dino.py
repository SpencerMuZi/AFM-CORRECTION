"""Summarize validation-only pilots or completed formal test reports."""
import argparse
import json
from pathlib import Path

import numpy as np

from afm_qwen.common import ROOT, atomic_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT / "runs/dino")
    ap.add_argument("--evaluation-name", default="evaluation")
    args = ap.parse_args()
    pilot = []
    for path in sorted((args.root / "pilot").glob("*/best/metadata.json")):
        d = json.loads(path.read_text())
        pilot.append(dict(name=path.parents[1].name, best_step=d["step"], score=d["best_score"]))
    formal = []
    for path in sorted((args.root / "formal").glob(f"*/{args.evaluation_name}/all_metrics.json")):
        d = json.loads(path.read_text())
        formal.append(dict(name=path.parents[1].name, mode=d["config"]["protocol"]["variant"],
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
    inner = []
    for path in sorted((args.root / "lomo").glob("*/validation_*.json")):
        d = json.loads(path.read_text())
        inner.append(dict(name=path.parent.name, step=d["optimizer_step"],
                          score=d["selection_score"],
                          inner_holdout=d.get("inner_holdout_macro_dx_mae_px"),
                          inner_seen=d.get("inner_seen_macro_dx_mae_px"),
                          identity=d.get("identity_macro_dx_mae_px"),
                          amplitude_ratio=d.get("predicted_to_gt_amplitude_ratio")))
    paired = {}
    lookup = {(r["mode"], r["seed"]):r for r in formal}
    for model, comparator in (("frozen", "random_frozen"), ("finetune", "random_finetune"),
                               ("finetune", "frozen"), ("frozen", "numeric"), ("finetune", "numeric")):
        seeds = sorted({s for m,s in lookup if m==model and (comparator,s) in lookup})
        if seeds:
            paired[model+"_minus_"+comparator] = dict(seeds=seeds, metrics={
                split:dict(mean_delta_px=float(np.mean(values)),
                           seed_std_delta_px=float(np.std(values, ddof=1)) if len(values)>1 else None,
                           per_seed_delta_px=values)
                for split in ("test_id", "test_shape_ood", "test_drift_ood", "test_zero")
                if (values := [lookup[model,s]["metrics"][split]-lookup[comparator,s]["metrics"][split]
                               for s in seeds if split in lookup[model,s]["metrics"] and split in lookup[comparator,s]["metrics"]])})
    result = dict(pilot_val_only=pilot, inner_holdout_val_only=inner, formal=formal, aggregate=aggregate,
                  paired_seed_differences=paired)
    suffix = "" if args.evaluation_name=="evaluation" else "_"+args.evaluation_name
    atomic_json(result, args.root / ("summary"+suffix+".json"))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
