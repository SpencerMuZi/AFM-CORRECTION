"""Surface-clustered, family-stratified bootstrap, including paired differences."""
import csv
import json
from pathlib import Path

import numpy as np


def cluster_ci(report, records, comparator=None, draws=2000, seed=20261105):
    lookup = {r["id"]: r for r in records}
    other = {r["id"]: r for r in comparator["samples"]} if comparator else None
    families = {}
    for sample in report["samples"]:
        record = lookup[sample["id"]]
        value = sample["dx_mae_px"]
        value -= (other[sample["id"]]["dx_mae_px"] if other is not None else sample["no_correction_dx_mae_px"])
        families.setdefault(sample["family"], {}).setdefault(record["surface_id"], []).append(value)
    arrays = [np.array([np.mean(v) for v in surfaces.values()]) for surfaces in families.values()]
    rng = np.random.default_rng(seed)
    boot = np.mean([rng.choice(a, size=(draws, len(a)), replace=True).mean(1) for a in arrays], axis=0)
    return dict(metric="macro dx MAE difference, model minus comparator; negative favors model",
                comparator="supplied model" if comparator else "no correction",
                estimate_px=float(np.mean([a.mean() for a in arrays])),
                ci95_px=[float(v) for v in np.quantile(boot, [.025, .975])], draws=draws,
                method="resample independent surfaces WITHIN family; keep paired drift variants together",
                limitation="conditional on this trained seed; excludes training-seed uncertainty")


def write_samples(path, samples):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)


def small_model_comparisons(report, records, split, root):
    result = {}
    root = Path(root)
    candidates = list((root / "runs/generalization_v2").glob("*/evaluation/all_metrics.json"))
    candidates += list((root / "runs/eval_context_multishape").glob("all_metrics.json"))
    for path in candidates:
        document = json.loads(path.read_text())
        other = document.get("splits", document).get(split)
        if other is None or "samples" not in other:
            continue
        if {r["id"] for r in other["samples"]} != {r["id"] for r in report["samples"]}:
            continue
        key = path.parents[1].name if path.parent.name == "evaluation" else "round1"
        result[key] = dict(path=str(path), checkpoint_step=document.get("step"),
                           **cluster_ci(report, records, comparator=other))
    return result
