"""Collect validation-selected checkpoints only; never access test metrics."""
import argparse
import csv
import json
from pathlib import Path


def summarize(root):
    rows=[]
    for run in sorted(root.iterdir()):
        paths=sorted(run.glob("validation_step_*.json")) if run.is_dir() else []
        if not paths:
            continue
        reports=[(p,json.loads(p.read_text())) for p in paths]
        path,best=min(reports,key=lambda item:item[1]["selection_score"])
        cfg=json.loads((run/"training_config.json").read_text())
        row={"run":run.name,"best_step":int(path.stem.rsplit("_",1)[1]),
             "last_validation_step":int(paths[-1].stem.rsplit("_",1)[1]),
             "target_steps":cfg["steps"],"validation_count":len(paths),
             "selection_score":best["selection_score"],
             "source_macro_dx_mae_px":best["macro_dx_mae_px"],
             "train_family_mae_px":best.get("development_train_macro_dx_mae_px",""),
             "holdout_family_mae_px":best.get("development_holdout_macro_dx_mae_px",""),
             "identity_mae_px":best.get("identity_macro_dx_mae_px",""),
             "holdout_families":"|".join(best.get("development_holdout_families",[])),
             "worst_family_mae_px":max(v["dx_mae_px"] for v in best["by_family"].values())}
        if "drift_probe" in best:
            row["drift_probe_mae_px"]=best["drift_probe"]["macro_dx_mae_px"]
            for kind,metrics in best["drift_probe"].get("by_drift_kind",{}).items():
                row[f"mae_{kind}"]=metrics["mean_dx_mae_px"]
        for family,metrics in sorted(best["by_family"].items()):
            row[f"mae_{family}"]=metrics["dx_mae_px"]
            row[f"identity_{family}"]=best.get("identity_by_family_dx_mae_px",{}).get(family,"")
        rows.append(row)
    if rows:
        fields=list(dict.fromkeys(key for row in rows for key in row))
        with (root/"development_comparison.csv").open("w",newline="") as fh:
            writer=csv.DictWriter(fh,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    if not args.root.is_dir():
        parser.error("--root must exist")
    for row in summarize(args.root):
        print(json.dumps(row,ensure_ascii=False))
