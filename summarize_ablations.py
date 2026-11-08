"""Compare frozen-test diagnostics; this script never selects a checkpoint."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def percentile90(values):
    values=sorted(values)
    position=.9*(len(values)-1)
    low=int(position)
    return values[low]+(values[min(low+1,len(values)-1)]-values[low])*(position-low)


def summarize(root,baseline=None):
    paths=[(p.parent.parent.name,p) for p in sorted(root.glob("*/evaluation/all_metrics.json"))]
    if baseline and baseline.is_file():
        paths.insert(0,("original_baseline",baseline))
    rows,families,drifts=[],[],[]
    for name,path in paths:
        report=json.loads(path.read_text())
        for split,value in report["splits"].items():
            samples=value["samples"]
            errors=[r["dx_mae_px"] for r in samples]
            row={"run":name,"checkpoint_step":report["step"],"split":split,"n":len(samples),
                 "macro_dx_mae_px":value["macro_dx_mae_px"],
                 "p90_sample_dx_mae_px":percentile90(errors),
                 "failure_rate_over_2px":statistics.mean(e>2 for e in errors),
                 "worst_family_dx_mae_px":max(m["dx_mae_px"] for m in value["by_family"].values())}
            for key in ("image_rmse_nm","no_correction_dx_mae_px","no_correction_image_rmse_nm",
                        "rq_absolute_error_nm","dx_nonaffine_mae_px","dx_shear_error_across_scan_px"):
                row[key]=statistics.mean(r[key] for r in samples)
            row["image_rmse_improvement_pct"]=100*(1-row["image_rmse_nm"]/max(row["no_correction_image_rmse_nm"],1e-12))
            rows.append(row)
            for family,metrics in value["by_family"].items():
                families.append({"run":name,"split":split,"family":family,**metrics})
            for kind in sorted({s["drift_kind"] for s in samples if "drift_kind" in s}):
                group=[s for s in samples if s.get("drift_kind")==kind]
                covered=sorted({s["family"] for s in group})
                drifts.append({"run":name,"split":split,"drift_kind":kind,"n":len(group),"n_families":len(covered),
                               "mean_dx_mae_px":statistics.mean(s["dx_mae_px"] for s in group),
                               "available_family_macro_mae_px":statistics.mean(statistics.mean(s["dx_mae_px"] for s in group if s["family"]==f) for f in covered),
                               "image_rmse_nm":statistics.mean(s["image_rmse_nm"] for s in group),
                               "no_correction_image_rmse_nm":statistics.mean(s["no_correction_image_rmse_nm"] for s in group),
                               "nonaffine_mae_px":statistics.mean(s["dx_nonaffine_mae_px"] for s in group),
                               "linear_amplitude_error_px":statistics.mean(s["dx_shear_error_across_scan_px"] for s in group)})
    for filename,records in (("comparison.csv",rows),("comparison_by_family.csv",families),("comparison_by_drift.csv",drifts)):
        if records:
            with (root/filename).open("w",newline="") as fh:
                writer=csv.DictWriter(fh,fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs/generalization_v2"))
    parser.add_argument("--baseline",type=Path,default=Path("runs/eval_context_multishape/all_metrics.json"))
    args=parser.parse_args()
    if not args.root.is_dir():
        parser.error("--root must be an existing experiment directory")
    rows=summarize(args.root,args.baseline)
    for row in rows:
        print(f"{row['run']:30s} {row['split']:16s} dx={row['macro_dx_mae_px']:.3f}px "
              f"RMSE={row['image_rmse_nm']:.3f}nm improve={row['image_rmse_improvement_pct']:+.1f}%")
