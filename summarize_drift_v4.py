"""Summarize development selection and post-training drift tests without historical mixtures."""
import argparse
import csv
from pathlib import Path
from summarize_development import summarize as development
from summarize_ablations import summarize as evaluation


def summarize(root):
    dev=development(root)
    test=evaluation(root,baseline=None)
    lookup={(r["run"],r["split"]):r for r in test}
    rows=[]
    for r in dev:
        row={"run":r["run"],"best_step":r["best_step"],"last_validation_step":r["last_validation_step"],
             "target_steps":r["target_steps"],"selection_score":r["selection_score"],
             "val_id_mae_px":r["source_macro_dx_mae_px"],"val_probe_mae_px":r.get("drift_probe_mae_px",""),
             "val_identity_mae_px":r["identity_mae_px"]}
        for split in ("test_id","test_drift_ood","test_zero"):
            result=lookup.get((r["run"],split),{})
            for field in ("n","macro_dx_mae_px","image_rmse_nm","image_rmse_improvement_pct","dx_nonaffine_mae_px","dx_shear_error_across_scan_px"):
                row[f"{split}_{field}"]=result.get(field,"")
        rows.append(row)
    if rows:
        with (root/"selection_and_drift_comparison.csv").open('w',newline='') as fh:
            writer=csv.DictWriter(fh,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('runs/drift_v4'))
    args=parser.parse_args()
    if not args.root.is_dir():parser.error('--root must exist')
    for row in summarize(args.root):print(row)
