"""Evaluate a trusted checkpoint on frozen ID/OOD/zero-drift splits."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from afm_exp.dataset import FixedDataset
from afm_exp.factory import build_model
from afm_exp.objectives import evaluate_loader
from afm_exp.visualize import comparison

ROOT=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint",required=True,type=Path)
    ap.add_argument("--data",type=Path,default=ROOT/"data")
    ap.add_argument("--output",type=Path,default=ROOT/"runs/evaluation")
    ap.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    ap.add_argument("--batch-size",type=int,default=8)
    ap.add_argument("--splits",nargs="+",default=["test_id","test_shape_ood","test_drift_ood","test_zero"])
    ap.add_argument("--families",nargs="+",help="Evaluate only these morphology families")
    ap.add_argument("--preview-per-family",type=int,default=1)
    args=ap.parse_args()
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; choose --device cpu for a CPU evaluation")
    ck=torch.load(args.checkpoint,map_location=args.device,weights_only=False)
    data_cfg=json.loads((args.data/"generation_config.json").read_text())
    for key in ("rows","cols","x_pitch_nm","y_pitch_nm"):
        if ck["generation"][key]!=data_cfg[key]:
            raise ValueError(f"Checkpoint/data mismatch for {key}")
    model=build_model(ck["model_config"]).to(args.device)
    model.load_state_dict(ck["model"])
    model.eval()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Evaluation directory is not empty; choose a new --output")
    args.output.mkdir(parents=True,exist_ok=True)
    all_reports={"checkpoint":str(args.checkpoint),"step":ck["step"],"families":args.families,"splits":{}}
    if 'guard_feasible' in ck:all_reports['guard_feasible']=ck['guard_feasible']
    for split in args.splits:
        dataset=FixedDataset(args.data,split,args.families)
        report=evaluate_loader(model,DataLoader(dataset,batch_size=args.batch_size),args.device)
        all_reports["splits"][split]=report
        (args.output/f"{split}.json").write_text(json.dumps(report,indent=2))
        with (args.output/f"{split}_samples.csv").open("w",newline="") as fh:
            writer=csv.DictWriter(fh,fieldnames=list(report["samples"][0]))
            writer.writeheader()
            writer.writerows(report["samples"])
        per_family={}
        for index,r in enumerate(dataset.records):
            if per_family.get(r["family"],0)>=args.preview_per_family:
                continue
            per_family[r["family"]]=per_family.get(r["family"],0)+1
            item=dataset[index]
            with torch.no_grad():
                dx=model(item["raw"][None].to(args.device))[-1][0].cpu().numpy()
            with np.load(args.data/r["npz"],allow_pickle=False) as z:
                comparison(args.output/"previews"/f"{r['id']}.png",z,f"{split} / {r['family']} / network output",predicted=dx)
        print(f"{split}: macro dx MAE = {report['macro_dx_mae_px']:.4f} px")
    (args.output/"all_metrics.json").write_text(json.dumps(all_reports,indent=2))


if __name__=="__main__":
    main()
