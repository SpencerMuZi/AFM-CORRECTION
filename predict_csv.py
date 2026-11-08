"""Apply a trusted experiment checkpoint to one height CSV without flattening."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from afm_exp.factory import build_model
from afm_exp.synthesis import warp_numpy,correction_mask
from afm_exp.visualize import save_height


def load_height(path):
    # Also accepts NFI exports with '# key,value' metadata lines.
    array=np.loadtxt(path,delimiter=",",comments="#",dtype=np.float32)
    if array.ndim!=2 or not np.isfinite(array).all():
        raise ValueError("CSV must contain a finite rectangular 2-D height map")
    return array


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint",required=True,type=Path)
    ap.add_argument("--csv",required=True,type=Path)
    ap.add_argument("--input-unit",choices=["nm","m"],required=True)
    ap.add_argument("--x-pitch-nm",type=float,required=True)
    ap.add_argument("--y-pitch-nm",type=float,required=True)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    args=ap.parse_args()
    ck=torch.load(args.checkpoint,map_location=args.device,weights_only=False)
    raw=load_height(args.csv)*(1e9 if args.input_unit=="m" else 1.)
    cfg=ck["generation"]
    if raw.shape!=(cfg["rows"],cfg["cols"]):
        raise ValueError(f"This first experiment expects {(cfg['rows'],cfg['cols'])}; got {raw.shape}. Do not resize silently.")
    if not np.isclose(args.x_pitch_nm,cfg["x_pitch_nm"]) or not np.isclose(args.y_pitch_nm,cfg["y_pitch_nm"]):
        raise ValueError("Pixel pitches differ from training. Regenerate/retrain for the physical acquisition scale.")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Output directory is not empty")
    model=build_model(ck["model_config"]).to(args.device)
    model.load_state_dict(ck["model"])
    model.eval()
    with torch.no_grad():
        dx=model(torch.from_numpy(raw)[None,None].to(args.device))[-1][0].cpu().numpy()
    corrected=warp_numpy(raw,dx)
    mask=correction_mask(dx,raw.shape[1])
    if not mask.any():
        raise RuntimeError("Predicted displacement leaves no valid image area")
    args.output.mkdir(parents=True,exist_ok=True)
    np.savetxt(args.output/"corrected_x_nm.csv",corrected,delimiter=",",fmt="%.7g",
               header="height_nm; X correction only; use valid_mask.csv; boundary padding is not measured data")
    np.savetxt(args.output/"predicted_dx_px.csv",np.column_stack((np.arange(len(dx)),dx)),delimiter=",",header="row,dx_px")
    np.savetxt(args.output/"valid_mask.csv",mask.astype(np.uint8),delimiter=",",fmt="%d")
    lo,hi=float(min(raw.min(),corrected.min())),float(max(raw.max(),corrected.max()))
    save_height(args.output/"raw.png",raw,lo,hi)
    save_height(args.output/"corrected_x.png",corrected,lo,hi)
    metadata={"checkpoint":str(args.checkpoint),"input":str(args.csv),"unit":"nm",
              "operation":"X correction only; no row flattening, dy correction or dz removal",
              "pixel_pitches_nm":[args.x_pitch_nm,args.y_pitch_nm],"valid_fraction":float(mask.mean()),
              "warning":"Synthetic-trained model; external real AFM accuracy requires independent validation."}
    (args.output/"metadata.json").write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata,indent=2))


if __name__=="__main__":
    main()
