"""Predict dx from an original float height CSV and resample original heights."""
import argparse
from pathlib import Path

import numpy as np
import torch

from afm_exp.model import warp_rows
from afm_qwen.common import atomic_json, autocast
from evaluate_generalization import load_model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--x-pitch-nm", type=float, required=True)
    ap.add_argument("--y-pitch-nm", type=float, required=True)
    ap.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    args = ap.parse_args()
    if (args.x_pitch_nm, args.y_pitch_nm) != (1., 5.5):
        raise ValueError("Model trained for x=1 nm, y=5.5 nm only")
    raw = np.loadtxt(args.input, delimiter=",", dtype=np.float32)
    if raw.shape != (180, 384) or not np.isfinite(raw).all():
        raise ValueError("Input must be a finite 180x384 numeric CSV, heights in nm")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Output directory must be empty")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    model, state = load_model(args.checkpoint, device)
    image = torch.from_numpy(raw)[None, None].to(device)
    with torch.no_grad(), autocast(device, state["config"]["training"]):
        dx = model.forward_dx(image, {"x_pitch_nm": args.x_pitch_nm, "y_pitch_nm": args.y_pitch_nm})
        corrected = warp_rows(image, dx)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output / "corrected_nm.csv", corrected[0, 0].cpu().numpy(), delimiter=",")
    np.savetxt(args.output / "dx_px.csv", dx[0].cpu().numpy(), delimiter=",")
    x = np.arange(384)[None, :] + dx[0].cpu().numpy()[:, None]
    np.savetxt(args.output / "sampling_in_bounds.csv", (x >= 0) & (x <= 383), delimiter=",", fmt="%d")
    atomic_json(dict(input=str(args.input), checkpoint=str(args.checkpoint.resolve()),
                     units="height nm; dx original x pixels", x_pitch_nm=args.x_pitch_nm, y_pitch_nm=args.y_pitch_nm,
                     transform="corrected[y,x] = original_raw[y,x + dx[y]]; border padding",
                     dx_mean_px=float(dx.mean())), args.output / "metadata.json")


if __name__ == "__main__":
    main()
