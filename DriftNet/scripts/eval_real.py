"""Evaluate a DriftNet checkpoint against the labelled pairs and the 68 raws.

The end-to-end comparison has to allow a small whole-column offset: the crop
that de-shearing implies is `round(-dx.min())` columns on the left, so a drift
estimate that is off by half a pixel can shift the whole prediction one column
relative to the ground truth. Scoring that as error measures rounding, not
registration, so the offset is searched over and reported.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deshear import correct as classical_correct
from measure_xdrift import row_shifts
from model import DriftNet
from nfi_io import read_csv
from train import ROOT, deshear_np, load_real, predict


def score(P, C, search=3):
    """Best RMSE/PSNR/SSIM over whole-column offsets within +/-search."""
    best = None
    for o in range(-search, search + 1):
        a, b = (P[:, o:], C) if o >= 0 else (P, C[:, -o:])
        w = min(a.shape[1], b.shape[1])
        a, b = a[:, :w], b[:, :w]
        r = float(np.sqrt(((a - b) ** 2).mean()))
        if best is None or r < best[0]:
            best = (r, 20 * np.log10(np.ptp(b) / r),
                    ssim(b, a, data_range=np.ptp(b)), o)
    return best


def build(ckpt, device):
    """Rebuild the network the checkpoint was trained with."""
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = dict(ck.get("cfg", {}))
    if "cfg" not in ck:                      # checkpoints from before cfg was saved
        w = ck["model"]["head3.body.0.weight"].shape[1]
        n_dy = (w - 7 * 13) // 13
        cfg = dict(use_dy=n_dy > 0)
        if n_dy > 0:
            cfg["dys"] = tuple(np.linspace(-1, 1, n_dy))
    model = DriftNet(**cfg).to(device)
    model.load_state_dict(ck["model"])
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/out/driftnet_x.pt")
    ap.add_argument("--json", help="also write the numbers here for the report")
    args = ap.parse_args()

    device = "cuda"
    model, ck = build(args.ckpt, device)
    print(f"checkpoint {os.path.basename(args.ckpt)}  step {ck.get('step')}  "
          f"saved-at MAE {ck.get('mae'):.3f} px\n")

    raws, pseudo, gt = load_real()

    print(f"{'scan':10s} {'method':12s} {'RMSE':>8s} {'PSNR':>7s} {'SSIM':>7s} {'off':>4s}")
    rows = {"classical": [], "DriftNet": []}
    for ts, R, C in gt:
        Pc, _, _ = classical_correct(R)
        dx, _ = predict(model, R, device)
        Pn = deshear_np(R, dx)
        for name, P in (("classical", Pc), ("DriftNet", Pn)):
            r, p, s, o = score(P, C)
            rows[name].append([r, p, s])
            print(f"{ts:10s} {name:12s} {r:8.3f} {p:7.2f} {s:7.3f} {o:4d}")
    print()
    for name, v in rows.items():
        a = np.array(v)
        print(f"{'mean':10s} {name:12s} {a[:,0].mean():8.3f} {a[:,1].mean():7.2f} "
              f"{a[:,2].mean():7.3f}")

    if args.json:
        json.dump({"step": ck.get("step"),
                   "scans": [g[0] for g in gt],
                   "classical": rows["classical"],
                   "learned": rows["DriftNet"]},
                  open(args.json, "w"), indent=1)
        print(f"\nwrote {args.json}")

    err = np.array([np.abs(predict(model, raws[k], device)[0] - pseudo[k]).mean()
                    for k in pseudo])
    print(f"\nagreement with the classical estimator over all 68 raws:")
    print(f"  MAE  mean {err.mean():.3f} px   median {np.median(err):.3f}   "
          f"p90 {np.percentile(err, 90):.3f}   max {err.max():.3f}")


if __name__ == "__main__":
    main()
