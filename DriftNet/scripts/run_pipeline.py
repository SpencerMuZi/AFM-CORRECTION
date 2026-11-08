"""Batch-run the deshear pipeline over a directory of raw csvs.

Writes corrected TIFF/PNG, the per-row X-drift curves, and a summary table.
The drift curves are the training signal for the learned model, so they are
the primary product here - the corrected images are the by-product.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import tifffile
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nfi_io import read_csv, scan_meta
from deshear import correct
from measure_xdrift import row_shifts, line_pitch
from csv_to_tif import stretch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir")
    ap.add_argument("outdir")
    args = ap.parse_args()

    for sub in ("tif", "png"):
        os.makedirs(f"{args.outdir}/{sub}", exist_ok=True)

    curves, rows = {}, []
    paths = sorted(glob.glob(os.path.join(args.indir, "*.csv")))
    for p in paths:
        a, meta = read_csv(p)
        s = scan_meta(meta)
        name = os.path.splitext(os.path.basename(p))[0]
        R = a * 1e9
        P, sh, (lo, hi) = correct(R)

        px_x = s["width_m"] * 1e9 / a.shape[1]
        px_y = s["height_m"] * 1e9 / a.shape[0]
        tifffile.imwrite(f"{args.outdir}/tif/{name}.tif", P.astype(np.float32),
                         imagej=True, resolution=(1.0 / px_x, 1.0 / px_y),
                         metadata={"unit": "nm", "axes": "YX"})
        Image.fromarray(stretch(P)).save(f"{args.outdir}/png/{name}.png")
        curves[name] = sh

        # how straight are the lines after correction?
        resid = row_shifts(P)
        t = np.arange(len(sh))
        rows.append(dict(
            name=name, time=s["time"][:8], cols_in=a.shape[1], cols_out=P.shape[1],
            crop_l=lo, crop_r=hi,
            pitch_nm=line_pitch(P, px_x),
            zdrift_ptp=np.ptp(R.mean(1)),
            drift_ptp=np.ptp(sh),
            shear=np.polyfit(t, sh, 1)[0] * (len(sh) - 1),
            wiggle=np.std(sh - np.polyval(np.polyfit(t, sh, 1), t)),
            resid_ptp=np.ptp(resid),
        ))
        print(f"{name}  {a.shape[1]:4d}->{P.shape[1]:4d}  L{lo:2d} R{hi:2d}  "
              f"drift {np.ptp(sh):6.2f}px  residual {np.ptp(resid):5.2f}px")

    np.savez(f"{args.outdir}/drift_curves.npz", **curves)
    keys = list(rows[0])
    with open(f"{args.outdir}/summary.tsv", "w") as fh:
        fh.write("\t".join(keys) + "\n")
        for r in rows:
            fh.write("\t".join(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k])
                               for k in keys) + "\n")
    d = np.array([r["drift_ptp"] for r in rows])
    e = np.array([r["resid_ptp"] for r in rows])
    print(f"\n{len(rows)} scans -> {args.outdir}")
    print(f"drift ptp before  mean {d.mean():.2f} px  max {d.max():.2f}")
    print(f"drift ptp after   mean {e.mean():.2f} px  max {e.max():.2f}")


if __name__ == "__main__":
    main()
