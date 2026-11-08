"""Convert NFI AFM csv exports to TIFF (lossless) plus quick-look PNGs.

Outputs, per input file:
  tif/<name>.tif        float32 heights in nm, ImageJ-readable, real pixel size
  png_raw/<name>.png    8-bit preview, 0.5-99.5 percentile stretch
  png_flat/<name>.png   8-bit preview after per-row demean (Z-drift/DC/tilt gone)

The TIFF is the analysis artefact; the PNGs are only for eyeballing.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nfi_io import read_csv, scan_meta


def stretch(a, lo=0.5, hi=99.5):
    """Percentile stretch to uint8, NaN -> 0."""
    fin = np.isfinite(a)
    v = a[fin]
    vlo, vhi = np.percentile(v, [lo, hi])
    if vhi <= vlo:
        vhi = vlo + 1e-12
    out = np.clip((a - vlo) / (vhi - vlo), 0, 1)
    return np.where(fin, out * 255, 0).astype(np.uint8)


def convert(path, outdir, previews=True):
    a, meta = read_csv(path)
    s = scan_meta(meta)
    name = os.path.splitext(os.path.basename(path))[0]

    nm = (a * 1e9).astype(np.float32)          # metres -> nm
    px_x = s["width_m"] * 1e9 / a.shape[1]     # nm per column (fast axis)
    px_y = s["height_m"] * 1e9 / a.shape[0]    # nm per row (slow axis)

    os.makedirs(f"{outdir}/tif", exist_ok=True)
    tifffile.imwrite(
        f"{outdir}/tif/{name}.tif",
        nm,
        imagej=True,
        resolution=(1.0 / px_x, 1.0 / px_y),
        metadata={"unit": "nm", "axes": "YX",
                  "Info": "\n".join(f"{k}={v}" for k, v in meta.items())},
    )

    if previews:
        from PIL import Image
        for sub, img in (("png_raw", nm),
                         ("png_flat", nm - np.nanmean(nm, axis=1, keepdims=True))):
            os.makedirs(f"{outdir}/{sub}", exist_ok=True)
            Image.fromarray(stretch(img)).save(f"{outdir}/{sub}/{name}.png")

    return name, a.shape, px_x, px_y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir")
    ap.add_argument("outdir")
    ap.add_argument("--no-previews", action="store_true")
    args = ap.parse_args()

    paths = sorted(
        os.path.join(dp, f)
        for dp, _, fs in os.walk(args.indir)
        for f in fs if f.endswith(".csv")
    )
    for p in paths:
        name, shape, px_x, px_y = convert(p, args.outdir, not args.no_previews)
        print(f"{name:42s} {shape[0]:4d}x{shape[1]:<4d}  "
              f"px {px_x:.3f} x {px_y:.3f} nm")
    print(f"\n{len(paths)} files -> {args.outdir}")


if __name__ == "__main__":
    main()
