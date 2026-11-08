"""Contact sheet of a whole scan series, rendered at true physical aspect."""
from __future__ import annotations

import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nfi_io import read_csv, scan_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir")
    ap.add_argument("outpng")
    ap.add_argument("--cols", type=int, default=7)
    ap.add_argument("--mode", choices=["raw", "flat"], default="flat")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.indir, "*.csv")))
    ncol = args.cols
    nrow = -(-len(paths) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.1 * ncol, 2.5 * nrow))
    axes = np.atleast_1d(axes).ravel()

    for ax, p in zip(axes, paths):
        a, meta = read_csv(p)
        s = scan_meta(meta)
        img = a * 1e9
        if args.mode == "flat":
            img = img - np.nanmean(img, axis=1, keepdims=True)
        lo, hi = np.percentile(img[np.isfinite(img)], [0.5, 99.5])
        ax.imshow(img, cmap="afmhot", vmin=lo, vmax=hi,
                  extent=[0, s["width_m"] * 1e9, s["height_m"] * 1e9, 0],
                  aspect="equal", interpolation="nearest")
        ax.set_title(f"{s['time'][:8]}\n{a.shape[1]}px  {hi - lo:.0f}nm",
                     fontsize=6.5)
        ax.set_xticks([]); ax.set_yticks([])

    for ax in axes[len(paths):]:
        ax.axis("off")
    fig.suptitle(f"{os.path.basename(args.indir)} — {args.mode} "
                 f"({len(paths)} scans, true aspect)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(args.outpng, dpi=130)
    print("wrote", args.outpng)


if __name__ == "__main__":
    main()
