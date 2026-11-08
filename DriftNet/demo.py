"""DriftNet demo: estimate per-row X drift, correct the scan, plot the result.

Two modes; both run on CPU (a few seconds) or GPU, and neither needs training.

  python demo.py
      Synthetic. Generates one scan per structure family with a known drift, so
      both estimators can be scored against the true curve. Needs no data files.

  python demo.py --csv RAW.csv [--gt CORRECTED.csv]
      Real. Runs on one raw AFM export. With --gt, also reports RMSE / SSIM
      against that corrected image.

Output goes to demo_out/.
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))
from deshear import correct as classical_correct
from eval_real import build, score
from measure_xdrift import row_shifts
from nfi_io import read_csv
from synthesis import add_artifacts, fractal, grating, holes, isolated, steps
from train import deshear_np, predict

FAMILIES = {
    "grating": lambda r, c, g: grating(r, c, g, False),
    "aperiodic": lambda r, c, g: grating(r, c, g, True),
    "isolated": isolated,
    "holes": holes,
    "steps": steps,
    "fractal": fractal,
}


def demo_drift(rows, rng):
    """A drift curve built only from the parametric terms of DriftSampler.

    The real sampler (scripts/drift_model.py) is fitted to measured curves; this
    one has the same form with hand-set amplitudes, so the demo needs no data.
    """
    t = np.linspace(0, 1, rows)
    f = np.fft.rfftfreq(rows)
    f[0] = f[1]
    wander = np.fft.irfft(f ** -1.2 * np.exp(1j * rng.uniform(0, 2 * np.pi, len(f))),
                          n=rows)
    d = (rng.normal(0, 6) * (1 - np.exp(-t / rng.uniform(0.02, 0.35)))
         + rng.normal(0, 12) * (t - 0.5)
         + rng.normal(0, 3) * wander / wander.std()
         + rng.normal(0, 0.3) * (-1.0) ** np.arange(rows)
         + rng.normal(0, 0.1, rows))
    return d - d.mean()


def show(ax, img, title):
    lo, hi = np.percentile(img, (0.5, 99.5))
    ax.imshow(img, cmap="afmhot", vmin=lo, vmax=hi, aspect="auto")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def rowflat(a):
    return a - a.mean(1, keepdims=True)


def synthetic(model, device, seed, outdir):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(FAMILIES), 4, figsize=(13, 2.3 * len(FAMILIES)))
    print(f"{'structure':11s} {'drift ptp':>10s} {'classical':>10s} {'DriftNet':>9s}"
          "   (mean abs error against the true drift, px)")
    errs = []
    for ax, (name, gen) in zip(axes, FAMILIES.items()):
        clean = gen(180, 512, rng)
        clean = clean - clean.mean(1, keepdims=True)
        dx = demo_drift(180, rng)
        raw = add_artifacts(clean, dx, rng)

        sc = row_shifts(raw)
        sc = sc - sc.mean()
        sn, _ = predict(model, raw, device)
        ec, en = np.abs(sc - dx).mean(), np.abs(sn - dx).mean()
        errs.append((ec, en))
        print(f"{name:11s} {np.ptp(dx):10.1f} {ec:10.2f} {en:9.2f}")

        show(ax[0], rowflat(raw), f"{name}: raw (row means removed)")
        show(ax[1], deshear_np(raw, sn), "corrected by DriftNet")
        show(ax[2], clean, "true structure")
        ax[3].plot(dx, np.arange(180), "k", lw=2, label="true")
        ax[3].plot(sc, np.arange(180), color="#d95f02", lw=1, label="classical")
        ax[3].plot(sn, np.arange(180), color="#1b9e77", lw=1, label="DriftNet")
        ax[3].set_xlim(np.array([dx.min(), dx.max()]) + np.array([-5, 5]))
        ax[3].invert_yaxis()
        ax[3].set_title("drift (px) by row", fontsize=9)
        ax[3].legend(fontsize=7)
    fig.tight_layout()
    path = os.path.join(outdir, "demo_synthetic.png")
    fig.savefig(path, dpi=110)
    e = np.array(errs)
    print(f"{'mean':11s} {'':10s} {e[:, 0].mean():10.2f} {e[:, 1].mean():9.2f}")
    print(f"\nwrote {path}")


def real(model, device, csv, gt, outdir):
    raw = read_csv(csv)[0] * 1e9
    name = os.path.splitext(os.path.basename(csv))[0]
    Pc, sc, _ = classical_correct(raw)
    sn, _ = predict(model, raw, device)
    Pn = deshear_np(raw, sn)
    print(f"{name}: {raw.shape[0]} rows x {raw.shape[1]} cols, "
          f"drift {np.ptp(sn):.1f} px peak-to-peak")
    print(f"classical vs DriftNet drift curves differ by "
          f"{np.abs((sc - sc.mean()) - sn).mean():.3f} px (mean abs)")

    panels = [(rowflat(raw), "raw (row means removed)"),
              (Pc, "classical"), (Pn, "DriftNet")]
    if gt:
        C = read_csv(gt)[0] * 1e9
        C = C - C.mean(1, keepdims=True)
        panels.append((C, "supplied corrected image"))
        for label, P in (("classical", Pc), ("DriftNet", Pn)):
            r, _, s, o = score(P, C)
            print(f"{label:10s} RMSE {r:.3f} nm   SSIM {s:.4f}   column offset {o}")

    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(3.4 * (len(panels) + 1), 3.4))
    for ax, (img, title) in zip(axes, panels):
        show(ax, img, title)
    axes[-1].plot(sc - sc.mean(), np.arange(len(sc)), color="#d95f02", lw=1, label="classical")
    axes[-1].plot(sn, np.arange(len(sn)), color="#1b9e77", lw=1, label="DriftNet")
    axes[-1].invert_yaxis()
    axes[-1].set_title("drift (px) by row", fontsize=9)
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    path = os.path.join(outdir, f"demo_{name}.png")
    fig.savefig(path, dpi=110)
    print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", help="raw AFM csv; omit for the synthetic demo")
    ap.add_argument("--gt", help="corrected csv to score against (needs --csv)")
    ap.add_argument("--ckpt", default=os.path.join(HERE, "out", "driftnet_x.pt"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "demo_out"))
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if args.gt and not args.csv:
        ap.error("--gt needs --csv")

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    os.makedirs(args.out, exist_ok=True)
    model, ck = build(args.ckpt, device)
    print(f"{os.path.basename(args.ckpt)}, step {ck.get('step')}, on {device}\n")
    if args.csv:
        real(model, device, args.csv, args.gt, args.out)
    else:
        synthetic(model, device, args.seed, args.out)


if __name__ == "__main__":
    main()
