"""Per-structure comparison of the classical estimator and DriftNet.

The classical estimator cross-correlates raw heights against a global
reference. That works on the ~97 nm grating because the grating is strong and
periodic; whether it survives anything else is the question that decides
whether the learned model is worth having.

dy is reported against a zero-prediction baseline, because on some structures
zero is the correct answer: a line/space grating does not vary along the slow
axis at all, so no estimator can see a slow-axis displacement. A dy score at
the baseline means "nothing to find", not "failed to find it" - which is why
the split by structure matters more than the aggregate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
import zlib

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drift_model import load as load_drift
from measure_xdrift import row_shifts
from model import DriftNet
from synthesis import (RealStructures, add_artifacts, fractal, grating, holes,
                       isolated, steps)
from train import ROOT, predict

CASES = {
    "grating, periodic": lambda r, c, g: grating(r, c, g, False),
    "grating, aperiodic": lambda r, c, g: grating(r, c, g, True),
    "isolated lines": isolated,
    "hole array": holes,
    "steps / mesa": steps,
    "fractal surface": fractal,
}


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
    ap.add_argument("--ckpt", default=f"{ROOT}/out/driftnet_xy.pt")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--json", help="also write the numbers here for the report")
    ap.add_argument("--cols", type=int, default=512)
    ap.add_argument("--drift", nargs=2, type=float, default=(0.5, 1.2),
                    metavar=("LO", "HI"),
                    help="drift scale range; 0.5-1.2 matches the 68 real scans, "
                         "0.5-1.8 is the wider range the model trains on")
    args = ap.parse_args()

    device = "cuda"
    model, ck = build(args.ckpt, device)
    print(f"checkpoint {os.path.basename(args.ckpt)}  step {ck.get('step')}  "
          f"drift scale {args.drift[0]}-{args.drift[1]}\n")

    drift = load_drift(f"{ROOT}/out/2nd_corrected/drift_curves.npz", seed=7)
    real = RealStructures(f"{ROOT}/out/2nd_corrected/tif")
    cases = dict(CASES)
    cases["real AFM crops"] = lambda r, c, g: real(r, c, g)

    hdr = (f"{'structure':20s} | {'dx: zero':>9s} {'classical':>10s} {'DriftNet':>9s} "
           f"| {'dy: zero':>9s} {'DriftNet':>9s}"
           f"| {'cl med':>8s} {'cl>2px':>6s} {'nn med':>8s} {'nn>2px':>6s}")
    print(hdr)
    print("-" * len(hdr))
    agg = {k: [] for k in ("z", "c", "n", "dyz", "dyn")}
    table = {}
    for name, gen in cases.items():
        # zlib.crc32, not hash(): Python randomises string hashing per process,
        # which made this table irreproducible from one run to the next.
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        acc = {k: [] for k in agg}
        for _ in range(args.n):
            clean = gen(180, args.cols, rng)
            clean = clean - clean.mean(1, keepdims=True)
            dx, dy = drift.sample_xy(180, rng.uniform(4.5, 7.5),
                                     scale=rng.uniform(*args.drift))
            dx = dx - dx.mean()
            raw = add_artifacts(clean, dx, rng, dy)
            sc = row_shifts(raw); sc -= sc.mean()
            pn, py = predict(model, raw, device)
            acc["z"].append(np.abs(dx).mean())
            acc["c"].append(np.abs(sc - dx).mean())
            acc["n"].append(np.abs(pn - dx).mean())
            acc["dyz"].append(np.abs(dy).mean())
            acc["dyn"].append(np.abs(py - dy).mean())
        m = {k: float(np.mean(v)) for k, v in acc.items()}
        # The per-family error distribution is extremely heavy-tailed for the
        # classical estimator (it either locks on or slips a whole pitch), so
        # the mean alone misrepresents it. Keep the order statistics too.
        for k in ("c", "n"):
            e = np.array(acc[k])
            m[k + "_med"] = float(np.median(e))
            m[k + "_p90"] = float(np.percentile(e, 90))
            m[k + "_max"] = float(e.max())
            m[k + "_fail"] = float((e > 2.0).mean())
        table[name] = m
        for k in agg:
            agg[k] += acc[k]
        better = lambda a, b: f"{a:9.3f}" + ("*" if a < b else " ")
        print(f"{name:20s} | {m['z']:9.3f} {m['c']:10.3f} {better(m['n'], m['c'])}"
              f"| {m['dyz']:9.3f} {better(m['dyn'], m['dyz'])}"
              f"| {m['c_med']:8.3f} {m['c_fail']*100:5.0f}% {m['n_med']:8.3f} "
              f"{m['n_fail']*100:5.0f}%")
    m = {k: float(np.mean(v)) for k, v in agg.items()}
    print("-" * len(hdr))
    print(f"{'ALL':20s} | {m['z']:9.3f} {m['c']:10.3f} {m['n']:9.3f} "
          f"| {m['dyz']:9.3f} {m['dyn']:9.3f}")
    if args.json:
        json.dump({"step": ck.get("step"), "n": args.n,
                   "drift": list(args.drift), "rows": table},
                  open(args.json, "w"), indent=1)
        print(f"wrote {args.json}")
    print("\nMAE in pixels. 'zero' = the error of predicting no drift at all;")
    print("* marks DriftNet beating the column to its left.")


if __name__ == "__main__":
    main()
