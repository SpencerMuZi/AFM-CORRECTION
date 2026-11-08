"""Train DriftNet on synthetic scans, validate against the real ones.

Validation is deliberately on real data only:
  * `pseudo`  - agreement with the classical estimator on all 68 raw scans
                (that estimator was validated to ~0.3 px against NFI's own
                crop widths, so it is a fair reference on this structure);
  * `gt`      - end-to-end RMSE against the three Corrected ground truths.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drift_model import load as load_drift
from model import DriftNet, prep
from deshear import resample_y
from nfi_io import read_csv
from synthesis import Synthesizer, RealStructures

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


class SynthStream(IterableDataset):
    def __init__(self, rows=180, cols=384, seed=0, exclude=()):
        self.rows, self.cols, self.seed = rows, cols, seed
        self.exclude = tuple(exclude)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        syn = Synthesizer(load_drift(f"{ROOT}/out/2nd_corrected/drift_curves.npz",
                                     seed=self.seed + wid),
                          RealStructures(f"{ROOT}/out/2nd_corrected/tif"),
                          seed=self.seed + 1000 * wid, exclude=self.exclude)
        while True:
            raw, _, dx, dy = syn.sample(self.rows, self.cols)
            yield (torch.from_numpy(raw).float(),
                   torch.from_numpy(dx - dx.mean()).float(),
                   torch.from_numpy(dy).float())


def load_real():
    """The 68 raw scans plus the classical pseudo-labels, and the 3 GT pairs."""
    z = np.load(f"{ROOT}/out/2nd_corrected/drift_curves.npz")
    raws = {}
    for p in sorted(glob.glob(f"{ROOT}/data/2nd/*.csv")):
        n = os.path.splitext(os.path.basename(p))[0]
        raws[n] = read_csv(p)[0] * 1e9
    gt = []
    base = f"{ROOT}/data/1st/image_artifacts"
    for ts, cn in [("2023-05-00-02-44-39", "Corrected_2023-05-00-02-44-39.csv"),
                   ("2023-05-00-09-43-08", "Corrected_2023-05-00-09-43-08.csv"),
                   ("2023-05-00-23-09-08", "Corrected_image_2023-05-00-23-09-08.csv")]:
        R = read_csv(f"{base}/{ts}_raw.csv")[0] * 1e9
        C = read_csv(f"{base}/{cn}")[0] * 1e9
        gt.append((ts[-8:], R, C - C.mean(1, keepdims=True)))
    return raws, {k: z[k] for k in z.files}, gt


@torch.no_grad()
def predict(model, raw, device, tile=512):
    """Full-width inference; wide scans are averaged over overlapping tiles."""
    model.eval()
    W = raw.shape[1]
    xs = [0] if W <= tile else list(range(0, W - tile + 1, max(1, (W - tile) // 3)))
    if xs[-1] != W - tile:
        xs.append(W - tile)
    ax, ay = [], []
    for x0 in xs:
        t = torch.from_numpy(raw[:, x0:x0 + tile]).float()[None].to(device)
        dxs, dy = model(prep(t))
        ax.append(dxs[-1][0].cpu().numpy())
        ay.append(np.zeros_like(ax[-1]) if dy is None else dy[0].cpu().numpy())
    dx = np.mean(ax, 0)
    return dx - dx.mean(), np.mean(ay, 0)


def deshear_np(raw, d, dy=None):
    lo, hi = int(round(-d.min())), int(round(d.max()))
    n = raw.shape[1]
    x = np.arange(lo, n - hi)
    src = np.arange(n)
    out = np.stack([np.interp(x + s, src, r) for s, r in zip(d, raw)])
    out, _ = resample_y(out, dy)
    return out - out.mean(1, keepdims=True)


def evaluate(model, raws, pseudo, gt, device):
    errs = [np.abs(predict(model, raws[k], device)[0] - pseudo[k]).mean()
            for k in pseudo]
    rmses = []
    for _, R, C in gt:
        dx, _ = predict(model, R, device)
        P = deshear_np(R, dx)          # dy is unobservable on this grating
        # the implied crop is round(-dx.min()) columns, so half a pixel of
        # estimation error can slide the whole prediction one column; search
        # that out rather than scoring the rounding
        best = min(
            float(np.sqrt(((P[:, o:][:, :min(P.shape[1] - o, C.shape[1])]
                            - C[:, :min(P.shape[1] - o, C.shape[1])]) ** 2).mean()))
            if o >= 0 else
            float(np.sqrt(((P[:, :min(P.shape[1], C.shape[1] + o)]
                            - C[:, -o:][:, :min(P.shape[1], C.shape[1] + o)]) ** 2).mean()))
            for o in range(-3, 4))
        rmses.append(best)
    return float(np.mean(errs)), float(np.max(errs)), rmses


@torch.no_grad()
def eval_synth(model, device, n=64, seed=99):
    """Held-out synthetic scans - the only place dy can be scored."""
    from drift_model import load as _ld
    from synthesis import Synthesizer as _S, RealStructures as _R
    syn = _S(_ld(f"{ROOT}/out/2nd_corrected/drift_curves.npz", seed=seed),
             _R(f"{ROOT}/out/2nd_corrected/tif"), seed=seed)
    ex, ey = [], []
    for _ in range(n):
        raw, _, dx, dy = syn.sample(180, 512)
        px, py = predict(model, raw, device)
        ex.append(np.abs(px - (dx - dx.mean())).mean())
        ey.append(np.abs(py - dy).mean())
    return float(np.mean(ex)), float(np.mean(ey))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--cols", type=int, default=384)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="structure families to withhold from training")
    ap.add_argument("--wy", type=float, default=0.0)
    ap.add_argument("--dy", action="store_true",
                    help="also predict the slow-axis drift (off: not "
                         "recoverable from a single scan of this structure)")
    ap.add_argument("--out", default=f"{ROOT}/out/driftnet.pt")
    args = ap.parse_args()

    device = "cuda"
    cfg = dict(use_dy=args.dy)
    model = DriftNet(**cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps,
                                                pct_start=0.1)
    dl = DataLoader(SynthStream(cols=args.cols, exclude=args.exclude),
                    batch_size=args.batch,
                    num_workers=args.workers, persistent_workers=True,
                    prefetch_factor=4)
    raws, pseudo, gt = load_real()
    print(f"train on synthetic, validate on {len(pseudo)} real scans + {len(gt)} GT pairs")

    best, t0, run = 1e9, time.time(), []
    it = iter(dl)
    for step in range(1, args.steps + 1):
        raw, tx, ty = next(it)
        raw = raw.to(device, non_blocking=True)
        tx = tx.to(device, non_blocking=True)
        ty = ty.to(device, non_blocking=True)
        model.train()
        preds, py = model(prep(raw))
        loss = sum(w * F.smooth_l1_loss(p, tx, beta=0.5)
                   for p, w in zip(preds, (0.3, 0.6, 1.0)))
        loss = loss + 0.5 * F.smooth_l1_loss(preds[-1].diff(dim=1),
                                             tx.diff(dim=1), beta=0.1)
        # dy lives on a ~10x smaller scale than dx, so it needs its own weight
        if py is not None:
            loss = loss + args.wy * F.smooth_l1_loss(py, ty, beta=0.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        run.append(loss.item())

        if step % args.eval_every == 0 or step == args.steps:
            mae, mx, rmses = evaluate(model, raws, pseudo, gt, device)
            sx, sy = eval_synth(model, device)
            print(f"step {step:5d}  loss {np.mean(run[-args.eval_every:]):6.4f}  "
                  f"| real dx MAE {mae:6.3f} px (max {mx:6.3f})  "
                  f"| GT RMSE {' '.join(f'{r:.2f}' for r in rmses)} nm "
                  f"(mean {np.mean(rmses):.2f})  "
                  f"| synth dx {sx:.3f} dy {sy:.3f} px  [{time.time()-t0:.0f}s]")
            if mae < best:
                best = mae
                torch.save({"model": model.state_dict(), "cfg": cfg,
                            "step": step, "mae": mae}, args.out)
    print(f"best real MAE {best:.3f} px -> {args.out}")


if __name__ == "__main__":
    main()
