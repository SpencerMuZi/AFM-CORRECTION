"""Measure per-row lateral (X) drift in an AFM scan.

The structure is periodic (~97 nm pitch), so a cross-correlation against a
global reference can only be trusted inside half a pitch - and the largest
real drifts exceed that. Estimation is therefore two-stage:

  1. adjacent-row increments (consecutive rows differ by well under a pixel,
     so this is alias-free) accumulated into an unwrapped initial guess;
  2. refinement against an iteratively de-drifted reference profile, searching
     only a small window around that guess.

Stage 2 is the same idea as the reference-based refinement in Ophus et al.
(Ultramicroscopy 2016), with one deliberate difference: the sub-pixel position
comes from a parabolic fit over three correlation samples rather than from a
greedy step search with step halving. Their version was tried here and is
consistently ~0.2 nm worse end-to-end (every score function and step size).
The reason is that they refine against a 2D surface reconstructed from an
orthogonal scan pair, which retains genuine row-to-row variation; from a single
scan the reference collapses to one 1D mean profile, and greedily pushing every
row onto it erases real line-edge roughness. The parabolic fit resists that
because it smooths over three samples instead of chasing the local minimum.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nfi_io import read_csv, scan_meta


def _xcorr_shift(row, ref, lags, valid):
    """Sub-pixel shift of `row` against `ref`, searched over `lags`."""
    row = row - row.mean()
    cc = np.array([np.dot(np.roll(row, -L)[valid], ref[valid]) for L in lags])
    i = int(np.argmax(cc))
    d = 0.0
    if 0 < i < len(cc) - 1:
        y0, y1, y2 = cc[i - 1], cc[i], cc[i + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            d = np.clip(0.5 * (y0 - y2) / den, -1, 1)
    return lags[i] + d


def row_shifts(img, step_bound=4, refine=8, iters=3):
    """Per-row X shift in pixels, mean-centred. See module docstring."""
    f = img - img.mean(1, keepdims=True)
    m, n = f.shape

    valid = slice(step_bound, n - step_bound)
    lags = np.arange(-step_bound, step_bound + 1)
    inc = [0.0] + [_xcorr_shift(f[i], f[i - 1] - f[i - 1].mean(), lags, valid)
                   for i in range(1, m)]
    s = np.cumsum(inc)
    s -= s.mean()

    src = np.arange(n)
    for _ in range(iters):
        ref = np.nanmean([np.interp(src + si, src, r, left=np.nan, right=np.nan)
                          for si, r in zip(s, f)], axis=0)
        ref = np.nan_to_num(ref - np.nanmean(ref))
        pad = int(np.ceil(np.abs(s).max())) + refine + 1
        valid2 = slice(pad, n - pad)
        s = np.array([_xcorr_shift(r, ref, np.arange(-refine, refine + 1) + int(round(si)),
                                   valid2) for r, si in zip(f, s)])
        s -= s.mean()
    return s


def line_pitch(img, px_nm):
    prof = (img - img.mean(1, keepdims=True)).mean(0)
    prof = prof - prof.mean()
    sp = np.abs(np.fft.rfft(prof * np.hanning(len(prof))))
    k = np.argmax(sp[3:]) + 3
    return len(prof) * px_nm / k


def analyse(path):
    a, m = read_csv(path)
    s = scan_meta(m)
    img = a * 1e9
    px_x = s["width_m"] * 1e9 / a.shape[1]
    sh = row_shifts(img)
    t = np.arange(len(sh))
    slope = np.polyfit(t, sh, 1)[0] * (len(sh) - 1)
    return dict(
        time=s["time"][:8], cols=a.shape[1],
        row_pitch_nm=s["height_m"] * 1e9 / a.shape[0],
        pitch_nm=line_pitch(img, px_x),
        depth_nm=np.percentile(img - img.mean(1, keepdims=True), 99)
                 - np.percentile(img - img.mean(1, keepdims=True), 1),
        zdrift_ptp_nm=np.ptp(img.mean(1)),
        xdrift_ptp_px=np.ptp(sh),
        xdrift_shear_px=slope,
        xdrift_wiggle_px=np.std(sh - np.polyval(np.polyfit(t, sh, 1), t)),
        shifts=sh,
    )


if __name__ == "__main__":
    import glob
    keys = ["time", "cols", "row_pitch_nm", "pitch_nm", "depth_nm",
            "zdrift_ptp_nm", "xdrift_ptp_px", "xdrift_shear_px",
            "xdrift_wiggle_px"]
    print("\t".join(keys))
    out = {}
    for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.csv"))):
        r = analyse(p)
        out[r["time"]] = r["shifts"]
        print("\t".join(f"{r[k]:.2f}" if isinstance(r[k], float) else str(r[k])
                        for k in keys))
    if len(sys.argv) > 2:
        np.savez(sys.argv[2], **out)
