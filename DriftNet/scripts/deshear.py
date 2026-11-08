"""Full raw -> corrected pipeline, and its evaluation on the labelled pairs.

    corrected = demean_rows(resample_y(deshear_x(raw)))

`deshear_x` estimates each row's lateral X drift by cross-correlation against
an iteratively de-drifted reference profile, resamples the row back, and crops
to the rectangle that is valid for every row. That crop width comes out equal
to the peak-to-peak drift, which is exactly the column count NFI's own pipeline
drops.

`resample_y` undoes the slow-axis half of the drift: row i was acquired at
y = i + dy_i, so the columns have to be re-interpolated onto a uniform grid.
On the line/space grating dy is unobservable (the structure does not vary along
y at all) so this is a no-op there, but it is needed for any structure with
features in the slow-scan direction.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nfi_io import read_csv
from measure_xdrift import row_shifts


def resample_y(img, dy):
    """Undo the slow-axis drift: rows sampled at y = i + dy_i -> uniform grid.

    Returns (image, (crop_top, crop_bottom)).
    """
    if dy is None or not np.any(dy):
        return img, (0, 0)
    R = img.shape[0]
    y = np.arange(R) + np.asarray(dy)
    order = np.argsort(y, kind="stable")
    y, src = y[order], img[order]
    lo, hi = int(np.ceil(y[0])), int(np.floor(y[-1]))
    grid = np.arange(lo, hi + 1)
    j = np.clip(np.searchsorted(y, grid), 1, R - 1)
    w = ((grid - y[j - 1]) / (y[j] - y[j - 1]))[:, None]
    return (1 - w) * src[j - 1] + w * src[j], (lo, R - 1 - hi)


def deshear(img):
    """Return (de-sheared image, per-row shifts, (crop_left, crop_right))."""
    sh = row_shifts(img)
    lo, hi = int(round(-sh.min())), int(round(sh.max()))
    n = img.shape[1]
    x = np.arange(lo, n - hi)
    src = np.arange(n)
    out = np.stack([np.interp(x + s, src, row) for s, row in zip(sh, img)])
    return out, sh, (lo, hi)


def correct(img, dy=None):
    """raw (nm) -> corrected (nm): remove XY drift, tilt, DC and Z drift."""
    out, sh, crop = deshear(img)
    out, ycrop = resample_y(out, dy)
    return out - out.mean(1, keepdims=True), sh, crop


def _eval():
    from skimage.metrics import structural_similarity as ssim
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "data", "1st", "image_artifacts")
    pairs = [("2023-05-00-02-44-39", "Corrected_2023-05-00-02-44-39.csv", 6.48, 0.671),
             ("2023-05-00-09-43-08", "Corrected_2023-05-00-09-43-08.csv", 4.35, 0.768),
             ("2023-05-00-23-09-08", "Corrected_image_2023-05-00-23-09-08.csv", 3.44, 0.808)]
    print(f"{'sample':10s} {'crop':>9s} {'RMSE':>7s} {'PSNR':>7s} {'SSIM':>7s} "
          f"| {'v6 RMSE':>8s} {'v6 SSIM':>8s}")
    acc = []
    for ts, corname, v6r, v6s in pairs:
        R = read_csv(f"{base}/{ts}_raw.csv")[0] * 1e9
        C = read_csv(f"{base}/{corname}")[0] * 1e9
        C = C - C.mean(1, keepdims=True)
        P, sh, (lo, hi) = correct(R)
        assert P.shape == C.shape, (P.shape, C.shape)
        d = P - C
        rmse = np.sqrt((d ** 2).mean())
        psnr = 20 * np.log10(np.ptp(C) / rmse)
        sv = ssim(C, P, data_range=np.ptp(C))
        acc.append((rmse, psnr, sv))
        print(f"{ts[-8:]:10s} {f'L{lo} R{hi}':>9s} {rmse:7.3f} {psnr:7.2f} {sv:7.3f} "
              f"| {v6r:8.2f} {v6s:8.3f}")
    a = np.array(acc)
    print(f"{'mean':10s} {'':>9s} {a[:,0].mean():7.3f} {a[:,1].mean():7.2f} "
          f"{a[:,2].mean():7.3f} | {4.76:8.2f} {0.749:8.3f}")


if __name__ == "__main__":
    _eval()
