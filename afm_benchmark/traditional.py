"""Classical mean-reference algorithm used by the 68 measured GT pairs."""
import numpy as np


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
        if 2 * pad >= n - 3:
            raise ValueError("Classical drift exceeded supported common width")
        valid2 = slice(pad, n - pad)
        s = np.array([_xcorr_shift(r, ref, np.arange(-refine, refine + 1) + int(round(si)),
                                   valid2) for r, si in zip(f, s)])
        s -= s.mean()
    return s


def mean_reference_dx(raw, radius=None):
    values = np.asarray(raw, dtype=np.float64)
    result = row_shifts(values, step_bound=4 if radius is None else radius, refine=8, iters=3)
    if not np.isfinite(result).all():
        raise ValueError("Classical mean-reference produced nonfinite drift")
    return result.astype(np.float32)
