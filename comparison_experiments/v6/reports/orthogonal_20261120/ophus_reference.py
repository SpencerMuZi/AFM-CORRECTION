"""Ophus initialization with two-axis peak indexing and the published refinement."""
import importlib

import numpy as np
from scipy.fft import irfft2, rfft2

from scanning_drift_corr.SPmerge01linear import _get_initial_alignment, _shift_origins
from scanning_drift_corr.SPmerge02 import SPmerge02
from scanning_drift_corr.SPmerge03 import SPmerge03
from scanning_drift_corr.sMerge import sMerge
from scanning_drift_corr.tools import _hanning_weight, apply_KDE


def nominal_origins(n, shape, directions):
    row, col = (np.asarray(shape) - n) / 2
    i = np.arange(n)
    first_pixels = np.array([[row + i, np.full(n, col)],
                             [np.full(n, row + n - 1), col + i]])
    # Both the port's splatting and line optimizer index the first pixel at t=1.
    return first_pixels - directions[:, :, None]


def axial_trial(scan, rows, cols, shape, sigma):
    """Bilinear splat an axis-parallel scan and apply Ophus' normalised KDE."""
    n = scan.shape[1]
    h, w = shape
    r, c = np.floor(rows).astype(int), np.floor(cols).astype(int)
    wy, wx = rows - r, cols - c
    if r.min() < 0 or r.max() + 1 >= h or c.min() < 0 or c.max() + n >= w:
        raise ValueError('Linear search exceeded the padded canvas')
    signal = np.zeros(shape)
    density = np.zeros(shape)
    for i, (y, x) in enumerate(zip(r, c)):
        row = scan[i]
        low, high = 1. - wx[i], wx[i]
        horizontal = np.zeros(n + 1)
        horizontal[:-1] = low * row
        horizontal[1:] += high * row
        weight = np.ones(n + 1)
        weight[0], weight[-1] = low, high
        sy = slice(y, y + 2)
        sx = slice(x, x + n + 1)
        y_weight = np.array([1. - wy[i], wy[i]])[:, None]
        signal[sy, sx] += y_weight * horizontal
        density[sy, sx] += y_weight * weight
    signal = apply_KDE(signal, sigma)
    density = apply_KDE(density, sigma)
    np.divide(signal, density, out=signal, where=density > 0)
    return signal


def correlation_peak(first, second, window):
    cross_power = rfft2(first * window) * rfft2(second * window).conj()
    amplitude = np.sqrt(np.abs(cross_power))
    np.divide(cross_power, amplitude, out=cross_power, where=amplitude > 0)
    return float(irfft2(cross_power, s=first.shape).max())


def linear_search(state, half_range, iterations):
    n = state.nr
    window = _hanning_weight(n, n, state.imageSize - state.img_shape)
    start = (state.imageSize - n) / 2
    index = np.arange(n)
    progress = np.linspace(-.5, .5, n)
    a, b = state.scanLines
    # Transpose B in world coordinates so its native fast lines can be splatted
    # along columns using the same triangular interpolation kernel as A.
    b = b[:, ::-1]
    x = y = np.linspace(-half_range, half_range, 9) * n
    refinement = np.linspace(-.5, .5, len(x))
    for iteration in range(iterations):
        scores = np.empty((len(x), len(y)))
        for i, shift_row in enumerate(x):
            for j, shift_col in enumerate(y):
                dr = shift_row * progress
                dc = shift_col * progress
                trial_a = axial_trial(a, start[0] + index + dr, start[1] + dc,
                                      state.imageSize, state.KDEsigma)
                trial_b = axial_trial(b, start[1] + index + dc, start[0] + dr,
                                      state.imageSize[::-1], state.KDEsigma).T
                scores[i, j] = correlation_peak(trial_a, trial_b, window)
        peak_row, peak_col = np.unravel_index(scores.argmax(), scores.shape)
        best = np.array([x[peak_row], y[peak_col]])
        if iteration + 1 < iterations:
            x = best[0] + (x[1] - x[0]) * refinement
            y = best[1] + (y[1] - y[0]) * refinement
    return best, progress


def batched_line_refinement(state, step_sizes, scan, ordered, offsets, normal, projected,
                            reference, ref_shape, step_reduction, moved):
    """Batch the port's five trial positions per line against the same fixed reference."""
    lead = np.arange(1, state.nc + 1) * state.scanDir[scan, :, None]
    origins = state.scanOr[scan].T
    steps = step_sizes[scan]
    if ordered:
        lower = np.r_[-np.inf, projected[:-1]]
        upper = np.r_[projected[1:], np.inf]
    for start in range(0, state.nr, 16):
        lines = slice(start, start + 16)
        candidates = origins[lines, :, None] + offsets * steps[lines, None, None]
        if ordered:
            position = normal[0] * candidates[:, 0] + normal[1] * candidates[:, 1]
            lo, hi = lower[lines, None], upper[lines, None]
            correction = np.where(position < lo, lo - position, np.where(position > hi, hi - position, 0.))
            candidates += normal[:, None] * correction[:, None]
        r = np.clip(candidates[:, 0, :, None] + lead[0], 0, state.imageSize[0] - 2)
        c = np.clip(candidates[:, 1, :, None] + lead[1], 0, state.imageSize[1] - 2)
        ri, ci = r.astype(int), c.astype(int)
        fr, fc = r - ri, c - ci
        stride = ref_shape[-1]
        index = ri * stride + ci
        prediction = (reference[index] * (1 - fr) * (1 - fc)
                      + reference[index + stride] * fr * (1 - fc)
                      + reference[index + 1] * (1 - fr) * fc
                      + reference[index + stride + 1] * fr * fc)
        scores = np.abs(prediction - state.scanLines[scan, lines, None, :]).sum(axis=-1)
        for local, selected in enumerate(scores.argmin(axis=1)):
            row = start + local
            if selected:
                origin = candidates[local, :, selected]
                moved += np.linalg.norm(origin - origins[row])
                origins[row] = origin
            else:
                steps[row] *= step_reduction
    return moved


def refine(state, steps):
    module = importlib.import_module('scanning_drift_corr.SPmerge02_final')
    serial = module._serial_align
    module._serial_align = batched_line_refinement
    try:
        return SPmerge02(state, steps, 0, parallel=False, originWindowAverage=1.,
                         flagGlobalShift=True, flagPlot=False, flagReportProgress=False)
    finally:
        module._serial_align = serial


def solve_reference(raw_a, raw_b, steps, linear_steps, search):
    if raw_a.shape != raw_b.shape or raw_a.ndim != 2 or raw_a.shape[0] != raw_a.shape[1]:
        raise ValueError('A/B must be square rasters of equal size')
    state = sMerge([0., 90.], (raw_a, raw_b), paddingScale=1.5)
    state.scanDir[:] = np.rint(state.scanDir)
    state.scanOr[:] = nominal_origins(state.nr, state.imageSize, state.scanDir)
    best, progress = linear_search(state, search, linear_steps)
    state.xyLinearDrift = best
    _shift_origins(state, best[None, :, None] * progress[None, None, :])
    _shift_origins(state, _get_initial_alignment(state)[..., None])
    state = refine(state, steps)
    image, _, density = SPmerge03(state, upsampleFactor=2, flagDownsampleOutput=True, flagPlot=False)
    return dict(corrected_nm=image.astype(np.float32), density=density.astype(np.float32),
                scan_origins_px=state.scanOr, scan_directions=state.scanDir,
                linear_drift_px=best)
