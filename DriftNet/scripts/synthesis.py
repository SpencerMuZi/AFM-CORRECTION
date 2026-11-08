"""Synthetic (clean structure -> raw) generator for training.

The point of the synthetic set is structural diversity: the real data is all
one ~97 nm grating, but the model has to survive the "more complicated
structures" NFI say are coming. So the structure generator deliberately covers
aperiodic, isolated, 2D and continuous topographies as well as gratings, and
real corrected scans are mixed in for authentic AFM texture and noise.

Forward model (all in nm, matching what was measured on the 68 real scans):
    raw = shear_x(structure, drift) + zdrift(row) + tilt(x, y) + dc + noise
"""
from __future__ import annotations

import glob
import warnings
import os

import numpy as np

# the logistic edge profiles overflow harmlessly for far-away pixels (exp -> inf,
# 1/(1+inf) -> 0, which is the intended value)
np.seterr(over="ignore")


# --------------------------------------------------------------------------
# clean structures
# --------------------------------------------------------------------------

def _smooth1d(x, sigma, rng):
    if sigma < 0.5:
        return x
    k = int(sigma * 4) | 1
    g = np.exp(-0.5 * ((np.arange(k) - k // 2) / sigma) ** 2)
    return np.convolve(x, g / g.sum(), mode="same")


def _rough_edges(prof, rows, rng, amp):
    """Give a 1D profile row-dependent edge roughness (line-edge roughness)."""
    n = len(prof)
    out = np.empty((rows, n))
    src = np.arange(n)
    for i in range(rows):
        j = rng.normal(0, amp) if amp > 0 else 0.0
        out[i] = np.interp(src + j, src, prof)
    return out


def grating(rows, cols, rng, aperiodic=False):
    depth = rng.uniform(5, 80)
    pitch = rng.uniform(25, 260)
    duty = rng.uniform(0.25, 0.75)
    slope = rng.uniform(0.5, 6.0)
    x = np.arange(cols)
    if aperiodic:
        edges = np.cumsum(rng.uniform(0.6, 1.4, int(cols / pitch) + 3) * pitch)
        edges -= rng.uniform(0, pitch)
        prof = np.ones(cols)
        for e in edges:
            w = pitch * duty * rng.uniform(0.6, 1.4)
            prof *= 1 / (1 + np.exp(-(np.abs(x - e) - w / 2) / slope))
        prof = 1 - prof
    else:
        ph = rng.uniform(0, pitch)
        u = ((x - ph) % pitch) / pitch
        prof = 1 / (1 + np.exp(-(np.abs(u - 0.5) - duty / 2) * pitch / slope))
    prof = prof / (np.ptp(prof) + 1e-9)
    img = _rough_edges(prof * depth, rows, rng, rng.uniform(0, 1.2))
    return img


def isolated(rows, cols, rng):
    """A few isolated lines / trenches on a flat field."""
    img = np.zeros((rows, cols))
    x = np.arange(cols)
    for _ in range(rng.integers(1, 6)):
        c = rng.uniform(0, cols)
        w = rng.uniform(8, 120)
        h = rng.uniform(-70, 70)
        s = rng.uniform(0.5, 5)
        img += h / (1 + np.exp((np.abs(x - c) - w / 2) / s))
    return _rough_edges(img[0], rows, rng, rng.uniform(0, 1.5))


def holes(rows, cols, rng):
    """2D contact-hole / pillar array."""
    px, py = rng.uniform(30, 200), rng.uniform(30, 200)
    r = rng.uniform(0.15, 0.4)
    depth = rng.uniform(5, 80)
    yy, xx = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    u = ((xx + rng.uniform(0, px)) % px) / px - 0.5
    v = ((yy + rng.uniform(0, py)) % py) / py - 0.5
    d = np.sqrt(u ** 2 + v ** 2)
    return -depth / (1 + np.exp((d - r) / 0.04))


def steps(rows, cols, rng):
    """Staircase / mesa topography."""
    n = rng.integers(2, 6)
    edges = np.sort(rng.uniform(0, cols, n))
    levels = np.cumsum(rng.normal(0, 25, n + 1))
    prof = np.full(cols, levels[0])
    x = np.arange(cols)
    for e, lv in zip(edges, levels[1:]):
        prof = np.where(x > e, lv, prof)
    prof = _smooth1d(prof, rng.uniform(0.5, 4), rng)
    return _rough_edges(prof, rows, rng, rng.uniform(0, 2.0))


def fractal(rows, cols, rng):
    """Continuous 1/f^beta surface - no edges at all, the hardest case."""
    beta = rng.uniform(1.2, 3.0)
    fy = np.fft.fftfreq(rows)[:, None]
    fx = np.fft.fftfreq(cols)[None, :]
    f = np.sqrt(fy ** 2 + fx ** 2)
    f[0, 0] = f[0, 1]
    amp = f ** (-beta / 2)
    ph = rng.uniform(0, 2 * np.pi, (rows, cols))
    z = np.real(np.fft.ifft2(amp * np.exp(1j * ph)))
    return z / (z.std() + 1e-12) * rng.uniform(3, 40)


class RealStructures:
    """Crops from the corrected real scans - authentic AFM texture and noise."""

    def __init__(self, tif_dir):
        import tifffile
        self.imgs = [tifffile.imread(p)
                     for p in sorted(glob.glob(os.path.join(tif_dir, "*.tif")))]

    def __call__(self, rows, cols, rng):
        a = self.imgs[rng.integers(len(self.imgs))]
        if a.shape[1] < cols:
            a = np.pad(a, ((0, 0), (0, cols - a.shape[1])), mode="reflect")
        x0 = rng.integers(0, a.shape[1] - cols + 1)
        out = np.array(a[:, x0:x0 + cols], dtype=np.float64)
        if rng.random() < 0.5:
            out = out[:, ::-1].copy()
        # stretch rows if a different row count is asked for
        if out.shape[0] != rows:
            src = np.linspace(0, out.shape[0] - 1, out.shape[0])
            dst = np.linspace(0, out.shape[0] - 1, rows)
            out = np.stack([np.interp(dst, src, out[:, j]) for j in range(cols)], 1)
        return out


GENERATORS = {
    "grating": (lambda r, c, g: grating(r, c, g, False), 0.24),
    "aperiodic": (lambda r, c, g: grating(r, c, g, True), 0.16),
    "isolated": (isolated, 0.14),
    "holes": (holes, 0.12),
    "steps": (steps, 0.12),
    "fractal": (fractal, 0.10),
}


# --------------------------------------------------------------------------
# forward model
# --------------------------------------------------------------------------

def shear_xy(img, dx, dy=None):
    """Sample row i of the surface at (y = i + dy[i], x + dx[i]).

    This is the XY-drift artefact: the tip is not where the controller thinks
    it is, so each slow-scan line reads the surface from a displaced position.
    """
    rows, cols = img.shape
    src = np.arange(cols)
    out = np.empty_like(img)
    for i in range(rows):
        if dy is None:
            row = img[i]
        else:
            y = np.clip(i + dy[i], 0, rows - 1)
            y0 = int(np.floor(y))
            y1 = min(y0 + 1, rows - 1)
            fr = y - y0
            row = (1 - fr) * img[y0] + fr * img[y1]
        out[i] = np.interp(src - dx[i], src, row)
    return out


def add_artifacts(clean, dx, rng, dy=None):
    rows, cols = clean.shape
    raw = shear_xy(clean, dx, dy)

    # Z drift: per-row baseline, smooth in the slow-scan direction
    f = np.fft.rfftfreq(rows); f[0] = f[1]
    ph = rng.uniform(0, 2 * np.pi, len(f))
    z = np.fft.irfft(f ** -rng.uniform(1.0, 2.2) * np.exp(1j * ph), n=rows)
    z = z / (z.std() + 1e-12) * rng.uniform(1, 60)
    raw += z[:, None]

    # tilt: low-order 2D polynomial
    yy, xx = np.meshgrid(np.linspace(-1, 1, rows), np.linspace(-1, 1, cols),
                         indexing="ij")
    raw += (rng.normal(0, 40) * yy + rng.normal(0, 8) * xx
            + rng.normal(0, 6) * yy ** 2 + rng.normal(0, 3) * xx ** 2
            + rng.normal(0, 4) * xx * yy)

    raw += rng.uniform(-2.7e3, -1.6e3)                       # DC baseline, nm
    raw += rng.normal(0, rng.uniform(0.05, 0.8), raw.shape)  # measurement noise
    return raw


class Synthesizer:
    def __init__(self, drift_sampler, real_structures=None, seed=0,
                 p_real=0.35, drift_scale=(0.5, 1.8), exclude=()):
        """`exclude` drops structure families from training, so held-out ones
        can measure generalisation to structure types never seen."""
        self.drift = drift_sampler
        self.real = real_structures
        self.p_real = p_real if real_structures is not None else 0.0
        self.drift_scale = drift_scale
        self.rng = np.random.default_rng(seed)
        keep = [(g, w) for k, (g, w) in GENERATORS.items() if k not in exclude]
        if not keep:
            raise ValueError("every structure family excluded")
        self.gens = [g for g, _ in keep]
        w = np.array([w for _, w in keep], dtype=float)
        self.gen_p = w / w.sum()

    def sample(self, rows=180, cols=384, y_pitch=None):
        rng = self.rng
        if rng.random() < self.p_real:
            clean = self.real(rows, cols, rng)
        else:
            clean = self.gens[rng.choice(len(self.gens), p=self.gen_p)](rows, cols, rng)
        clean = clean - clean.mean(1, keepdims=True)
        pitch = y_pitch if y_pitch is not None else rng.uniform(4.5, 7.5)
        dx, dy = self.drift.sample_xy(rows, pitch,
                                      scale=rng.uniform(*self.drift_scale))
        raw = add_artifacts(clean, dx, rng, dy)
        return raw, clean, dx, dy
