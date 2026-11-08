"""Generative model of the per-row X-drift, fitted to the measured curves.

Decomposition suggested by the 68 real curves:
    drift(row) = creep + linear shear + 1/f wander + odd/even (FwBw) term
Sampling mixes a PCA basis learnt from the real curves with wider parametric
draws, so training data covers the real distribution without being trapped in
the 68 examples we happen to have.
"""
from __future__ import annotations

import numpy as np


class DriftSampler:
    def __init__(self, curves, n_pc=6, seed=0):
        c = np.asarray(curves, dtype=np.float64)
        self.n = c.shape[1]
        self.mean = c.mean(0)
        u, s, vt = np.linalg.svd(c - self.mean, full_matrices=False)
        self.basis = vt[:n_pc]                       # (n_pc, rows)
        self.coef_std = (u[:, :n_pc] * s[:n_pc]).std(0)
        t = np.arange(self.n)
        lin = np.array([np.polyfit(t, x, 1)[0] * (self.n - 1) for x in c])
        self.shear_std = lin.std()
        res = c - np.array([np.polyval(np.polyfit(t, x, 1), t) for x in c])
        self.wiggle_std = res.std(1).mean()
        self.rng = np.random.default_rng(seed)

    def _pink(self, rows, exponent=1.0):
        f = np.fft.rfftfreq(rows)
        f[0] = f[1]
        amp = f ** (-exponent)
        ph = self.rng.uniform(0, 2 * np.pi, len(f))
        x = np.fft.irfft(amp * np.exp(1j * ph), n=rows)
        return x / (x.std() + 1e-12)

    def sample_xy(self, rows, y_pitch_nm, scale=1.0):
        """Per-row (dx, dy) in pixels for a scan with the given slow-axis pitch.

        Physical drift is a 2D vector with no reason to prefer an axis, so dy is
        drawn in nanometres from the same distribution as dx and then converted
        to pixels - which makes it 5-7x smaller than dx, because the fast axis
        samples at ~1 nm/px and the slow axis at 4.9-7.2 nm/px.

        The two axes are sampled with a random correlation rho, because they
        need not be independent: one thermal gradient drives both, and scanner
        cross-talk couples a commanded X move into Y. rho spans [-1, 1] so
        training covers everything from fully coupled to anti-correlated.

        Only the second difference of dy is observable: a constant dy is a
        global translation and a linear dy is a slow-axis scale change,
        indistinguishable from the pitch itself. Both are therefore removed.
        """
        dx = self.sample(rows, scale)
        rho = self.rng.uniform(-1, 1)
        indep = self.sample(rows, scale)
        dy_nm = (rho * dx + np.sqrt(1 - rho ** 2) * indep) * self.rng.uniform(0.4, 1.6)
        dy = dy_nm / y_pitch_nm
        t = np.arange(rows)
        return dx, dy - np.polyval(np.polyfit(t, dy, 1), t)

    def sample(self, rows, scale=1.0):
        """One drift curve of `rows` samples, mean-centred, in pixels.

        `scale` widens the whole distribution for augmentation beyond what the
        68 real scans cover.
        """
        rng = self.rng
        t = np.linspace(0, 1, rows)

        # PCA-like component, resampled to the requested row count
        src = np.linspace(0, 1, self.n)
        coef = rng.normal(0, self.coef_std * scale)
        pca = np.interp(t, src, self.mean + coef @ self.basis)

        # explicit piezo creep: log relaxation over the first rows
        tau = rng.uniform(0.02, 0.35)
        creep = rng.normal(0, 6.0 * scale) * (1 - np.exp(-t / tau))

        shear = rng.normal(0, self.shear_std * scale) * (t - 0.5)
        wander = rng.normal(0, self.wiggle_std * scale) * self._pink(rows, rng.uniform(0.6, 1.6))
        fwbw = rng.normal(0, 0.4 * scale) * (-1.0) ** np.arange(rows)
        jitter = rng.normal(0, rng.uniform(0.02, 0.3) * scale, rows)

        d = pca + creep + shear + wander + fwbw + jitter
        return d - d.mean()


def load(npz_path, **kw):
    z = np.load(npz_path)
    return DriftSampler([z[k] for k in z.files], **kw)
