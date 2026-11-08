"""DriftNet: regress the per-row X drift of an AFM scan.

Rather than mapping image -> image, the network predicts the 180 numbers that
parameterise the XY-drift artefact; the correction itself is exact resampling.
That keeps feature sharpness untouched and means the network only has to judge
"how far is this row displaced relative to its neighbours", which does not
depend on the structure being periodic.

Shape of the computation, mirroring the classical estimator that validated on
the labelled pairs:
  * a shared 1D encoder turns each row into a feature sequence along x;
  * cost volumes correlate row i against row i+k over candidate shifts, for
    several k - small k is alias-free, large k is precise;
  * a dilated 1D network along the slow-scan axis integrates those into
    absolute shifts;
  * the features are warped by that estimate and the whole thing runs again,
    so the second pass sees near-aligned rows and only refines;
  * a third pass refines once more, and can optionally add a surface cost
    volume that also resolves the slow-axis displacement dy.

dy is off by default. Recovering it from a single scan needs either a
structure that varies along the slow axis (the production grating does not) or
a second scan rotated 90 degrees, which doubles acquisition time and was ruled
out. The machinery is kept intact behind `use_dy` for when that changes.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RowEncoder(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        def blk(i, o, d):
            return nn.Sequential(
                nn.Conv2d(i, o, (1, 5), padding=(0, 2 * d), dilation=(1, d)),
                nn.GroupNorm(4, o), nn.GELU())
        self.net = nn.Sequential(blk(1, ch, 1), blk(ch, ch, 2), blk(ch, ch, 4),
                                 nn.Conv2d(ch, ch, (1, 1)))

    def forward(self, x):
        return self.net(x)


def cost_volume(feat, ks, D):
    """Similarity between row i and row i+k at shifts -D..D, for each k.

    Done in the Fourier domain: one rfft of the whole feature map, then a
    complex product per k. That is ~6x faster than looping over shifts, since
    every lag falls out of a single inverse transform.

    Returns (B, len(ks) * (2D+1), R).
    """
    B, C, R, W = feat.shape
    f = F.normalize(feat, dim=1)
    n = 1 << (W + 2 * D - 1).bit_length()          # zero-pad -> linear, not circular
    Ff = torch.fft.rfft(f, n=n, dim=3)
    out = []
    for k in ks:
        prod = (Ff[:, :, :R - k] * Ff[:, :, k:].conj()).sum(1)     # (B,R-k,n/2+1)
        c = torch.fft.irfft(prod, n=n, dim=2) / (C * W)
        v = torch.cat([c[:, :, -D:], c[:, :, :D + 1]], 2).flip(2).transpose(1, 2)
        lo = k // 2                                # centre the pair on row i+k/2
        out.append(F.pad(v, (lo, k - lo)))
    return torch.cat(out, 1)


def cost_volume_2d(feat, dxs, dys):
    """corr(row i, the surface interpolated between rows i-1 and i+1).

    The reference at vertical offset dy is the linear interpolation of the two
    neighbouring rows evaluated at i+dy, which deliberately excludes row i -
    otherwise dy=0 would always win by self-match. Its peak therefore locates
    row i between its neighbours, i.e. the second difference of dy, which is
    the only part of dy that is observable at all.

    Returns (B, len(dys) * (2*dxs+1), R).
    """
    B, C, R, W = feat.shape
    D = dxs
    f = F.normalize(feat, dim=1)
    n = 1 << (W + 2 * D - 1).bit_length()
    Ff = torch.fft.rfft(f, n=n, dim=3)
    pad = F.pad(Ff, (0, 0, 1, 1))                  # zero rows outside the image
    Fprev, Fnext = pad[:, :, :-2], pad[:, :, 2:]
    out = []
    for dy in dys:                                  # FFT is linear: combine here
        Fref = (1 - dy) / 2 * Fprev + (1 + dy) / 2 * Fnext
        c = torch.fft.irfft((Ff * Fref.conj()).sum(1), n=n, dim=2) / (C * W)
        v = torch.cat([c[:, :, -D:], c[:, :, :D + 1]], 2).flip(2).transpose(1, 2)
        out.append(v)
    return torch.cat(out, 1)


def cost_volume_surface(feat, D, dys, radius=3, sigma=1.6):
    """corr(row i, the local surface rebuilt from the rows around it).

    The reference at vertical offset dy is a Gaussian-weighted blend of rows
    i-radius..i+radius with row i itself left out, evaluated at i+dy. Because
    the reference aggregates several rows it is an estimate of the surface in
    absolute coordinates, so the peak gives dy directly instead of a difference
    that would have to be integrated - and integrating local differences is
    what makes dy unrecoverable (a 0.05 px per-row error random-walks past the
    whole signal within 180 rows).

    Returns (B, len(dys) * (2D+1), R).
    """
    B, C, R, W = feat.shape
    f = F.normalize(feat, dim=1)
    n = 1 << (W + 2 * D - 1).bit_length()
    Ff = torch.fft.rfft(f, n=n, dim=3)

    pad = F.pad(Ff, (0, 0, radius, radius))
    ones = F.pad(torch.ones(1, 1, R, 1, device=feat.device, dtype=f.dtype),
                 (0, 0, radius, radius))
    us = [u for u in range(-radius, radius + 1) if u != 0]
    rows = {u: pad[:, :, radius + u:radius + u + R] for u in us}
    live = {u: ones[:, :, radius + u:radius + u + R] for u in us}

    out = []
    for dy in dys:
        acc, wsum = 0.0, 0.0
        for u in us:
            w = math.exp(-0.5 * ((u - dy) / sigma) ** 2)
            acc = acc + w * rows[u]
            wsum = wsum + w * live[u]
        ref = acc / wsum.clamp_min(1e-6)
        c = torch.fft.irfft((Ff * ref.conj()).sum(1), n=n, dim=2)
        # Parseval: normalise out the dy-dependent scale of the blended reference
        c = c / (ref.abs() ** 2).sum((1, 3)).sqrt().clamp_min(1e-6)[:, :, None]
        v = torch.cat([c[:, :, -D:], c[:, :, :D + 1]], 2).flip(2).transpose(1, 2)
        out.append(v)
    return torch.cat(out, 1)


class RowHead(nn.Module):
    """Dilated 1D net along the slow-scan axis: cost volume -> shift per row."""

    def __init__(self, cin, ch=96, nout=1, dilations=(1, 2, 4, 8, 16, 32, 64, 1)):
        super().__init__()
        layers = [nn.Conv1d(cin, ch, 5, padding=2), nn.GroupNorm(8, ch), nn.GELU()]
        for d in dilations:
            layers += [nn.Conv1d(ch, ch, 3, padding=d, dilation=d),
                       nn.GroupNorm(8, ch), nn.GELU()]
        self.body = nn.Sequential(*layers)
        self.out = nn.Conv1d(ch, nout, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        y = self.out(self.body(x))
        return y.squeeze(1) if y.shape[1] == 1 else y


def warp_rows(feat, shift):
    """Resample each row of `feat` by -shift[i] pixels (undo the drift)."""
    B, C, R, W = feat.shape
    xs = torch.arange(W, device=feat.device, dtype=feat.dtype)
    grid_x = (xs[None, None, :] + shift[:, :, None]) / (W - 1) * 2 - 1
    grid_y = (torch.arange(R, device=feat.device, dtype=feat.dtype)
              / (R - 1) * 2 - 1)[None, :, None].expand(B, R, W)
    grid = torch.stack([grid_x.expand(B, R, W), grid_y], -1)
    return F.grid_sample(feat, grid, mode="bilinear", padding_mode="border",
                         align_corners=True)


def _detrend(v):
    """Remove mean and linear trend along the row axis (the unobservable part)."""
    R = v.shape[-1]
    t = torch.linspace(-1, 1, R, device=v.device, dtype=v.dtype)
    v = v - v.mean(-1, keepdim=True)
    slope = (v * t).sum(-1, keepdim=True) / (t * t).sum()
    return v - slope * t


class DriftNet(nn.Module):
    """Predicts the per-row drift vector. Returns (dx stages, dy)."""

    def __init__(self, ch=32, D=6, ks1=(1, 2, 4), ks2=(1, 2, 4, 8, 16, 32, 64),
                 dys=(-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0),
                 dy_radius=3, dy_sigma=0.9, use_dy=False):
        super().__init__()
        self.D, self.ks1, self.ks2, self.dys = D, ks1, ks2, dys
        self.dy_radius, self.dy_sigma = dy_radius, dy_sigma
        self.use_dy = use_dy
        self.enc = RowEncoder(ch)
        self.head1 = RowHead(len(ks1) * (2 * D + 1))
        self.head2 = RowHead(len(ks2) * (2 * D + 1))
        cin3 = len(ks2) * (2 * D + 1)
        if use_dy:
            cin3 += len(dys) * (2 * D + 1)
        self.head3 = RowHead(cin3, nout=2 if use_dy else 1)

    def forward(self, x):
        """x: (B,1,R,W) row-demeaned, normalised raw.

        Returns (list of dx estimates, dy) - dx mean-centred, dy detrended.
        """
        f = self.enc(x)
        d1 = self.head1(cost_volume(f, self.ks1, self.D))
        d1 = d1 - d1.mean(1, keepdim=True)

        fw = warp_rows(f, d1)
        cv2 = cost_volume(fw, self.ks2, self.D)
        d2 = d1 + self.head2(cv2)
        d2 = d2 - d2.mean(1, keepdim=True)

        fw2 = warp_rows(f, d2)
        cv = cost_volume(fw2, self.ks2, self.D)
        if self.use_dy:
            cv = torch.cat([cv, cost_volume_surface(fw2, self.D, self.dys,
                                                    self.dy_radius,
                                                    self.dy_sigma)], 1)
        out = self.head3(cv)
        if self.use_dy:
            d3, dy = d2 + out[:, 0], _detrend(out[:, 1])
        else:
            d3, dy = d2 + out, None
        return [d1, d2, d3 - d3.mean(1, keepdim=True)], dy


def prep(raw):
    """raw (B,R,W) in nm -> normalised (B,1,R,W) network input."""
    x = raw - raw.mean(-1, keepdim=True)
    s = x.flatten(1).std(1).clamp_min(1e-6)[:, None, None]
    return (x / s).unsqueeze(1)
