"""A global affine supplement to Gated-DC's local matching trajectory.

No angle, morphology label or GT enters this module. The final addition lies
exactly in the centered linear subspace; it cannot alter the base trajectory's
nonlinear residual for fixed base weights. Joint training can still change it.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import center, normalize
from .vendor.models_v5 import GatedV5


def linear_coefficient(trajectory):
    """End-to-end coefficient on y in [-.5,.5], with intercept removed."""
    if trajectory.shape[-1] < 2:
        raise ValueError('A linear trajectory requires at least two rows')
    y = torch.linspace(-.5, .5, trajectory.shape[-1], device=trajectory.device)
    return (center(trajectory) * y).sum(-1, keepdim=True) / y.square().sum()


class GlobalTrend(nn.Module):
    def __init__(self, spatial_bins=(1, 2, 4, 8), use_pitch=True, scale_nm=10.):
        super().__init__()
        self.spatial_bins = tuple(spatial_bins)
        if not self.spatial_bins or any(type(n) is not int or n < 1 for n in self.spatial_bins):
            raise ValueError('trend spatial_bins must be positive integers')
        if scale_nm <= 0:
            raise ValueError('trend scale_nm must be positive')
        self.use_pitch, self.scale_nm = use_pitch, scale_nm
        layers = []
        previous = 3
        for channels, kernel in [(16, 5), (24, 3), (32, 3)]:
            layers.extend((nn.Conv2d(previous, channels, kernel, stride=2, padding=kernel // 2),
                           nn.GroupNorm(8, channels), nn.GELU()))
            previous = channels
        self.encoder = nn.Sequential(*layers)
        # Five metadata values: current trend, log pitch x/y, log shape x/y.
        inputs = 32 * sum(n * n for n in self.spatial_bins) + 5
        self.readout = nn.Sequential(nn.Linear(inputs, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, raw, pitch, base):
        z, _ = normalize(raw)
        gx = F.pad(z[..., 1:] - z[..., :-1], (0, 1))
        inputs = torch.cat((z, z - z.mean(-1, keepdim=True), gx), 1)
        features = self.encoder(inputs)
        spatial = torch.cat([F.adaptive_avg_pool2d(features, (n, n)).flatten(1)
                             for n in self.spatial_bins], 1).float()
        pitch = pitch.float().clamp_min(1e-6)
        coefficient = linear_coefficient(base)
        b, _, h, w = raw.shape
        if self.use_pitch:
            trend = coefficient * pitch[:, :1] / self.scale_nm
            log_pitch = pitch.log()
        else:
            # Pixel-domain ablation: physical pitch cannot enter learned features.
            trend = coefficient / self.scale_nm
            log_pitch = torch.zeros_like(pitch)
        shape = raw.new_tensor([h / 512., w / 512.]).float().log()[None].expand(b, -1)
        metadata = torch.cat((trend, log_pitch, shape), 1)
        correction = self.readout(torch.cat((spatial, metadata), 1)).float() * self.scale_nm
        return correction / pitch[:, :1] if self.use_pitch else correction


class GatedTrendDC(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # Keep all v1 state keys under network.* so a v1 checkpoint can be used
        # for an explicit compatibility check. Formal v2 runs start from scratch.
        self.network = GatedV5(channels=24, head_channels=64, encoder='context', matching='gated',
                               correlation_normalization='row', gate_mode='dynamic', row_context=True,
                               search_radius=cfg.get('search_radius', 64))
        self.trend = GlobalTrend(cfg.get('trend_spatial_bins', [1, 2, 4, 8]),
                                 cfg.get('trend_use_pitch', True), cfg.get('trend_scale_nm', 10.))

    def forward_components(self, raw, pitch):
        if raw.ndim != 4 or raw.shape[1] != 1:
            raise ValueError('Expected (batch,1,rows,cols) height maps')
        if pitch.shape != (len(raw), 2):
            raise ValueError('Expected pitch shape (batch,2)')
        base = self.network(raw)[-1]
        correction = self.trend(raw, pitch, base)
        y = torch.linspace(-.5, .5, raw.shape[2], device=raw.device)[None]
        return dict(base=base, correction_slope_px=correction,
                    prediction=center(base + correction * y))

    def forward(self, raw, pitch):
        return self.forward_components(raw, pitch)['prediction']
