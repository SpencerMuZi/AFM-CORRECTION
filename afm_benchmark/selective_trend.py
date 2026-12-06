"""Frozen Gated-DC anchor with a supervised, selective affine adapter.

Ideas adapted from ControlNet (frozen anchor / zero initialization) and
SelectiveNet (selection plus all-sample auxiliary learning). This is not a
reproduction of either paper and does not certify unseen-image risk.
"""
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import center, loss_terms, masked_mean, normalize, warp_rows
from .trend import GlobalTrend, linear_coefficient
from .vendor.models_v5 import GatedV5


class SelectiveTrend(GlobalTrend):
    def __init__(self, cfg):
        super().__init__(cfg.get('trend_spatial_bins', [1, 2, 4, 8]), True,
                         cfg.get('trend_scale_nm', 10.))
        self.readout[-1] = nn.Linear(64, 2)
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        self.readout[-1].bias.data[1] = math.log(.1 / .9)

    def forward(self, raw, pitch, base):
        z, _ = normalize(raw)
        gx = F.pad(z[..., 1:] - z[..., :-1], (0, 1))
        features = self.encoder(torch.cat((z, z - z.mean(-1, keepdim=True), gx), 1))
        spatial = torch.cat([F.adaptive_avg_pool2d(features, (n, n)).flatten(1)
                             for n in self.spatial_bins], 1).float()
        pitch = pitch.float().clamp_min(1e-6)
        coefficient = linear_coefficient(base.detach()) * pitch[:, :1] / self.scale_nm
        _, _, h, w = raw.shape
        shape = raw.new_tensor([h / 512., w / 512.]).float().log()[None].expand(len(raw), -1)
        metadata = torch.cat((coefficient, pitch.log(), shape), 1)
        output = self.readout(torch.cat((spatial, metadata), 1)).float()
        return output[:, :1] * self.scale_nm / pitch[:, :1], output[:, 1:]


class SelectiveGatedDC(nn.Module):
    # Frozen weights are essential inference state, not externally re-downloaded.
    checkpoint_full_state = True
    reports_acceptance = True
    training_term_names = ['slope_aux', 'gate_bce', 'excess_dx', 'excess_image',
                           'acceptance', 'oracle_acceptance']

    def __init__(self, cfg):
        super().__init__()
        self.spec = dict(cfg)
        self.freeze_base = cfg.get('freeze_base', True)
        self.selective = cfg.get('selective', True)
        self.threshold = cfg.get('acceptance_threshold', .5)
        if not 0 < self.threshold < 1:
            raise ValueError('acceptance_threshold must be between zero and one')
        self.network = GatedV5(channels=24, head_channels=64, encoder='context', matching='gated',
                               correlation_normalization='row', gate_mode='dynamic', row_context=True,
                               search_radius=cfg.get('search_radius', 64))
        self.trend = SelectiveTrend(cfg)
        if self.freeze_base:
            self.network.requires_grad_(False)
            self.network.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_base:
            self.network.eval()
        return self

    def initialize_base(self, cfg, data_snapshot):
        """Training initialization only. Restoring v3 needs no external v1 file."""
        from .common import ROOT, sha256
        path = Path(cfg['base_checkpoint'])
        path = path if path.is_absolute() else ROOT / path
        digest = sha256(path)
        if digest != cfg['base_checkpoint_sha256']:
            raise ValueError('v1 anchor checkpoint hash differs from the pinned configuration')
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state['config']['model']['architecture'] != 'gated_dc':
            raise ValueError('v3 anchor must be the v1 Gated-DC model')
        if state['data_snapshot'] != data_snapshot:
            raise ValueError('Anchor dataset manifests differ from this run')
        weights = {k.removeprefix('network.'): v for k, v in state['model'].items() if k.startswith('network.')}
        self.network.load_state_dict(weights, strict=True)
        status = path.parent / 'status.json'
        import json
        completed = json.loads(status.read_text()) if status.exists() else {}
        return dict(checkpoint=str(path), checkpoint_sha256=digest, selected_step=state['step'],
                    base_seed=state['config']['seed'], executed_base_updates=completed.get('step'),
                    freeze_base=self.freeze_base, adapter_initialization='random encoder, zero slope, gate probability 0.1')

    def forward_components(self, raw, pitch):
        if raw.ndim != 4 or raw.shape[1] != 1 or pitch.shape != (len(raw), 2):
            raise ValueError('Expected raw (B,1,H,W) and pitch (B,2)')
        if self.freeze_base:
            with torch.no_grad():
                base = self.network(raw)[-1]
        else:
            base = self.network(raw)[-1]
        candidate, logit = self.trend(raw, pitch, base)
        probability = logit.sigmoid()
        # Identical hard decision in train and inference; BCE learns selection.
        # Candidate auxiliary loss learns even when every decision is rejection.
        accepted = (probability >= self.threshold) if self.selective else torch.ones_like(probability, dtype=torch.bool)
        correction = candidate * accepted.float()
        y = torch.linspace(-.5, .5, raw.shape[2], device=raw.device)[None]
        return dict(base=base, candidate_slope_px=candidate, gate_logit=logit,
                    acceptance_probability=probability, accepted=accepted,
                    correction_slope_px=correction, prediction=center(base + correction * y))

    def forward(self, raw, pitch):
        return self.forward_components(raw, pitch)['prediction']

    def training_objective(self, batch):
        raw, target, gt, mask, pitch = [batch[k] for k in ['raw', 'clean', 'dx', 'valid_mask', 'pitch']]
        parts = self.forward_components(raw, pitch)
        total, terms = loss_terms(raw, target, gt, parts['prediction'], mask, pitch)
        pitch_x = pitch[:, :1].float()
        base = parts['base'].detach()
        y = torch.linspace(-.5, .5, raw.shape[2], device=raw.device)[None]
        candidate = center(base + parts['candidate_slope_px'] * y)
        desired = linear_coefficient(gt.float() - base) * pitch_x
        proposed = parts['candidate_slope_px'] * pitch_x
        slope_aux = F.smooth_l1_loss(proposed / 10., desired / 10.)
        base_dx = ((base - gt.float()) * pitch_x).abs().mean(1)
        candidate_dx = ((candidate - gt.float()) * pitch_x).abs().mean(1)
        final_dx = ((parts['prediction'] - gt.float()) * pitch_x).abs().mean(1)
        _, scale = normalize(raw)
        base_mse = masked_mean(((warp_rows(raw, base) - target.float()) / scale).square(), mask)
        candidate_mse = masked_mean(((warp_rows(raw, candidate) - target.float()) / scale).square(), mask)
        final_mse = masked_mean(((warp_rows(raw, parts['prediction']) - target.float()) / scale).square(), mask)
        with torch.no_grad():
            useful = ((candidate_dx < base_dx - self.spec.get('gate_min_gain_nm', .01)) &
                      (candidate_mse <= base_mse)).float()
        gate_bce = F.binary_cross_entropy_with_logits(parts['gate_logit'][:, 0], useful)
        excess_dx = (final_dx - base_dx.detach()).clamp_min(0).mean() / 10.
        excess_image = ((final_mse + 1e-12).sqrt() - (base_mse.detach() + 1e-12).sqrt()).clamp_min(0).mean()
        total = total + self.spec.get('slope_aux_weight', .5) * slope_aux
        total = total + self.spec.get('gate_bce_weight', .1) * gate_bce
        total = total + self.spec.get('excess_weight', 1.) * (excess_dx + excess_image)
        terms.update(slope_aux=slope_aux, gate_bce=gate_bce, excess_dx=excess_dx, excess_image=excess_image,
                     acceptance=parts['accepted'].float().mean(), oracle_acceptance=useful.mean())
        return total, terms
