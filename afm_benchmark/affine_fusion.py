"""Fuse affine estimates while preserving the frozen Gated-DC row residual."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .common import ROOT, restore_state, sha256
from .geometry import center, loss_terms, masked_mean, normalize, warp_rows
from .models import ClassicRegressor, GatedDC
from .trend import linear_coefficient


def load_pinned_v4(cfg, data_snapshot):
    path = ROOT / Path(cfg['v4_checkpoint'])
    digest = sha256(path)
    if digest != cfg['v4_checkpoint_sha256']:
        raise ValueError('V4 initialization differs from its pinned hash')
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state['config']['model']['architecture'] != 'gated_dc_v4' or state['data_snapshot'] != data_snapshot:
        raise ValueError('Expected a v4 checkpoint trained on these dataset manifests')
    provenance = dict(checkpoint=str(path), sha256=digest, step=state['step'],
                      seed=state['config']['seed'])
    return state['model'], provenance


def sparsemax(logits):
    ordered = logits.sort(dim=-1, descending=True).values
    ranks = torch.arange(1, logits.shape[-1] + 1, device=logits.device)
    shifted_sum = ordered.cumsum(-1) - 1
    support = (ordered * ranks > shifted_sum).sum(-1, keepdim=True)
    offset = shifted_sum.gather(-1, support - 1) / support
    return (logits - offset).clamp_min(0)


def shear_evidence(image, pitch):
    """Estimate end-to-end shear from the gradient tensor in physical units."""
    h, w = image.shape[-2:]
    # Keep the center crop away from warp padding and pool before differences.
    margin = w // 16
    image = image[..., margin:w - margin]
    scales = [s for s in (2, 4, 8) if h >= 2 * s and image.shape[-1] >= 2 * s]
    evidence, estimates = [], []
    pitch_ratio = (pitch[:, :1] / pitch[:, 1:2])[:, :, None, None]
    for scale in scales or [1]:
        z = F.avg_pool2d(image, scale)
        dx = z[..., 1:] - z[..., :-1]
        dy = z[..., 1:, :] - z[..., :-1, :]
        gx = (dx[:, :, :-1] + dx[:, :, 1:]) * .5
        gy = (dy[..., :-1] + dy[..., 1:]) * .5 * pitch_ratio
        xx = gx.square().mean((2, 3))
        yy = gy.square().mean((2, 3))
        xy = (gx * gy).mean((2, 3))
        energy = (xx + yy).clamp_min(1e-10)
        estimates.append(-xy / xx.clamp_min(1e-10) * (h - 1) * pitch[:, 1:2])
        evidence.append(torch.cat(((xx - yy) / energy, 2 * xy / energy, energy.log()), 1))
    # Reuse the coarsest available measurement for small maps.
    while len(estimates) < 3:
        estimates.append(estimates[-1])
        evidence.append(evidence[-1])
    return torch.cat(estimates, 1), torch.cat(evidence, 1)


class AffineFusionDC(nn.Module):
    checkpoint_full_state = True
    reports_acceptance = True
    training_term_names = ['fusion_rank', 'fusion_harm', 'fusion_nonanchor_weight']
    candidate_names = ('anchor', 'convnext', 'tensor', 'zero')

    def __init__(self, cfg):
        super().__init__()
        self.base = GatedDC(cfg)
        self.expert = ClassicRegressor(dict(architecture='convnext_tiny', pretrained=False))
        self.base.requires_grad_(False).eval()
        self.expert.requires_grad_(False).eval()
        self.slope_limit_nm = cfg.get('slope_limit_nm', 120.)
        self.rank_weight = cfg.get('rank_weight', .25)
        self.harm_weight = cfg.get('harm_weight', .5)
        self.anchor_log_prior = cfg.get('anchor_log_prior', 1.25)
        self.fusion = nn.Sequential(nn.Linear(26, 64), nn.LayerNorm(64), nn.GELU(),
                                    nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 4))
        nn.init.zeros_(self.fusion[-1].weight)
        with torch.no_grad():
            self.fusion[-1].bias.copy_(torch.tensor([1., 0., 0., 0.]))

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        self.expert.eval()
        return self

    def initialize_base(self, cfg, data_snapshot):
        provenance = {}
        for key, model, architecture in (('base', self.base, 'gated_dc'),
                                         ('expert', self.expert, 'convnext_tiny')):
            path = ROOT / Path(cfg[f'{key}_checkpoint'])
            digest = sha256(path)
            if digest != cfg[f'{key}_checkpoint_sha256']:
                raise ValueError(f'{key} checkpoint differs from its pinned hash')
            state = torch.load(path, map_location='cpu', weights_only=False)
            if state['config']['model']['architecture'] != architecture:
                raise ValueError(f'Expected {architecture} checkpoint for {key}')
            if state['data_snapshot'] != data_snapshot:
                raise ValueError(f'{key} dataset manifests differ from this run')
            restore_state(model, state['model'])
            provenance[key] = dict(checkpoint=str(path), sha256=digest, step=state['step'],
                                   seed=state['config']['seed'])
        return provenance

    @torch.no_grad()
    def _features(self, raw, pitch):
        base = center(self.base(raw, pitch))
        expert = center(self.expert(raw, pitch))
        x_pitch = pitch[:, :1]
        h, w = raw.shape[-2:]
        y = torch.linspace(-.5, .5, h, device=raw.device)
        a_base, a_expert = linear_coefficient(base), linear_coefficient(expert)
        base_residual = base - a_base * y
        expert_residual = expert - a_expert * y
        z, scale = normalize(raw)
        tensor_slope, tensor_features = shear_evidence(warp_rows(z, base_residual), pitch)
        lim = self.slope_limit_nm
        slopes = torch.cat((a_base * x_pitch, (a_expert * x_pitch).clamp(-lim, lim),
                            tensor_slope.median(1, keepdim=True).values.clamp(-lim, lim),
                            torch.zeros_like(a_base)), 1)
        extents = pitch * raw.new_tensor([w, h]).float()[None]
        residuals = torch.stack((base_residual, expert_residual), 1) * x_pitch[:, :, None]
        residual_size = residuals.square().mean(-1).sqrt()
        steps = residuals[:, :, 1:] - residuals[:, :, :-1]
        step_size = steps.abs().mean(-1)
        features = torch.cat((slopes / 25., (tensor_slope / 25.).clamp(-8., 8.), tensor_features,
                              pitch.log(), (extents / 1000.).log(), residual_size.log1p(),
                              step_size.log1p(), scale.flatten(1).log(),
                              (residual_size[:, :1] - residual_size[:, 1:]) / 10.), 1)
        return base, slopes, features, y

    def forward_components(self, raw, pitch):
        pitch = pitch.float().clamp_min(1e-6)
        base, slopes, features, y = self._features(raw, pitch)
        logits = self.fusion(features).float()
        weights = sparsemax(logits)
        correction = (weights * (slopes - slopes[:, :1])).sum(1, keepdim=True) / pitch[:, :1]
        return dict(base=base, logits=logits, weights=weights, slopes_nm=slopes,
                    prediction=base + correction * y, correction_slope_px=correction,
                    accepted=correction.ne(0), acceptance_probability=1 - weights[:, :1])

    def forward(self, raw, pitch):
        return self.forward_components(raw, pitch)['prediction']

    def training_objective(self, batch):
        raw, target, gt, mask, pitch = (batch[k] for k in ['raw', 'clean', 'dx', 'valid_mask', 'pitch'])
        parts = self.forward_components(raw, pitch)
        prediction = parts['prediction']
        total, terms = loss_terms(raw, target, gt, prediction, mask, pitch)
        _, scale = normalize(raw)
        with torch.no_grad():
            slopes = parts['slopes_nm']
            y = torch.linspace(-.5, .5, raw.shape[2], device=raw.device)
            offsets = (slopes - slopes[:, :1]) / pitch[:, :1]
            candidates = parts['base'][:, None] + offsets[:, :, None] * y
            candidate_mae = ((candidates - gt[:, None]) * pitch[:, :1, None]).abs().mean(-1)
            raw_mse = masked_mean(((raw - target) / scale).square(), mask)
            candidate_mse = torch.stack([
                masked_mean(((warp_rows(raw, trajectory) - target) / scale).square(), mask)
                for trajectory in candidates.unbind(1)
            ], 1)
            # Match the validation harm definition: worse than the uncorrected scan.
            raw_rmse = (raw_mse + 1e-8).sqrt()
            candidate_rmse = (candidate_mse + 1e-8).sqrt()
            cost = candidate_mae / 10. + .5 * candidate_rmse
            cost += (candidate_rmse / raw_rmse[:, None] - 1.).clamp_min(0.)
            ranking_logits = -cost / .2
            # Require a meaningful advantage to displace the anchor in a near tie.
            ranking_logits[:, 0] += self.anchor_log_prior
            preference = ranking_logits.softmax(1)
        ranking = -(preference * parts['logits'].log_softmax(1)).sum(1).mean()
        final_mse = masked_mean(((warp_rows(raw, prediction) - target) / scale).square(), mask)
        harm = ((final_mse + 1e-8).sqrt() / raw_rmse - 1.).clamp_min(0.).mean()
        total = total + self.rank_weight * ranking + self.harm_weight * harm
        terms.update(fusion_rank=ranking, fusion_harm=harm,
                     fusion_nonanchor_weight=parts['acceptance_probability'].mean())
        return total, terms
