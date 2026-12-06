"""Geometry-aware adapter with supervised gain/risk estimates and a v1 fallback."""
import torch
from torch import nn
from torch.nn import functional as F

from .affine_fusion import AffineFusionDC, load_pinned_v4, sparsemax
from .geometry import center, loss_terms, masked_mean, normalize, remove_row_means, warp_rows
from .native_geometry import augment_training, resize_scan, row_basis, without_affine_or_parity
from .trend import linear_coefficient


def local_shear(raw, pitch, limit_nm):
    """Robust shear from local gradient moments with two-directional support."""
    z = F.avg_pool2d(raw.float(), 3, stride=2)
    dx = z[..., 1:] - z[..., :-1]
    dy = z[..., 1:, :] - z[..., :-1, :]
    gx = .5 * (dx[..., 1:, :] + dx[..., :-1, :])
    gy = .5 * (dy[..., 1:] + dy[..., :-1]) * (pitch[:, :1] / pitch[:, 1:])[:, :, None, None]
    xx, yy, xy = F.adaptive_avg_pool2d(torch.cat((gx.square(), gy.square(), gx * gy), 1),
                                      (4, 4)).flatten(2).unbind(1)
    total = (xx + yy).clamp_min(1e-10)
    isotropy = (4 * (xx * yy - xy.square()) / total.square()).clamp(0, 1)
    slopes = -xy / xx.clamp_min(1e-10) * (raw.shape[-2] - 1) * pitch[:, 1:2]
    slopes = slopes.clamp(-limit_nm, limit_nm)
    weights = isotropy.pow(4) * (total / total.amax(1, keepdim=True)).sqrt()
    ordered, index = slopes.sort(1)
    ordered_weights = weights.gather(1, index)
    weight_sum = weights.sum(1, keepdim=True)
    median_index = (ordered_weights.cumsum(1) < .5 * weight_sum).sum(1, keepdim=True)
    estimate = ordered.gather(1, median_index)
    estimate = torch.where(weight_sum > 1e-5, estimate, torch.zeros_like(estimate))
    spread = (weights * (slopes - estimate).abs()).sum(1, keepdim=True) / weight_sum.clamp_min(1e-5)
    return torch.cat((estimate, weight_sum / 16, spread), 1)


class ResidualHead(nn.Module):
    def __init__(self, limit_nm):
        super().__init__()
        self.limit_nm = limit_nm
        self.net = nn.Sequential(nn.Conv1d(27, 48, 5, padding=2), nn.GroupNorm(8, 48), nn.GELU(),
                                 nn.Conv1d(48, 48, 5, dilation=4, padding=8), nn.GELU(),
                                 nn.Conv1d(48, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, image, residual, pitch, axis):
        rows = image.shape[-2]
        pooled = F.adaptive_avg_pool2d(remove_row_means(image), (rows, 8))[:, 0].transpose(1, 2)
        features = [pooled]
        for distance_nm in (16., 64.):
            offset = distance_nm / pitch[:, 1:2] * (2 / (rows - 1))
            pair = []
            for direction in (-1, 1):
                coordinates = 2 * axis[None] + direction * offset
                grid = torch.stack((coordinates, torch.zeros_like(coordinates)), -1)[:, None]
                pair.append(F.grid_sample(pooled[:, :, None].float(), grid, padding_mode='border',
                                          align_corners=True)[:, :, 0])
            features.append((pair[0] + pair[1]) * .5 - pooled)
        metadata = torch.cat((residual[:, None] * pitch[:, :1, None] / 10.,
                              pitch.log()[:, :, None].expand(-1, -1, rows)), 1)
        predicted = self.net(torch.cat((*features, metadata), 1))[:, 0].float().tanh() * self.limit_nm
        smoothed = F.avg_pool1d(F.pad(predicted[:, None], (2, 2), mode='replicate'), 5, stride=1)[:, 0]
        return without_affine_or_parity(smoothed)


def choose_scale(worst_gain, risk, support, threshold, min_gain):
    """Prioritize measured image/trajectory gains, with exact fallback."""
    usable = (worst_gain > min_gain).all(-1) & (risk <= threshold) & support
    # For eligible proposals, rank by the weaker of the two expected gains.
    score = worst_gain.amin(-1).masked_fill(~usable, -1.)
    best = score.argmax(1, keepdim=True)
    scale = worst_gain.new_tensor([.5, 1.])[best]
    return scale * usable.gather(1, best)


class NativeAdapterDC(AffineFusionDC):
    checkpoint_full_state = True
    training_term_names = ['v5_candidate', 'v5_gain', 'v5_risk', 'v5_excess_raw',
                           'v5_excess_anchor', 'v5_residual', 'v5_scale']

    def __init__(self, cfg):
        super().__init__(cfg)
        self.fusion.requires_grad_(False)
        self.canonical = cfg['canonical_grid']
        self.copper = cfg.get('copper', False)
        self.augmentation = cfg['native_augmentation']
        self.support = cfg['geometry_support']
        self.risk_ceiling = cfg.get('risk_ceiling', .25)
        self.min_gain = cfg.get('minimum_gain', .001)
        if self.copper:
            self.candidate_names = (*self.candidate_names, 'local_shear')
        inputs = 26 + 5 + (3 if self.copper else 0)
        self.logit_delta = nn.Sequential(nn.Linear(inputs, 64), nn.GELU(),
                                         nn.Linear(64, len(self.candidate_names)))
        self.gate = nn.Sequential(nn.Linear(inputs + 4, 64), nn.LayerNorm(64), nn.GELU(),
                                  nn.Linear(64, 6))
        for head in (self.logit_delta, self.gate):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.residual = ResidualHead(cfg.get('residual_limit_nm', 40.)) if cfg.get('wander') else None

    def initialize_base(self, cfg, data_snapshot):
        weights, provenance = load_pinned_v4(cfg, data_snapshot)
        missing, extra = self.load_state_dict(weights, strict=False)
        if extra or any(not key.startswith(('logit_delta.', 'gate.', 'residual.')) for key in missing):
            raise ValueError('Incomplete v4 initialization')
        return provenance

    def forward_components(self, raw, pitch):
        pitch = pitch.float().clamp_min(1e-6)
        h, w = raw.shape[-2:]
        axis, parity = row_basis(h, raw.device)
        ratio = pitch[:, 1:2] / pitch[:, :1]
        h_min, h_max = self.support['height']
        w_min, w_max = self.support['width']
        ratio_min, ratio_max = self.support['pitch_ratio']
        inside = ratio.ge(ratio_min) & ratio.le(ratio_max) & (h_min <= h <= h_max and w_min <= w <= w_max)
        with torch.no_grad():
            if self.canonical and (h, w) != (512, 512):
                view, view_pitch = resize_scan(raw, pitch, (512, 512))
                _, slopes, prior_features, _ = self._features(view, view_pitch)
                base = center(self.base(raw, pitch))
            else:
                base, slopes, prior_features, _ = self._features(raw, pitch)
            prior = self.fusion(prior_features).float()
            a_base = linear_coefficient(base)
            residual = base - a_base * axis
            slopes = torch.cat((a_base * pitch[:, :1], slopes[:, 1:]), 1)
            parity_nm = (residual * parity).sum(1, keepdim=True) / parity.square().sum().clamp_min(1e-8) * pitch[:, :1]
            size = pitch.new_tensor([h / 512, w / 512]).log().expand(len(raw), -1)
            features = torch.cat((prior_features, a_base * pitch[:, :1] / 25.,
                                  ratio.log(), size, parity_nm.abs()), 1)
            if self.copper or self.residual is not None:
                z, _ = normalize(raw)
                corrected = warp_rows(z, residual)
            if self.copper:
                estimate = local_shear(corrected, pitch, self.slope_limit_nm)
                prior = F.pad(prior, (0, 1), value=-1.)
                slopes = torch.cat((slopes, estimate[:, :1]), 1)
                features = torch.cat((features, estimate / estimate.new_tensor([25., 1., 25.])), 1)
        weights = sparsemax(prior + self.logit_delta(features).float())
        slope_nm = (weights * (slopes - slopes[:, :1])).sum(1, keepdim=True)
        residual_nm = self.residual(corrected, residual, pitch, axis) if self.residual is not None else torch.zeros_like(base)
        candidate_delta = (slope_nm * axis + residual_nm) / pitch[:, :1]
        gate_inputs = torch.cat((features, slope_nm.detach() / 25.,
                                 residual_nm.detach().abs().mean(1, keepdim=True) / 10.,
                                 weights[:, :1].detach(), weights[:, 1:2].detach()), 1)
        safety = self.gate(gate_inputs).float().reshape(-1, 2, 3)
        gain, risk_logit = safety[:, :, :2], safety[:, :, 2]
        scale = choose_scale(gain, risk_logit.sigmoid(), inside, self.risk_ceiling, self.min_gain)
        accepted = scale.ne(0)
        prediction = torch.where(accepted, base + scale * candidate_delta, base)
        correction = torch.where(accepted, scale * slope_nm / pitch[:, :1], 0.)
        return dict(base=base, prediction=prediction, weights=weights,
                    accepted=accepted, acceptance_probability=scale,
                    correction_slope_px=correction, inside=inside,
                    gain=gain, risk_logit=risk_logit, candidate_delta=candidate_delta,
                    residual_nm=residual_nm)

    def training_objective(self, batch):
        batch, level_rows = augment_training(batch, self.augmentation)
        raw, target, gt, mask, pitch = (batch[k] for k in ('raw', 'clean', 'dx', 'valid_mask', 'pitch'))
        parts = self.forward_components(raw, pitch)
        base = parts['base']
        proposal = base + parts['candidate_delta']
        loss, terms = loss_terms(raw, target, gt, proposal, mask, pitch, level_rows)
        _, height_scale = normalize(raw)
        target = remove_row_means(target) if level_rows else target

        def image_error(corrected):
            if level_rows:
                corrected = remove_row_means(corrected)
            return (masked_mean(((corrected - target) / height_scale).square(), mask) + 1e-8).sqrt()

        def dx_error(trajectory):
            return ((trajectory - gt) * pitch[:, :1]).abs().mean(1) / 10.

        raw_error = image_error(raw)
        base_error = image_error(warp_rows(raw, base))
        proposed_rmse = image_error(warp_rows(raw, proposal))
        proposed_dx = dx_error(proposal)
        with torch.no_grad():
            half = base + .5 * parts['candidate_delta']
            base_dx = dx_error(base)
            candidate_dx = torch.stack((dx_error(half), proposed_dx), 1)
            candidate_rmse = torch.stack((image_error(warp_rows(raw, half)), proposed_rmse), 1)
            target_gain = torch.stack((base_dx[:, None] - candidate_dx, base_error[:, None] - candidate_rmse), -1)
            worse_base = (candidate_rmse > base_error[:, None] + 1e-4) | (candidate_dx > base_dx[:, None] + 1e-4)
            worse_raw = candidate_rmse > raw_error[:, None] + 1e-4
            risk_target = (worse_base | worse_raw).float()
        gain_loss = F.smooth_l1_loss(parts['gain'], target_gain, beta=.05)
        risk_loss = F.binary_cross_entropy_with_logits(parts['risk_logit'], risk_target)
        raw_excess = (proposed_rmse - raw_error).relu().mean()
        anchor_excess = (proposed_rmse - base_error).relu().mean() + (proposed_dx - base_dx).relu().mean()
        residual_loss = loss.new_zeros(())
        if self.residual is not None:
            desired = without_affine_or_parity((gt - base) * pitch[:, :1])
            residual_loss = F.smooth_l1_loss(parts['residual_nm'] / 10., desired / 10.)
        total = loss + gain_loss + .25 * risk_loss + raw_excess + anchor_excess + .25 * residual_loss
        terms.update(v5_candidate=loss, v5_gain=gain_loss, v5_risk=risk_loss, v5_excess_raw=raw_excess,
                     v5_excess_anchor=anchor_excess, v5_residual=residual_loss,
                     v5_scale=parts['acceptance_probability'].mean())
        return total, terms
