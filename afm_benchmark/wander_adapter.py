"""Low-frequency residual on top of the frozen v4 trajectory."""
import torch
from torch import nn
from torch.nn import functional as F

from .affine_fusion import AffineFusionDC, load_pinned_v4
from .geometry import center, loss_terms, masked_mean, normalize, warp_rows
from .native_adapter import ResidualHead
from .native_geometry import row_basis, without_affine_or_parity
from .trend import linear_coefficient


class WanderAdapterDC(nn.Module):
    checkpoint_full_state = True
    reports_acceptance = True
    candidate_names = AffineFusionDC.candidate_names
    training_term_names = ['residual_aux', 'excess_anchor_dx', 'excess_anchor_height', 'excess_raw',
                           'residual_abs_nm']

    def __init__(self, cfg):
        super().__init__()
        self.anchor = AffineFusionDC(cfg).requires_grad_(False).eval()
        self.limit_nm = cfg['residual_limit_nm']
        if self.limit_nm <= 0:
            raise ValueError('residual_limit_nm must be positive')
        self.residual = ResidualHead(self.limit_nm)

    def train(self, mode=True):
        super().train(mode)
        self.anchor.eval()
        return self

    def initialize_base(self, cfg, data_snapshot):
        weights, provenance = load_pinned_v4(cfg, data_snapshot)
        self.anchor.load_state_dict(weights, strict=True)
        return provenance

    def forward_components(self, raw, pitch):
        pitch = pitch.float().clamp_min(1e-6)
        axis, parity = row_basis(raw.shape[-2], raw.device)
        with torch.no_grad():
            parts = self.anchor.forward_components(raw, pitch)
            anchor = parts['prediction']
            baseline_residual = anchor - linear_coefficient(anchor) * axis
            z, _ = normalize(raw)
            corrected = warp_rows(z, anchor)
        delta_nm = self.residual(corrected, baseline_residual, pitch, axis)
        # Rescale a complete scan together so the three projection constraints survive.
        correction_scale = self.limit_nm / delta_nm.abs().amax(1, keepdim=True).clamp_min(self.limit_nm)
        delta_nm = delta_nm * correction_scale
        prediction = anchor + delta_nm / pitch[:, :1]
        change_nm = (center(prediction) - center(anchor)) * pitch[:, :1]
        return dict(parts, prediction=prediction, v6_anchor=anchor, v6_delta_nm=delta_nm,
                    v6_residual_abs_nm=change_nm.abs().mean(1),
                    v6_slope_change_abs_nm=linear_coefficient(change_nm).abs()[:, 0],
                    v6_alternating_change_abs_nm=((change_nm * parity).sum(1) /
                                                   parity.square().sum().clamp_min(1e-8)).abs())

    def forward(self, raw, pitch):
        return self.forward_components(raw, pitch)['prediction']

    def training_objective(self, batch):
        raw, target, gt, mask, pitch = (batch[k] for k in ('raw', 'clean', 'dx', 'valid_mask', 'pitch'))
        parts = self.forward_components(raw, pitch)
        anchor, prediction = parts['v6_anchor'], parts['prediction']
        total, terms = loss_terms(raw, target, gt, prediction, mask, pitch)
        desired = without_affine_or_parity((gt - anchor) * pitch[:, :1])
        auxiliary = F.smooth_l1_loss(parts['v6_delta_nm'] / 10., desired / 10.)
        _, height_scale = normalize(raw)

        def image_error(image):
            return (masked_mean(((image - target) / height_scale).square(), mask) + 1e-8).sqrt()

        predicted_rmse = image_error(warp_rows(raw, prediction))
        excess_height = (predicted_rmse - image_error(warp_rows(raw, anchor))).relu().mean()
        excess_raw = (predicted_rmse - image_error(raw)).relu().mean()
        dx_change = (prediction - gt).abs().mean(1) - (anchor - gt).abs().mean(1)
        excess_dx = ((dx_change * pitch[:, 0] / 10.).relu()).mean()
        total = total + .5 * auxiliary + .5 * (excess_dx + excess_height + excess_raw)
        terms.update(residual_aux=auxiliary, excess_anchor_dx=excess_dx,
                     excess_anchor_height=excess_height, excess_raw=excess_raw,
                     residual_abs_nm=parts['v6_delta_nm'].abs().mean())
        return total, terms
