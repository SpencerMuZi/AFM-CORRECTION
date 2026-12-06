"""The v6 numerical architecture and Qwen single-view row regressors."""

import torch
from torch import nn

from afm_benchmark.affine_fusion import AffineFusionDC, shear_evidence, sparsemax
from afm_benchmark.geometry import center, normalize, warp_rows
from afm_benchmark.models import QwenRegressor, metadata_rows
from afm_benchmark.native_adapter import ResidualHead
from afm_benchmark.native_geometry import row_basis
from afm_benchmark.trend import linear_coefficient


def output_channels(decoder, axes):
    if axes == 2:
        decoder.out = nn.Conv1d(64, 2, 1)
        nn.init.zeros_(decoder.out.weight)
        nn.init.zeros_(decoder.out.bias)


class NumericV6(nn.Module):
    """Train the original v6 components on each fold using branch supervision."""

    checkpoint_full_state = True

    def __init__(self, cfg, axes):
        super().__init__()
        self.anchor = AffineFusionDC(cfg)
        self.anchor.requires_grad_(True)
        with torch.no_grad():
            self.anchor.fusion[-1].bias.mul_(0.25)
        self.residual = ResidualHead(cfg["residual_limit_nm"])
        self.limit = cfg["residual_limit_nm"]
        self.axes = axes
        output_channels(self.anchor.expert.decoder, axes)

    def train(self, mode=True):
        super().train(mode)
        self.anchor.base.train(mode)
        self.anchor.expert.train(mode)
        return self

    @torch.no_grad()
    def fusion_evidence(self, raw, pitch, base, expert, axis):
        x_pitch = pitch[:, :1]
        height, width = raw.shape[-2:]
        a_base, a_expert = linear_coefficient(base), linear_coefficient(expert)
        base_residual = base - a_base * axis
        expert_residual = expert - a_expert * axis
        z, scale = normalize(raw)
        tensor_slope, tensor_features = shear_evidence(warp_rows(z, base_residual), pitch)
        lim = self.anchor.slope_limit_nm
        slopes = torch.cat((a_base * x_pitch, (a_expert * x_pitch).clamp(-lim, lim),
                            tensor_slope.median(1, keepdim=True).values.clamp(-lim, lim),
                            torch.zeros_like(a_base)), 1)
        extent = pitch * pitch.new_tensor([width, height])
        residuals = torch.stack((base_residual, expert_residual), 1) * pitch[:, :1, None]
        size = residuals.square().mean(-1).sqrt()
        steps = residuals.diff(dim=-1).abs().mean(-1)
        features = torch.cat((slopes / 25, (tensor_slope / 25).clamp(-8, 8), tensor_features,
                              pitch.log(), (extent / 1000).log(), size.log1p(), steps.log1p(),
                              scale.flatten(1).log(), (size[:, :1] - size[:, 1:]) / 10), 1)
        return slopes, features, z

    def forward(self, raw, pitch):
        px = pitch[:, :1]
        base = center(self.anchor.base(raw, pitch))
        expert = center(self.anchor.expert(raw, pitch))
        expert_x = expert if self.axes == 1 else expert[:, 0]
        axis, _ = row_basis(raw.shape[-2], raw.device)
        slopes, features, z = self.fusion_evidence(raw, pitch, base, expert_x, axis)
        weights = sparsemax(self.anchor.fusion(features).float())
        correction = (weights * (slopes - slopes[:, :1])).sum(1, keepdim=True) / px
        anchor = base.detach() + correction * axis
        with torch.no_grad():
            corrected = warp_rows(z, anchor)
            baseline_residual = anchor - linear_coefficient(anchor) * axis
        delta = self.residual(corrected, baseline_residual, pitch, axis)
        delta = delta * (self.limit / delta.abs().amax(1, keepdim=True).clamp_min(self.limit))
        x = center(anchor) * px + delta
        xy = x[:, None]
        if self.axes == 2:
            xy = torch.stack((x, expert[:, 1] * pitch[:, 1:2]), 1)
        return xy, (base * px, expert_x * px)


class QwenRows(QwenRegressor):
    """Contextual image tokens attended by queries at each native scan row."""

    PROMPT = "Estimate the row-wise in-plane scan displacement of this AFM height image."

    def __init__(self, cfg, axes, device):
        super().__init__(cfg, device)
        del self.numeric, self.queries
        self.row_query = nn.Parameter(torch.zeros(128))
        # The reused decoder takes 32 row context channels plus metadata.
        self.visual_rows = nn.Conv1d(128, 32, 1)
        output_channels(self.decoder, axes)
        for name, child in self.named_children():
            if name != "backbone":
                child.to(device)
        # Move the standalone query without moving the quantized backbone.
        self.row_query = nn.Parameter(self.row_query.detach().to(device))

    def forward(self, raw, pitch):
        memory, coords, invalid = self.encode(raw)
        height = raw.shape[-2]
        y = (torch.arange(height, device=raw.device).float() + .5) / height - .5
        queries = self.coordinates(torch.stack((torch.zeros_like(y), y), -1)) + self.row_query
        keys = memory + self.coordinates(coords)[None]
        context = self.cross(queries[None].expand(len(raw), -1, -1), keys, memory,
                             key_padding_mask=invalid[None].expand(len(raw), -1),
                             need_weights=False)[0].transpose(1, 2)
        prediction = self.decoder(context, self.visual_rows(context), metadata_rows(raw, pitch))
        if prediction.ndim == 2:
            prediction = prediction[:, None]
        return prediction * pitch[:, :prediction.shape[1], None], ()


def make_model(method, spec, mode, device):
    axes = 1 if mode == "X" else 2
    return NumericV6(spec, axes).to(device) if method == "numeric" else QwenRows(spec, axes, device)
