"""Iterative row matching with an optional bounded Qwen residual.

No height pixels are generated. Full drift (including shear) stays in the
prediction; only its global translation gauge is removed.
"""
import torch
from torch import nn

from afm_exp.model import DriftCorrector, cost_volume, fixed_descriptors, input_channels, warp_rows
from afm_qwen.model import AFMQwen, RowDecoder


class GeometryCore(DriftCorrector):
    def __init__(self, cfg):
        super().__init__(channels=cfg["channels"], head_channels=cfg["dim"],
                         search_radius=cfg["radius"], encoder=cfg["encoder"], matching=cfg["matching"])
        # Permit an upstream-gradient check before any optimizer update.
        for head in self.heads:
            nn.init.normal_(head.out.weight, std=1e-3)

    def forward(self, raw):
        features = self.encoder(input_channels(raw.float()))
        fixed = fixed_descriptors(raw) if self.matching == "hybrid" else None
        dx = raw.new_zeros((len(raw), raw.shape[2]), dtype=torch.float32)
        estimates = []
        for head, lags in zip(self.heads, self.lags):
            aligned = warp_rows(features, dx)
            volume = cost_volume(aligned, lags, self.radius,
                                 "row" if fixed is not None else "legacy")
            if fixed is not None:
                volume = torch.cat((volume, cost_volume(warp_rows(fixed, dx), lags,
                                                        self.radius, "row")), dim=1)
            hidden = head.body(volume)
            dx = dx + head.out(hidden).squeeze(1).float()
            dx = dx - dx.mean(1, keepdim=True)
            estimates.append(dx)
        return estimates, hidden.transpose(1, 2)


class GeometryQwen(AFMQwen):
    """Reuses the audited Qwen loading/rendering/component checkpoint interface."""
    def __init__(self, cfg, device):
        nn.Module.__init__(self)
        self.spec = cfg.copy()
        self.mode = cfg["mode"]
        self.device_target = torch.device(device)
        self.last_token_info = None
        self.numeric = GeometryCore(cfg).to(device)
        self.backbone = self.processor = self.vision_project = self.decoder = None
        if self.mode != "numeric":
            # Shared geometry is initialized before any pretrained branch RNG.
            self.decoder = RowDecoder(cfg["dim"]).to(device)
            devices = [self.device_target.index or 0] if self.device_target.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                self.backbone, self.processor = self._load_backbone(cfg, device)
            self.vision_project = nn.Linear(self._base().config.text_config.hidden_size, cfg["dim"]).to(device)
        if cfg.get("freeze_geometry", False):
            if self.mode == "numeric":
                raise ValueError("Cannot freeze the entire numeric model")
            self.numeric.requires_grad_(False)

    def initialize_geometry(self, checkpoint):
        from pathlib import Path
        state = torch.load(Path(checkpoint) / "new_modules.pt", map_location="cpu", weights_only=True)
        self.numeric.load_state_dict({k.removeprefix("numeric."): v for k, v in state.items()
                                      if k.startswith("numeric.")}, strict=True)

    def forward(self, raw):
        if raw.ndim != 4 or tuple(raw.shape[1:]) != (1, 180, 384):
            raise ValueError("Expected raw height (B,1,180,384), nm")
        if not torch.isfinite(raw).all():
            raise ValueError("Nonfinite raw height")
        estimates, rows = self.numeric(raw)
        if self.mode != "numeric":
            memory, coords = self.vision_memory(raw)
            bound = self.spec["context_bound_px"]
            residual = bound * torch.tanh(self.decoder(rows, memory, coords) / bound)
            final = estimates[-1] + residual
            estimates[-1] = final - final.mean(1, keepdim=True)
        return estimates

    def forward_dx(self, raw, acquisition_metadata=None):
        if acquisition_metadata not in (None, {"x_pitch_nm": 1., "y_pitch_nm": 5.5}):
            raise ValueError("Unsupported acquisition metadata")
        return self(raw)[-1]
