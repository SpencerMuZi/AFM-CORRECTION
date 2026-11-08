"""Float height + multilevel DINO patch context -> continuous row displacement."""
from contextlib import nullcontext
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from afm_exp.synthesis import stable_seed
from afm_generalization.model import GeometryCore
from afm_qwen.model import RowDecoder
from afm_qwen.common import ROOT, sha256, atomic_json

VARIANTS = ("numeric", "random_frozen", "frozen", "random_finetune", "finetune")


def pixels_from_height(raw):
    """No crop, resize or byte quantization: pad 180x384 to 182x392."""
    raw = raw.float()
    scale = raw.flatten(1).std(1).clamp_min(1.)[:, None, None, None]
    u = (raw-raw.mean((2, 3), keepdim=True))/scale
    u = (u.clamp(-3, 3)/6+.5).repeat(1, 3, 1, 1)
    u = F.pad(u, (4, 4, 1, 1), mode="replicate")
    mean = u.new_tensor([.485, .456, .406])[None, :, None, None]
    std = u.new_tensor([.229, .224, .225])[None, :, None, None]
    return (u-mean)/std


def patch_coordinates(device):
    # Original pixel centers after symmetric padding, in scan-width units.
    y = (torch.arange(13, device=device).float()*14+6.5-1-89.5)*5.5/384
    x = (torch.arange(28, device=device).float()*14+6.5-4-191.5)/384
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), -1).reshape(1, -1, 2)


class DinoCorrector(nn.Module):
    def __init__(self, cfg, device, backbone=None):
        super().__init__()
        self.spec = cfg.copy()
        self.mode = cfg["mode"]
        self.device_target = torch.device(device)
        self.numeric = GeometryCore(cfg).to(device)
        self.decoder = self.vision_project = self.backbone = None
        self.last_token_info = None
        self.asset = None
        if self.mode == "numeric":
            return
        if self.mode not in VARIANTS:
            raise ValueError("Unknown DINO experiment variant")
        # New head/backbone construction must not change the primary training
        # RNG (counterfactual probes), or shared numeric initialization.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(stable_seed(cfg["initialization_seed"], "dino-fusion") % 2**63)
            self.decoder = RowDecoder(cfg["dim"]).to(device)
            self.vision_project = nn.Sequential(nn.LayerNorm(384*4), nn.Linear(384*4, cfg["dim"])).to(device)
        if backbone is None:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(stable_seed(cfg["initialization_seed"], "dino-random-backbone") % 2**63)
                self.backbone = self.load_backbone(cfg).to(device)
        else:
            self.backbone = backbone.to(device)
        self.backbone.requires_grad_(False)
        if self.mode in ("finetune", "random_finetune"):
            for layer in self.backbone.encoder.layer[-2:]:
                layer.requires_grad_(True)
            self.backbone.layernorm.requires_grad_(True)
        self.backbone.eval()

    def load_backbone(self, cfg):
        from transformers import Dinov2Config, Dinov2Model
        folder = ROOT / cfg["asset_dir"]
        manifest = json.loads((folder/"manifest.json").read_text())
        if manifest["revision"] != cfg["revision"] or manifest["model_id"] != cfg["model_id"]:
            raise ValueError("Pinned DINO asset identity differs")
        for name, digest in manifest["files"].items():
            if sha256(folder/name) != digest:
                raise ValueError(f"DINO asset checksum differs: {name}")
        self.asset = manifest
        if self.mode.startswith("random_"):
            spec = Dinov2Config.from_pretrained(folder, local_files_only=True)
            spec._attn_implementation = "sdpa"
            return Dinov2Model(spec)
        return Dinov2Model.from_pretrained(folder, local_files_only=True, attn_implementation="sdpa")

    def train(self, mode=True):
        super().train(mode)
        if self.backbone is not None:
            # Eval mode disables stochastic layers, not gradients on last blocks.
            self.backbone.eval()
        return self

    def vision_memory(self, raw):
        context = nullcontext() if self.mode in ("finetune", "random_finetune") else torch.no_grad()
        with context:
            out = self.backbone(pixel_values=pixels_from_height(raw), output_hidden_states=True)
            levels = [self.backbone.layernorm(out.hidden_states[i])[:, 1:] for i in (3, 6, 9, 12)]
            tokens = torch.cat(levels, dim=-1)
        if tokens.shape[1:] != (364, 1536):
            raise ValueError(f"Unexpected DINO token grid: {tokens.shape}")
        self.last_token_info = dict(input_size=[180, 384], padded_size=[182, 392], grid=[13, 28],
                                    patch_size=14, patch_tokens=364, cls_used=False,
                                    feature_layers=[3, 6, 9, 12], input="float global height -> grayscale RGB -> ImageNet normalization",
                                    padding="replicate left/right=4, top/bottom=1; no resize/crop/8-bit conversion")
        return self.vision_project(tokens.float()), patch_coordinates(raw.device)

    def forward(self, raw):
        if raw.ndim != 4 or tuple(raw.shape[1:]) != (1, 180, 384) or not torch.isfinite(raw).all():
            raise ValueError("Expected finite float height (B,1,180,384), nm")
        estimates, rows = self.numeric(raw)
        if self.backbone is not None:
            memory, coords = self.vision_memory(raw)
            final = estimates[-1] + self.decoder(rows, memory, coords)
            estimates[-1] = final-final.mean(1, keepdim=True)
        return estimates

    def forward_dx(self, raw, acquisition_metadata=None):
        if acquisition_metadata not in (None, {"x_pitch_nm":1., "y_pitch_nm":5.5}):
            raise ValueError("Unsupported acquisition metadata")
        return self(raw)[-1]

    def parameter_report(self):
        groups = {}
        for name, p in self.named_parameters():
            key = "backbone" if name.startswith("backbone.") else ("numeric" if name.startswith("numeric.") else "fusion")
            group = groups.setdefault(key, dict(total=0, trainable=0))
            group["total"] += p.numel()
            group["trainable"] += p.numel() if p.requires_grad else 0
        return dict(groups=groups, total=sum(g["total"] for g in groups.values()),
                    trainable=sum(g["trainable"] for g in groups.values()),
                    trainable_names=[n for n, p in self.named_parameters() if p.requires_grad],
                    backbone_used="DINOv2-S/14 multilevel patch tokens" if self.backbone is not None else "none")

    def save_components(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({k:v.detach().cpu() for k,v in self.state_dict().items() if not k.startswith("backbone.")}, folder/"new_modules.pt")
        selected = ({n:p.detach().cpu() for n,p in self.backbone.named_parameters() if p.requires_grad}
                    if self.backbone is not None else {})
        torch.save(selected, folder/"dino_trainable.pt")
        atomic_json(dict(spec=self.spec, asset=self.asset,
                         frozen_backbone="reconstructed from pinned assets or recorded deterministic random initialization"),
                    folder/"dino_components.json")

    def load_components(self, folder):
        folder = Path(folder)
        meta = json.loads((folder/"dino_components.json").read_text())
        if meta["spec"] != self.spec or meta["asset"] != self.asset:
            raise ValueError("DINO component specification or asset differs")
        state = torch.load(folder/"new_modules.pt", map_location="cpu", weights_only=True)
        expected = {k for k in self.state_dict() if not k.startswith("backbone.")}
        if set(state) != expected:
            raise ValueError("New-module checkpoint keys differ")
        self.load_state_dict(state, strict=False)
        updates = torch.load(folder/"dino_trainable.pt", map_location="cpu", weights_only=True)
        expected = {n for n,p in self.backbone.named_parameters() if p.requires_grad} if self.backbone is not None else set()
        if set(updates) != expected:
            raise ValueError("Trainable DINO checkpoint keys differ")
        if updates:
            self.backbone.load_state_dict(updates, strict=False)
