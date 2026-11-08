"""Numeric matching + optional Qwen3-VL hidden states + row-query regression."""
from contextlib import nullcontext
import re

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from afm_exp.model import input_channels, cost_volume


def normalized_height(raw):
    raw = raw.float()
    scale = raw.flatten(1).std(1).clamp_min(1.)[:, None, None, None]
    return (raw - raw.mean((2, 3), keepdim=True)) / scale


def render_images(raw, height=192, width=384):
    # Only raw enters rendering. Global normalization; no row baseline removal.
    normalized = normalized_height(raw.detach())
    pixels = ((normalized.clamp(-3, 3) + 3) * (255. / 6)).round().byte().cpu().numpy()
    return [Image.fromarray(np.repeat(p[0, :, :, None], 3, axis=-1)).resize(
        (width, height), Image.Resampling.BILINEAR) for p in pixels]


def grid_coordinates(grid, merge, x_pitch=1., y_pitch=5.5, rows=180, cols=384):
    """Token centers in original physical coordinates, scaled by scan width."""
    t, h, w = (int(v) for v in grid)
    if t != 1 or h % merge or w % merge:
        raise ValueError(f"Unsupported still-image patch grid {grid}")
    h, w = h // merge, w // merge
    yy, xx = torch.meshgrid((torch.arange(h).float() + .5) / h,
                            (torch.arange(w).float() + .5) / w, indexing="ij")
    return torch.stack(((xx - .5), (yy - .5) * rows * y_pitch / (cols * x_pitch)), -1).reshape(-1, 2)


class NumericEncoder(nn.Module):
    def __init__(self, channels=24, dim=128, radius=16):
        super().__init__()
        self.radius = radius
        self.lags = (1, 2, 4, 8, 16, 32)
        layers = []
        for i, dilation in enumerate((1, 2, 4)):
            layers += [nn.Conv2d(3 if i == 0 else channels, channels, (3, 5),
                                 padding=(1, 2 * dilation), dilation=(1, dilation)),
                       nn.GroupNorm(8, channels), nn.GELU()]
        self.features = nn.Sequential(*layers)
        self.rows = nn.Sequential(nn.Conv1d(len(self.lags) * (2 * radius + 1), dim, 1), nn.GELU())

    def forward(self, raw):
        features = self.features(input_channels(raw))
        volume = cost_volume(features, self.lags, self.radius, normalization="row")
        return self.rows(volume).transpose(1, 2)


class RowDecoder(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.coords = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.cross = nn.MultiheadAttention(dim, 4, batch_first=True, dropout=0.)
        self.norm = nn.LayerNorm(dim)
        layer = nn.TransformerEncoderLayer(dim, 4, dim * 4, dropout=0., batch_first=True,
                                           norm_first=True, activation="gelu")
        self.context = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Linear(dim, 1)
        # Nonzero start permits a zero-update preflight to verify upstream gradients.
        nn.init.normal_(self.out.weight, std=1e-3)
        nn.init.zeros_(self.out.bias)

    def forward(self, numeric, memory, memory_coords):
        b, h, _ = numeric.shape
        row_y = (torch.arange(h, device=numeric.device).float() + .5) / h - .5
        row_coords = torch.stack((torch.zeros_like(row_y), row_y * 180 * 5.5 / 384), -1)
        queries = numeric + self.coords(row_coords).unsqueeze(0)
        keys = memory + self.coords(memory_coords.to(numeric.device))
        context = self.cross(queries, keys, memory, need_weights=False)[0]
        result = self.out(self.context(self.norm(queries + context))).squeeze(-1).float()
        return result - result.mean(1, keepdim=True)


class AFMQwen(nn.Module):
    def __init__(self, cfg, device, backbone=None, processor=None):
        super().__init__()
        self.spec = cfg.copy()
        self.mode = cfg["mode"]
        self.device_target = torch.device(device)
        dim = cfg["dim"]
        # Construct shared new modules before the pretrained branch; initialization
        # is exactly paired across numeric/frozen/LoRA when using the same seed.
        self.numeric = NumericEncoder(cfg["channels"], dim, cfg["radius"]).to(device)
        self.decoder = RowDecoder(dim).to(device)
        self.backbone = backbone
        self.processor = processor
        self.last_token_info = None
        if self.mode != "numeric":
            if self.backbone is None:
                # Adapter initialization must not change the random initialization
                # of the shared VL projection between frozen and LoRA controls.
                devices = [self.device_target.index or 0] if self.device_target.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    self.backbone, self.processor = self._load_backbone(cfg, device)
            base = self._base()
            self.vision_project = nn.Linear(base.config.text_config.hidden_size, dim).to(device)
        else:
            self.vision_project = None

    @staticmethod
    def _load_backbone(cfg, device):
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from huggingface_hub import snapshot_download
        if not re.fullmatch(r"[0-9a-f]{40}", cfg["revision"]):
            raise ValueError("Pin the model to an exact 40-character commit")
        if torch.device(device).type != "cuda":
            raise ValueError("Full Qwen runs require CUDA; CPU tests use tiny synthetic backbones")
        quantized = cfg["mode"] in ("qlora", "frozen4bit")
        kwargs = dict(revision=cfg["revision"], dtype=torch.bfloat16,
                      attn_implementation="sdpa", device_map={"": str(device)},
                      local_files_only=cfg.get("local_files_only", True))
        if quantized:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["visual", "lm_head"])
        base = Qwen3VLForConditionalGeneration.from_pretrained(cfg["model_id"], **kwargs)
        # We use the multimodal trunk once, with no vocabulary logits or generation.
        base.lm_head = nn.Identity()
        base.config.text_config.use_cache = False
        base.requires_grad_(False)
        if quantized and cfg["mode"] == "qlora":
            base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
            # PEFT may upcast frozen non-quantized visual parameters. Restore only
            # that known BF16 visual module, never cast the quantized whole model.
            base.model.visual.to(dtype=torch.bfloat16)
        if cfg["mode"] in ("lora", "qlora"):
            pattern = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
            targets = [name for name, _ in base.named_modules() if re.fullmatch(pattern, name)]
            if len(targets) != base.config.text_config.num_hidden_layers * 4:
                raise RuntimeError(f"Unexpected LoRA target count: {targets}")
            base = get_peft_model(base, LoraConfig(r=cfg["rank"], lora_alpha=2 * cfg["rank"],
                                  lora_dropout=.05, bias="none", target_modules=targets))
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # Transformers 4.57.3's Mistral-regex detection otherwise calls model_info
        # even for Qwen with local_files_only=True. A resolved pinned directory
        # keeps tokenizer loading fully offline without patching dependencies.
        snapshot = snapshot_download(cfg["model_id"], revision=cfg["revision"],
                                     local_files_only=cfg.get("local_files_only", True))
        processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
        processor.tokenizer.padding_side = "right"
        return base, processor

    def _base(self):
        if self.mode in ("lora", "qlora"):
            return self.backbone.get_base_model()
        return self.backbone

    def train(self, mode=True):
        super().train(mode)
        if self.backbone is not None:
            if self.mode in ("frozen", "frozen4bit"):
                self.backbone.eval()
            else:
                self._base().model.visual.eval()
        return self

    def vision_memory(self, raw):
        images = render_images(raw, self.spec["image_height"], self.spec["image_width"])
        messages = [{"role": "user", "content": [{"type": "text", "text":
                     "AFM height map. Pixel pitch x=1 nm, y=5.5 nm. Encode surface geometry."},
                     {"type": "image"}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        inputs = self.processor(text=[text] * len(images), images=images, padding=True,
                                do_resize=False, return_tensors="pt")
        inputs = {k: v.to(raw.device) for k, v in inputs.items() if k in
                  ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")}
        base = self._base()
        merge = base.config.vision_config.spatial_merge_size
        patch = base.config.vision_config.patch_size
        expected_grid = [1, self.spec["image_height"] // patch, self.spec["image_width"] // patch]
        grids = inputs["image_grid_thw"].tolist()
        if any(grid != expected_grid for grid in grids):
            raise ValueError(f"Processor changed the recorded grid: {grids}, expected {expected_grid}")
        image_mask = inputs["input_ids"] == base.config.image_token_id
        coords = [grid_coordinates(g, merge) for g in grids]
        if any(int(mask.sum()) != len(coord) for mask, coord in zip(image_mask, coords)):
            raise ValueError("Image token count / patch-grid mismatch")
        grad_context = nullcontext() if self.mode in ("lora", "qlora") else torch.no_grad()
        with grad_context:
            # Standard LoRA is applied within the linear modules. Calling the
            # trunk avoids computing full vocabulary logits/retaining all layers.
            hidden = base.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
        tokens = torch.stack([h[m] for h, m in zip(hidden, image_mask)])
        self.last_token_info = dict(render_size=[self.spec["image_height"], self.spec["image_width"]],
                                    image_grid_thw=grids, merge=merge, patch=patch,
                                    image_tokens=int(tokens.shape[1]), sequence_length=int(hidden.shape[1]),
                                    resize="PIL bilinear from 180x384; processor do_resize=False; no padding")
        return self.vision_project(tokens.float()), torch.stack(coords).to(raw.device)

    def forward_dx(self, raw, acquisition_metadata=None):
        if raw.ndim != 4 or tuple(raw.shape[1:]) != (1, 180, 384):
            raise ValueError("Expected float height map (B,1,180,384) in nm")
        if not torch.isfinite(raw).all():
            raise ValueError("Nonfinite raw heights")
        if acquisition_metadata is not None and acquisition_metadata != {"x_pitch_nm": 1., "y_pitch_nm": 5.5}:
            raise ValueError("Unsupported acquisition metadata")
        numeric = self.numeric(raw.float())
        if self.mode == "numeric":
            y = (torch.arange(180, device=raw.device).float() + .5) / 180 - .5
            coords = torch.stack((torch.zeros_like(y), y * 180 * 5.5 / 384), -1)[None]
            memory = numeric
        else:
            memory, coords = self.vision_memory(raw)
        return self.decoder(numeric, memory, coords)

    def forward(self, raw):
        return [self.forward_dx(raw)]

    def parameter_report(self):
        groups = {}
        for name, p in self.named_parameters():
            key = "adapter" if "lora_" in name else ("frozen_backbone" if name.startswith("backbone.") else "new_modules")
            group = groups.setdefault(key, dict(total=0, trainable=0))
            # A Params4bit tensor packs multiple logical parameters.
            logical = p.numel() * 2 * p.element_size() if p.__class__.__name__ == "Params4bit" else p.numel()
            group["total"] += logical
            group["trainable"] += logical if p.requires_grad else 0
        return dict(groups=groups, trainable_names=[n for n, p in self.named_parameters() if p.requires_grad],
                    total=sum(g["total"] for g in groups.values()),
                    trainable=sum(g["trainable"] for g in groups.values()),
                    backbone_used="vision + all language layers; lm_head omitted" if self.backbone else "none")

    def save_components(self, folder):
        from pathlib import Path
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("backbone.")}
        torch.save(state, folder / "new_modules.pt")
        if self.mode in ("lora", "qlora"):
            self.backbone.save_pretrained(folder / "adapter", safe_serialization=True, save_embedding_layers=False)
        if self.processor is not None:
            self.processor.save_pretrained(folder / "processor")

    def load_components(self, folder):
        from pathlib import Path
        folder = Path(folder)
        state = torch.load(folder / "new_modules.pt", map_location="cpu", weights_only=True)
        expected = {k for k in self.state_dict() if not k.startswith("backbone.")}
        if set(state) != expected:
            raise ValueError("New-module checkpoint keys differ")
        self.load_state_dict(state, strict=False)
        if self.mode in ("lora", "qlora"):
            from peft import set_peft_model_state_dict
            from peft.utils.save_and_load import load_peft_weights
            set_peft_model_state_dict(self.backbone, load_peft_weights(folder / "adapter", device="cpu"))
        if self.processor is not None:
            from transformers import AutoProcessor
            self.processor = AutoProcessor.from_pretrained(folder / "processor", local_files_only=True)
