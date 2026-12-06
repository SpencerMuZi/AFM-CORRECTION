from pathlib import Path
import math
import re

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import normalize, center
from .vendor.models_v5 import GatedV5


def visual_input(raw):
    z, _ = normalize(raw)
    return ((z.clamp(-3, 3) + 3) / 6).expand(-1, 3, -1, -1).contiguous()


def image_normalize(images, mean, std):
    return (images - images.new_tensor(mean)[None, :, None, None]) / images.new_tensor(std)[None, :, None, None]


def pad_image(images, multiple):
    h, w = images.shape[-2:]
    return F.pad(images, (0, (-w) % multiple, 0, (-h) % multiple), mode='replicate')


def feature_rows(feature, h, padded_h=None, w=None, padded_w=None):
    """Width statistics and interpolation in original (unresized) pixel coordinates."""
    b, c, fh, fw = feature.shape
    weights = torch.ones(fw, device=feature.device, dtype=torch.float32)
    if w is not None and padded_w is not None:
        edges = torch.arange(fw, device=feature.device).float() * padded_w / fw
        weights = ((w - edges) / (padded_w / fw)).clamp(0, 1)
    weights = weights[None, None, None]
    f = feature.float()
    mean = (f * weights).sum(-1) / weights.sum().clamp_min(1e-6)
    var = ((f - mean[..., None]).square() * weights).sum(-1) / weights.sum().clamp_min(1e-6)
    rows = torch.cat((mean, var.clamp_min(1e-8).sqrt()), 1)
    ph = padded_h or h
    y = (torch.arange(h, device=f.device).float() + .5) / ph * 2 - 1
    grid = torch.stack((torch.zeros_like(y), y), -1)[None, :, None].expand(b, -1, -1, -1)
    return F.grid_sample(rows.unsqueeze(-1), grid, align_corners=False,
                         mode='bilinear', padding_mode='border').squeeze(-1)


class NumericRows(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, (1, 5), padding=(0, 2)),
                                  nn.GroupNorm(8, 16), nn.GELU(),
                                  nn.Conv2d(16, 16, (1, 5), padding=(0, 2)),
                                  nn.GroupNorm(8, 16), nn.GELU())
        self.project = nn.Sequential(nn.Conv1d(16 * 8 * 2, 32, 1), nn.GELU())

    def forward(self, raw):
        z, _ = normalize(raw)
        gx = F.pad(z[..., 1:] - z[..., :-1], (0, 1))
        f = self.stem(torch.cat((z, z - z.mean(-1, keepdim=True), gx), 1)).float()
        # Keep all rows and eight horizontal bins: row statistics retain x position.
        mean = F.adaptive_avg_pool2d(f, (f.shape[2], 8))
        var = (F.adaptive_avg_pool2d(f.square(), (f.shape[2], 8)) - mean.square()).clamp_min(1e-8)
        bins = torch.cat((mean, var.sqrt()), 1).permute(0, 1, 3, 2).flatten(1, 2)
        return self.project(bins)


def metadata_rows(raw, pitch):
    b, _, h, w = raw.shape
    y = torch.linspace(-.5, .5, h, device=raw.device)[None, None].expand(b, 1, h)
    logpitch = pitch.float().clamp_min(1e-6).log()[:, :, None].expand(b, 2, h)
    aspect = ((h * pitch[:, 1]) / (w * pitch[:, 0])).log()[:, None, None].expand(b, 1, h)
    return torch.cat((y, logpitch, aspect), 1)


class Decoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        layers = [nn.Conv1d(channels + 32 + 4, 64, 1), nn.GELU()]
        for dilation in (1, 2, 4, 8):
            layers.extend((nn.Conv1d(64, 64, 3, padding=dilation, dilation=dilation),
                           nn.GroupNorm(8, 64), nn.GELU()))
        self.body = nn.Sequential(*layers)
        self.out = nn.Conv1d(64, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, context, numeric, metadata):
        return center(self.out(self.body(torch.cat((context, numeric, metadata), 1))).squeeze(1))


class GatedDC(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.network = GatedV5(channels=24, head_channels=64, encoder='context', matching='gated',
                               correlation_normalization='row', gate_mode='dynamic', row_context=True,
                               search_radius=cfg.get('search_radius', 16))

    def forward(self, raw, pitch):
        return self.network(raw)[-1]


class ClassicRegressor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from torchvision import models
        self.kind = cfg['architecture']
        weights = cfg.get('pretrained', True)
        if self.kind == 'resnet50':
            self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if weights else None)
            self.backbone.fc = nn.Identity()
            channels = [256, 512, 1024, 2048]
        elif self.kind == 'convnext_tiny':
            self.backbone = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if weights else None)
            self.backbone.classifier = nn.Identity()
            channels = [96, 192, 384, 768]
        elif self.kind == 'swin_t':
            self.backbone = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1 if weights else None)
            self.backbone.head = nn.Identity()
            self.backbone.norm = nn.Identity()
            channels = [96, 192, 384, 768]
        else:
            raise ValueError(self.kind)
        self.projections = nn.ModuleList([nn.Conv2d(c, 64, 1) for c in channels])
        self.numeric = NumericRows()
        self.decoder = Decoder(4 * 128)

    def forward(self, raw, pitch):
        h = raw.shape[2]
        x = image_normalize(visual_input(raw), [.485, .456, .406], [.229, .224, .225])
        features = []
        if self.kind == 'resnet50':
            x = self.backbone.maxpool(self.backbone.relu(self.backbone.bn1(self.backbone.conv1(x))))
            for layer in [self.backbone.layer1, self.backbone.layer2, self.backbone.layer3, self.backbone.layer4]:
                x = layer(x)
                features.append(x)
        else:
            for i, layer in enumerate(self.backbone.features):
                x = layer(x)
                if i in (1, 3, 5, 7):
                    features.append(x.permute(0, 3, 1, 2) if self.kind == 'swin_t' else x)
        context = torch.cat([feature_rows(p(f), h) for p, f in zip(self.projections, features)], 1)
        return self.decoder(context, self.numeric(raw), metadata_rows(raw, pitch))


class DinoRegressor(nn.Module):
    def __init__(self, cfg, backbone=None):
        super().__init__()
        if backbone is None:
            from transformers import AutoModel
            if cfg.get('pretrained', True):
                backbone = AutoModel.from_pretrained(cfg['model_id'], revision=cfg.get('revision', 'main'))
            else:
                from transformers import Dinov2Config, Dinov2Model
                backbone = Dinov2Model(Dinov2Config(hidden_size=768, intermediate_size=3072,
                    num_attention_heads=12, num_hidden_layers=12, patch_size=14))
        self.backbone = backbone
        self.backbone.requires_grad_(False)
        candidates = dict(self.backbone.named_modules())
        blocks = next((candidates[name] for name in ['model.layer', 'layer', 'encoder.layer'] if name in candidates), None)
        if blocks is None:
            raise RuntimeError('Cannot locate DINO transformer blocks; inspect installed Transformers')
        count = cfg.get('finetune_blocks', 4)
        if count:
            for block in blocks[-count:]:
                block.requires_grad_(True)
        for name, p in self.backbone.named_parameters():
            if name.startswith(('norm.', 'layernorm.')):
                p.requires_grad_(True)
        self.resolved_revision = getattr(self.backbone.config, '_commit_hash', cfg.get('revision'))
        dim = self.backbone.config.hidden_size
        self.patch = self.backbone.config.patch_size
        self.registers = getattr(self.backbone.config, 'num_register_tokens', 0)
        self.projections = nn.ModuleList([nn.Conv2d(dim, 64, 1) for _ in range(4)])
        self.numeric = NumericRows()
        self.decoder = Decoder(4 * 128)

    def train(self, mode=True):
        super().train(mode)
        # DINO has no BatchNorm, but disable stochastic backbone dropout.
        self.backbone.eval()
        return self

    def forward(self, raw, pitch):
        h, w = raw.shape[-2:]
        x = pad_image(image_normalize(visual_input(raw), [.485, .456, .406], [.229, .224, .225]), self.patch)
        ph, pw = x.shape[-2:]
        output = self.backbone(pixel_values=x, output_hidden_states=True, return_dict=True)
        total_layers = len(output.hidden_states) - 1
        levels = [max(1, round(total_layers * fraction)) for fraction in (.25, .5, .75, 1.)]
        context = []
        for projection, level in zip(self.projections, levels):
            state = output.last_hidden_state if level == total_layers else output.hidden_states[level]
            tokens = state[:, 1 + self.registers:]
            feature = tokens.transpose(1, 2).reshape(len(raw), -1, ph // self.patch, pw // self.patch)
            context.append(feature_rows(projection(feature), h, ph, w, pw))
        return self.decoder(torch.cat(context, 1), self.numeric(raw), metadata_rows(raw, pitch))


def qwen_lora_targets(backbone):
    """Match actual projections in both DeltaNet and full-attention decoder layers."""
    targets = []
    by_layer = {}
    full = {'q_proj', 'k_proj', 'v_proj', 'o_proj'}
    linear = {'in_proj_qkv', 'in_proj_z', 'in_proj_a', 'in_proj_b', 'in_proj_qkvz',
              'in_proj_ba', 'out_proj'}
    for name, module in backbone.named_modules():
        match = re.search(r'(?:^|\.)language_model\.layers\.(\d+)\.(self_attn|linear_attn)\.(\w+)$', name)
        if not match or not isinstance(module, nn.Linear):
            continue
        index, kind, leaf = match.groups()
        if leaf in (full if kind == 'self_attn' else linear):
            targets.append(name)
            by_layer.setdefault(int(index), []).append(leaf)
    expected = backbone.config.text_config.num_hidden_layers
    if len(by_layer) != expected:
        raise RuntimeError(f'LoRA matched {len(by_layer)}/{expected} language layers; inspect current architecture')
    return targets, by_layer


class QwenRegressor(nn.Module):
    PROMPT = 'Estimate the row-wise fast-axis displacement of this AFM height image.'

    def __init__(self, cfg, device, backbone=None, processor=None):
        super().__init__()
        self.spec = cfg.copy()
        self.quantized = cfg.get('quantization') == 'nf4'
        self.lora_target_report = {}
        if backbone is None:
            from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
            from peft import get_peft_model, LoraConfig, prepare_model_for_kbit_training
            if torch.device(device).type != 'cuda':
                raise ValueError('Qwen pretrained training requires CUDA')
            kwargs = dict(revision=cfg.get('revision', 'main'), dtype=torch.bfloat16,
                          attn_implementation='sdpa', device_map={'': str(device)})
            if self.quantized:
                kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True,
                    bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=['visual', 'lm_head'])
            base = AutoModelForImageTextToText.from_pretrained(cfg['model_id'], **kwargs)
            self.resolved_revision = getattr(base.config, '_commit_hash', cfg.get('revision'))
            # Keep the vision + language trunk, no vocabulary logits or generation head.
            base.lm_head = nn.Identity()
            base.requires_grad_(False)
            if self.quantized:
                base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
                base.model.visual.to(dtype=torch.bfloat16)
                # PEFT upcasts frozen embeddings as well. Keep the very large
                # 248k-vocabulary embedding in its original BF16 storage on 24GB cards.
                base.get_input_embeddings().to(dtype=torch.bfloat16)
            targets, self.lora_target_report = qwen_lora_targets(base)
            backbone = get_peft_model(base, LoraConfig(r=cfg.get('lora_rank', 16),
                lora_alpha=cfg.get('lora_alpha', 32), lora_dropout=.05,
                target_modules=targets, bias='none'))
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            processor = AutoProcessor.from_pretrained(cfg['model_id'], revision=self.resolved_revision)
        self.backbone = backbone
        self.processor = processor
        base = self.base()
        self.resolved_revision = getattr(self, 'resolved_revision', getattr(base.config, '_commit_hash', None))
        self.patch = base.config.vision_config.patch_size
        self.merge = base.config.vision_config.spatial_merge_size
        self.project = nn.Linear(base.config.text_config.hidden_size, 128)
        self.coordinates = nn.Linear(2, 128)
        self.queries = nn.Linear(32, 128)
        self.cross = nn.MultiheadAttention(128, 4, batch_first=True, dropout=0.)
        self.numeric = NumericRows()
        self.decoder = Decoder(128)
        if processor:
            processor.tokenizer.padding_side = 'right'
        self.last_token_info = None

    def base(self):
        return self.backbone.get_base_model() if hasattr(self.backbone, 'get_base_model') else self.backbone

    def train(self, mode=True):
        super().train(mode)
        self.base().model.visual.eval()
        return self

    def encode(self, raw):
        h, w = raw.shape[-2:]
        images = pad_image(visual_input(raw), self.patch * self.merge).detach().cpu()
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': self.PROMPT}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
        inputs = self.processor(text=[text] * len(images), images=list(images), do_resize=False,
                                do_rescale=False, padding=True, return_tensors='pt')
        inputs = {k: v.to(raw.device) for k, v in inputs.items()
                  if k in ('input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw', 'mm_token_type_ids')}
        base = self.base()
        grids = inputs['image_grid_thw'].tolist()
        expected = [1, images.shape[-2] // self.patch, images.shape[-1] // self.patch]
        if any(g != expected for g in grids):
            raise ValueError(f'Image processor changed the grid: {grids}, expected {expected}')
        image_mask = inputs['input_ids'].eq(base.config.image_token_id)
        hidden = base.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
        counts = image_mask.sum(1)
        if not bool((counts == (expected[1] // self.merge) * (expected[2] // self.merge)).all()):
            raise ValueError('Image token count differs from processor grid')
        tokens = torch.stack([x[mask] for x, mask in zip(hidden, image_mask)])
        last_indices = inputs['attention_mask'].sum(1) - 1
        global_token = hidden[torch.arange(len(raw), device=raw.device), last_indices][:, None]
        memory = self.project(torch.cat((tokens, global_token), 1).float())
        gh, gw = expected[1] // self.merge, expected[2] // self.merge
        yy, xx = torch.meshgrid((torch.arange(gh, device=raw.device).float() + .5) / gh,
                               (torch.arange(gw, device=raw.device).float() + .5) / gw, indexing='ij')
        coords = torch.stack((xx * images.shape[-1] / w - .5,
                              yy * images.shape[-2] / h - .5), -1).reshape(-1, 2)
        coords = torch.cat((coords, coords.new_zeros(1, 2)))
        invalid = ((xx * images.shape[-1] >= w) | (yy * images.shape[-2] >= h)).flatten()
        invalid = torch.cat((invalid, invalid.new_zeros(1)))
        self.last_token_info = dict(image_grid=grids, tokens=int(counts[0]), sequence=int(hidden.shape[1]),
                                    raw_shape=[h, w], padded_shape=list(images.shape[-2:]))
        return memory, coords, invalid

    def forward(self, raw, pitch):
        numeric = self.numeric(raw)
        memory, coords, invalid = self.encode(raw)
        h = raw.shape[2]
        y = (torch.arange(h, device=raw.device).float() + .5) / h - .5
        queries = self.queries(numeric.transpose(1, 2)) + self.coordinates(torch.stack((y * 0, y), -1))[None]
        keys = memory + self.coordinates(coords)[None]
        context = self.cross(queries, keys, memory, key_padding_mask=invalid[None].expand(len(raw), -1),
                             need_weights=False)[0].transpose(1, 2)
        return self.decoder(context, numeric, metadata_rows(raw, pitch))


def build_model(cfg, device='cpu'):
    architecture = cfg['architecture']
    if architecture == 'gated_dc':
        model = GatedDC(cfg)
    elif architecture == 'gated_dc_v2':
        from .trend import GatedTrendDC
        model = GatedTrendDC(cfg)
    elif architecture == 'gated_dc_v3':
        from .selective_trend import SelectiveGatedDC
        model = SelectiveGatedDC(cfg)
    elif architecture == 'gated_dc_v4':
        from .affine_fusion import AffineFusionDC
        model = AffineFusionDC(cfg)
    elif architecture == 'gated_dc_v5':
        from .native_adapter import NativeAdapterDC
        model = NativeAdapterDC(cfg)
    elif architecture == 'gated_dc_v6':
        from .wander_adapter import WanderAdapterDC
        model = WanderAdapterDC(cfg)
    elif architecture in ('resnet50', 'convnext_tiny', 'swin_t'):
        model = ClassicRegressor(cfg)
    elif architecture == 'dinov2_b14':
        model = DinoRegressor(cfg)
    elif architecture == 'qwen':
        model = QwenRegressor(cfg, device)
        # Quantized foundation modules are already placed. Move only new modules.
        for name, child in model.named_children():
            if name != 'backbone':
                child.to(device)
        return model
    else:
        raise ValueError(f'Unknown architecture {architecture}')
    return model.to(device)
