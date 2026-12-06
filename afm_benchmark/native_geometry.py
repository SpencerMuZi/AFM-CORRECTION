"""Synthetic re-acquisition on a rectangular AFM raster at fixed physical FOV."""
import math

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .geometry import center, warp_rows
from .trend import linear_coefficient


def row_basis(rows, device):
    axis = torch.linspace(-.5, .5, rows, device=device)
    parity = center(1. - 2. * (torch.arange(rows, device=device) % 2))
    parity = parity - linear_coefficient(parity) * axis
    return axis, parity


def without_affine_or_parity(values):
    axis, parity = row_basis(values.shape[-1], values.device)
    values = center(values) - linear_coefficient(values) * axis
    return values - (values * parity).sum(-1, keepdim=True) / parity.square().sum().clamp_min(1e-8) * parity


def resize_scan(raw, pitch, shape):
    height, width = raw.shape[-2:]
    scale = pitch.new_tensor([width / shape[1], height / shape[0]])
    resized = F.interpolate(raw.float(), size=tuple(shape), mode='bilinear',
                            align_corners=False, antialias=True)
    return resized, pitch.float() * scale


def reacquire(batch, shape, amplitude, generator=None):
    """Redraw row shifts on the new raster, with new alternating and height noise."""
    clean, pitch = resize_scan(batch['clean'], batch['pitch'], shape)
    gt_nm = batch['dx'].float() * batch['pitch'][:, :1]
    old_axis, old_parity = row_basis(gt_nm.shape[-1], clean.device)
    base_slope = linear_coefficient(gt_nm)
    parity_nm = ((gt_nm - base_slope * old_axis) * old_parity).sum(1, keepdim=True)
    parity_nm = parity_nm / old_parity.square().sum().clamp_min(1e-8)
    smooth = gt_nm - parity_nm * old_parity
    smooth = F.interpolate(smooth[:, None], size=shape[0], mode='linear', align_corners=False)[:, 0]
    _, parity = row_basis(shape[0], clean.device)
    gt_nm = center(smooth + parity_nm * parity)
    gt_nm = gt_nm * torch.minimum(torch.ones_like(amplitude),
                                 amplitude / gt_nm.abs().amax(1, keepdim=True).clamp_min(1e-8))
    dx = gt_nm / pitch[:, :1]
    raw = warp_rows(clean, -dx)
    b, _, h, w = clean.shape
    noise = lambda dims: torch.randn(dims, device=clean.device, generator=generator)
    position = torch.linspace(-1, 1, h, device=clean.device)[None, None, :, None]
    raw = raw + .10 * noise(raw.shape) + .16 * noise((b, 1, h, 1))
    raw = raw + .30 * noise((b, 1, 1, 1)) * position
    x = torch.arange(w, device=clean.device)[None, None, :] + dx[:, :, None]
    mask = ((x >= 1) & (x <= w - 2))[:, None]
    return dict(batch, raw=raw, clean=clean, dx=dx, pitch=pitch, valid_mask=mask)


def augment_training(batch, cfg):
    shapes = cfg['shapes']
    if torch.rand(()).item() >= cfg['probability']:
        return batch, False
    shape = shapes[int(torch.randint(len(shapes), ()).item())]
    pick = torch.rand((len(batch['raw']), 1), device=batch['raw'].device)
    amplitude = torch.where(pick < .20, 0., torch.where(pick < .40, 1., math.inf))
    return reacquire(batch, shape, amplitude), True


class NativeValidation(Dataset):
    """Deterministic, held-out-parent synthetic stress set. Each parent profile is retained."""
    level_rows = True

    def __init__(self, dataset, shape, per_combination, seed):
        self.root, self.manifest = dataset.root, dataset.manifest
        self.split = 'validation_native'
        self.source, self.shape, self.seed = dataset, tuple(shape), seed
        groups = {}
        for index, record in enumerate(dataset.records):
            key = (record['morphology'], record['drift_type'])
            groups.setdefault(key, []).append(index)
        self.samples, self.records = [], []
        for entries in groups.values():
            entries.sort(key=lambda i: dataset.records[i]['angle_deg'])
            count = min(per_combination, len(entries))
            for j in range(count):
                index = entries[(2 * j + 1) * len(entries) // (2 * count)]
                record = dataset.records[index]
                for profile, limit in (('nominal', math.inf), ('small', 1.), ('zero', 0.)):
                    self.samples.append((index, limit))
                    self.records.append(dict(record, sample_id=f"{record['sample_id']}__{profile}",
                                             drift_type=record['drift_type'] if profile == 'nominal' else profile))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        source_index, limit = self.samples[index]
        sample = self.source[source_index]
        tensors = {key: sample[key][None] for key in ('raw', 'clean', 'dx', 'pitch', 'valid_mask')}
        generator = torch.Generator().manual_seed(self.seed + index)
        scan = reacquire(tensors, self.shape, torch.tensor([[limit]]), generator)
        # Keep sample metadata immutable across DataLoader workers. Evaluation
        # computes the transformed drift amplitude from the returned trajectory.
        return dict({key: value[0] for key, value in scan.items()},
                    index=index, crop_left=0, crop_right=0,
                    dx_max_abs_nm=float(scan['dx'].abs().max() * scan['pitch'][0, 0]))
