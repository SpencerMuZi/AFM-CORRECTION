"""Shared v7 data loading, geometry, and experiment identity."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from afm_benchmark.common import ROOT, sha256

HERE = Path(__file__).resolve().parent
CONFIGS = ("1", "2", "3-A", "3-B", "3-C", "4-A", "4-B", "4-C")
FORMAL = HERE / "formal.json"
METHODS = ("numeric", "qwen")


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def setup(config, method, run_root, base_id=None):
    settings = json.loads(FORMAL.read_text())
    root = ROOT / settings["dataset"]
    view_file = root / "experiment_views.json"
    view = json.loads(view_file.read_text())[config]
    provenance_path = root / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    dataset_manifests = [view[split]["manifest"] for split in ("train", "validation", "test")]
    dataset_manifests.append("real_afm_68/manifest.jsonl")
    for name in dataset_manifests:
        if sha256(root / name) != provenance["manifest_sha256"][name]:
            raise ValueError(f"Dataset manifest does not match its declared SHA-256: {name}")
    config_path = root / "generation_config.json"
    if sha256(config_path) != provenance["config_sha256"]:
        raise ValueError("Dataset generation config differs from its declared SHA-256")
    if json.loads(config_path.read_text())["max_y_gradient"] != settings["max_y_gradient"]:
        raise ValueError("The experimental slow-axis gradient cap must match dataset_v2")
    spec = dict(settings[method])
    if base_id is not None and method == "qwen":
        spec["model_id"] = base_id
    identity = {
        "config": config, "seed": settings["seed"], "method": method, "settings": settings,
        "view": view, "spec": spec,
        "dataset_id": provenance["dataset_id"], "dataset_sha256": sha256(provenance_path),
        "views_sha256": sha256(view_file),
    }
    return identity, root, Path(run_root).resolve() / config / method


def active_records(root, view, split):
    section = view[split]
    return [row for row in jsonl(root / section["manifest"])
            if row["morphology"] in section["include_morphologies"]]


class Scans(Dataset):
    def __init__(self, root, view, split):
        self.root = root
        self.keys = view["npz_keys"]
        self.records = active_records(root, view, split)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        with np.load(self.root / row["arrays"], allow_pickle=False) as data:
            return dict(index=index, raw=data[self.keys["raw"]][None], clean=data["clean"],
                        pitch=data["pitch_nm"].astype(np.float32),
                        gt=np.stack([data[self.keys[key]] for key in ("dx_nm", "dy_nm")]),
                        support=data["valid_mask_common"])


def epoch_indices(scans, view, seed, epoch):
    groups = defaultdict(list)
    for i, row in enumerate(scans.records):
        groups[row["morphology"]].append(i)
    budget = view["equalized_exposures_per_epoch"]
    if budget % len(groups):
        raise ValueError("Exposure budget must be divisible by seen classes")
    count = budget // len(groups)
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    indices = []
    for kind in sorted(groups):
        group = groups[kind]
        indices.extend(np.concatenate([rng.permutation(group) for _ in range(
            (count + len(group) - 1) // len(group))])[:count])
    return rng.permutation(indices).tolist()


def constrained(prediction, pitch, max_gradient):
    values = prediction.float()
    values = values - values.mean(-1, keepdim=True)
    if values.shape[1] == 1:
        return F.pad(values, (0, 0, 0, 1))
    x, y = values.unbind(1)
    max_step = y.diff(dim=-1).abs().amax(-1, keepdim=True).clamp_min(1e-6)
    return torch.stack((x, y * (max_gradient * pitch[:, 1:2] / max_step).clamp(max=1)), dim=1)


def correction_grid(curves, pitch, height, width):
    """Invert nominal slow-axis positions, then interpolate fast-axis shifts."""
    dx = curves[:, 0] / pitch[:, :1]
    dy = curves[:, 1] / pitch[:, 1:2]
    y = torch.arange(height, dtype=torch.float32, device=curves.device)[None].expand_as(dy)
    observed = y - dy
    upper = torch.searchsorted(observed.contiguous(), y.contiguous()).clamp(1, height - 1)
    lower = upper - 1
    start, stop = observed.gather(1, lower), observed.gather(1, upper)
    weight = ((y - start) / (stop - start).clamp_min(1e-6)).clamp(0, 1)
    row = lower + weight
    offset = torch.lerp(dx.gather(1, lower), dx.gather(1, upper), weight)
    column = torch.arange(width, device=curves.device)[None, None] + offset[:, :, None]
    support = ((column >= 0) & (column <= width - 1)
               & ((y >= observed[:, :1]) & (y <= observed[:, -1:]))[:, :, None])
    grid = torch.stack((column * (2 / (width - 1)) - 1,
                        (row * (2 / (height - 1)) - 1)[:, :, None].expand_as(column)), dim=-1)
    return grid, support


def warp(raw, curves, pitch):
    grid, support = correction_grid(curves, pitch, *raw.shape[-2:])
    corrected = F.grid_sample(raw.float(), grid, mode="bilinear", padding_mode="border",
                              align_corners=True)[:, 0]
    return corrected, support


def losses(raw, clean, pitch, target, support, prediction, aux, mode, max_gradient):
    prediction = constrained(prediction, pitch, max_gradient)
    dims = 1 if mode == "X" else 2
    error = (prediction - target)[:, :dims]
    motion = error.abs().mean() / 10 + .5 * error.diff(dim=-1).abs().mean() / 10
    reconstruction, _ = warp(raw, prediction, pitch)
    scale = raw.float().flatten(1).std(1, unbiased=False).clamp_min(1.)
    height = ((reconstruction - clean).abs() * support).sum((1, 2)) / support.sum((1, 2)).clamp_min(1)
    branch = sum((value - target[:, 0]).abs().mean() / 10 for value in aux)
    return motion + .25 * (height / scale).mean() + .25 * branch
