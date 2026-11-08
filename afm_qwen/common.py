import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def read_config(path):
    cfg = json.loads(Path(path).read_text())
    t = cfg["training"]
    if min(t["steps"], t["micro_batch"], t["accumulation"], t["eval_every"], t["save_every"]) < 1:
        raise ValueError("Steps, batch, accumulation and intervals must be positive")
    if t["precision"] not in ("bf16", "fp32"):
        raise ValueError("Only bf16/fp32 supported; nonfinite gradients fail explicitly")
    if cfg["model"]["mode"] not in ("numeric", "frozen", "lora", "frozen4bit", "qlora"):
        raise ValueError("Unknown model mode")
    if cfg["selection"]["identity_weight"] != .5:
        raise ValueError("This protocol fixes val dx MAE + 0.5 * identity MAE")
    if cfg["regularization"]["every"] < 1:
        raise ValueError("Regularization interval must be positive")
    return cfg


def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data_provenance(data):
    data = Path(data)
    generation = json.loads((data / "generation_config.json").read_text())
    if (generation["rows"], generation["cols"], generation["x_pitch_nm"], generation["y_pitch_nm"]) != (180, 384, 1., 5.5):
        raise ValueError("This experiment requires 180x384, x=1nm, y=5.5nm")
    manifests = {name: sha256(data / "manifests" / f"{name}.jsonl") for name in ("train", "val")}
    return generation, dict(generation=generation, manifests=manifests)


def fingerprint(cfg, provenance):
    # Source changes invalidate resume instead of silently changing an experiment.
    sources = {str(f.relative_to(ROOT)): sha256(f)
               for folder in ("afm_qwen", "afm_exp") for f in sorted((ROOT / folder).glob("*.py"))}
    for name in ("train_qwen.py", "evaluate_qwen.py"):
        sources[name] = sha256(ROOT / name)
    payload = dict(config=cfg, data=provenance, sources=sources)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), sources


def environment(device):
    versions = {}
    for name in ("torch", "numpy", "transformers", "peft", "accelerate", "bitsandbytes", "torchvision", "Pillow"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(python=platform.python_version(), packages=versions, device=str(device),
                cuda_runtime=torch.version.cuda, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
                reproducibility="Index-seeded data and saved RNG; CUDA grid_sample backward is not bitwise deterministic")


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temp, path)


@contextlib.contextmanager
def run_lock(output):
    import fcntl
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"Another process holds {output}") from e
        yield


def autocast(device, training):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda" and training["precision"] == "bf16")
