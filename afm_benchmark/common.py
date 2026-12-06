from contextlib import nullcontext
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import tempfile
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'comparison_experiments/v1/configs'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_config(method):
    path = Path(method)
    if not path.is_file():
        candidates = [folder / (str(method) + '.json') for folder in
                      [CONFIGS, ROOT / 'comparison_experiments/v2/configs',
                       ROOT / 'comparison_experiments/v3/configs',
                       ROOT / 'comparison_experiments/v4/configs',
                       ROOT / 'comparison_experiments/v5/configs',
                       ROOT / 'comparison_experiments/v6/configs']]
        path = next((p for p in candidates if p.is_file()), candidates[0])
    return json.loads(path.read_text())


def experiment_root(cfg):
    family = cfg.get('experiment_family', 'main_experiments' if cfg['method_id'] == 'gated_dc' else 'comparison_experiments')
    if family not in ['main_experiments', 'comparison_experiments', 'ablation_experiments']:
        raise ValueError(f'Invalid experiment family: {family}')
    version = cfg.get('experiment_version', 'v1')
    if version not in ['v1', 'v2', 'v3', 'v4', 'v5', 'v6']:
        raise ValueError(f'Invalid experiment version: {version}')
    return ROOT / family / version / cfg['method_id']


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_runtime(threads=2):
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision('high')


def autocast(device, precision):
    if torch.device(device).type == 'cuda' and precision != 'fp32':
        return torch.autocast('cuda', dtype={'bf16': torch.bfloat16, 'fp16': torch.float16}[precision])
    return nullcontext()


def sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def environment():
    versions = {}
    for name in ['torch', 'torchvision', 'numpy', 'transformers', 'peft', 'accelerate',
                 'bitsandbytes', 'scikit-image', 'Pillow']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    try:
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.total,driver_version',
                                       '--format=csv,noheader'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        gpu = None
    return dict(python=platform.python_version(), executable=os.sys.executable,
                platform=platform.platform(), packages=versions, cuda=torch.version.cuda,
                gpu=gpu, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                cpu_threads=torch.get_num_threads())


def source_snapshot():
    files = sorted((ROOT / 'afm_benchmark').rglob('*.py'))
    return {str(p.relative_to(ROOT)): sha256(p) for p in files}


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


def trainable_state(model):
    # Frozen foundation weights are recovered from the pinned model revision.
    if getattr(model, 'checkpoint_full_state', False):
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    names.update(n for n, _ in model.named_buffers())
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in names}


def restore_state(model, state):
    required = (set(model.state_dict()) if getattr(model, 'checkpoint_full_state', False)
                else {n for n, p in model.named_parameters() if p.requires_grad})
    if not required.issubset(state):
        raise ValueError(f'Checkpoint missing trainable tensors: {required-set(state)}')
    extra = model.load_state_dict(state, strict=False).unexpected_keys
    if extra:
        raise ValueError(f'Unexpected checkpoint tensors: {extra}')


def save_checkpoint(path, model, optimizer, scheduler, scaler, **metadata):
    path = Path(path)
    state = dict(model=trainable_state(model), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                 rng_python=random.getstate(), rng_numpy=np.random.get_state(),
                 rng_torch=torch.get_rng_state(),
                 rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 **metadata)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix='.pt') as f:
        temporary = Path(f.name)
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def parameter_report(model):
    groups = {}
    for name, p in model.named_parameters():
        # bitsandbytes packs two logical 4-bit values into each uint8 storage item.
        logical = p.numel() * 2 * p.element_size() if type(p).__name__ == 'Params4bit' else p.numel()
        key = 'adapter' if 'lora_' in name else name.split('.')[0]
        group = groups.setdefault(key, dict(total=0, trainable=0))
        group['total'] += logical
        group['trainable'] += logical if p.requires_grad else 0
    return dict(total=sum(v['total'] for v in groups.values()),
                trainable=sum(v['trainable'] for v in groups.values()), groups=groups,
                trainable_names=[n for n, p in model.named_parameters() if p.requires_grad])
