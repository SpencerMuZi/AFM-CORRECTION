import hashlib
import json
from pathlib import Path

from afm_qwen.common import ROOT, sha256
from afm_dino.model import VARIANTS


def read_config(path):
    cfg = json.loads(Path(path).read_text())
    model, train = cfg["model"], cfg["training"]
    if model["architecture"] != "dino_v1" or model["mode"] not in VARIANTS:
        raise ValueError("Use a DINO v1 experiment configuration")
    if cfg["selection"]["identity_weight"] != .5 or train["precision"] not in ("bf16", "fp32"):
        raise ValueError("Selection/precision protocol mismatch")
    if min(train[k] for k in ("steps", "micro_batch", "accumulation", "eval_every", "save_every")) < 1:
        raise ValueError("Training budgets must be positive")
    if model["initialization_seed"] != train["seed"]:
        raise ValueError("Head/backbone initialization seed must match recorded training seed")
    return cfg


def fingerprint(cfg, provenance):
    sources = {str(p.relative_to(ROOT)):sha256(p)
               for folder in ("afm_dino", "afm_generalization", "afm_qwen", "afm_exp")
               for p in sorted((ROOT/folder).glob("*.py"))}
    for name in ("train_dino.py", "evaluate_dino.py", "train_generalization.py", "scripts/make_dino_configs.py"):
        sources[name] = sha256(ROOT/name)
    asset = None
    if cfg["model"]["mode"] != "numeric":
        folder = ROOT/cfg["model"]["asset_dir"]
        asset = json.loads((folder/"manifest.json").read_text())
        if asset["revision"] != cfg["model"]["revision"] or asset["model_id"] != cfg["model"]["model_id"]:
            raise ValueError("DINO identity differs")
        if any(sha256(folder/name) != digest for name,digest in asset["files"].items()):
            raise ValueError("DINO assets changed")
    payload = dict(config=cfg, provenance=provenance, sources=sources, asset=asset)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), sources
