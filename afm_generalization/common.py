"""Separate fingerprints: new experiments do not invalidate legacy source hashes."""
import hashlib
import json
from pathlib import Path

from afm_qwen.common import ROOT, sha256, read_config as legacy_read_config


def read_config(path):
    cfg = legacy_read_config(path)
    if cfg["model"].get("architecture") != "geometry_v1":
        raise ValueError("Use a geometry_v1 configuration")
    if cfg["model"]["mode"] not in ("numeric", "frozen", "lora"):
        raise ValueError("This protocol supports numeric/frozen/lora")
    if cfg["loss"]["multiscale"] < 0 or cfg["regularization"]["counterfactual"] < 0:
        raise ValueError("Loss weights must be nonnegative")
    if cfg["model"]["context_bound_px"] <= 0:
        raise ValueError("Context bound must be positive")
    return cfg


def fingerprint(cfg, provenance):
    sources = {str(f.relative_to(ROOT)): sha256(f)
               for folder in ("afm_generalization", "afm_qwen", "afm_exp")
               for f in sorted((ROOT / folder).glob("*.py"))}
    for name in ("train_generalization.py", "evaluate_generalization.py", "train_qwen.py"):
        sources[name] = sha256(ROOT / name)
    payload = dict(config=cfg, data=provenance, sources=sources)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), sources
