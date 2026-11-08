"""Reconstruct old and new models without modifying the supplied DriftNet."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import torch
from torch import nn
from .model import DriftCorrector


@lru_cache(None)
def native_module():
    path=Path(__file__).resolve().parents[1]/'DriftNet/scripts/model.py'
    spec=importlib.util.spec_from_file_location('afm_native_driftnet',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NativeDriftNet(nn.Module):
    def __init__(self,**kwargs):
        super().__init__()
        if kwargs.get('use_dy',False):raise ValueError('This experiment scores X drift only')
        self.config={'architecture':'driftnet',**kwargs}
        self.native=native_module().DriftNet(**kwargs)

    def forward(self,raw):
        # Original prep and full-width inference, no row flattening of output.
        stages,dy=self.native(native_module().prep(raw[:,0].float()))
        return [p.float() for p in stages]


def build_model(config):
    cfg=dict(config)
    architecture=cfg.pop('architecture','legacy')
    if architecture=='driftnet':return NativeDriftNet(**cfg)
    if architecture=='gated_v5':
        from .models_v5 import GatedV5
        return GatedV5(**cfg)
    if architecture!='legacy':raise ValueError(f'Unknown model architecture: {architecture}')
    return DriftCorrector(**cfg)
