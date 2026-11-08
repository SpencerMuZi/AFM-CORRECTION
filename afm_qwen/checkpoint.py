"""Immutable checkpoint directories with atomically replaced last/best links."""
import os
from pathlib import Path
import uuid

import torch

from .common import atomic_json, rng_state, restore_rng


def read_state(checkpoint):
    return torch.load(Path(checkpoint) / "state.pt", map_location="cpu", weights_only=False)


def save_checkpoint(model, optimizer, scheduler, output, state, best=False):
    output = Path(output)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    tag = f"step_{state['step']:06d}_samples_{state['samples_seen']:09d}_{uuid.uuid4().hex[:8]}"
    temporary = checkpoints / (".writing_" + tag)
    complete = checkpoints / tag
    temporary.mkdir()
    model.save_components(temporary)
    payload = dict(state, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                   scaler=None, rng=rng_state())
    torch.save(payload, temporary / "state.pt")
    atomic_json({k: state[k] for k in ("step", "samples_seen", "best_score", "config", "fingerprint")},
                temporary / "metadata.json")
    os.replace(temporary, complete)
    for pointer in (["last", "best"] if best else ["last"]):
        link = output / ("." + pointer + ".tmp")
        if link.is_symlink():
            link.unlink()
        link.symlink_to(complete.relative_to(output), target_is_directory=True)
        os.replace(link, output / pointer)
    return complete


def restore_training(model, optimizer, scheduler, checkpoint, expected_fingerprint):
    state = read_state(checkpoint)
    if state["fingerprint"] != expected_fingerprint:
        raise ValueError("Config, data manifests or experiment source changed; resume refused")
    model.load_components(checkpoint)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    restore_rng(state["rng"])
    return state
