"""Train one formal v7 configuration and method."""

import argparse
from collections import defaultdict
import fcntl
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from afm_benchmark.common import (
    ROOT, autocast, configure_runtime, environment, move_batch, parameter_report,
    restore_state, save_checkpoint, seed_all, sha256, sync, write_json,
)
from .experiment import CONFIGS, HERE, METHODS, Scans, constrained, epoch_indices, losses, setup
from .methods import make_model


def model_spec(identity, run_root):
    spec = dict(identity["spec"])
    if identity["method"] == "numeric":
        return spec
    from huggingface_hub import HfApi

    path = run_root / "qwen_base.json"
    run_root.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["model_id"] != spec["model_id"]:
                raise ValueError(f"Qwen base in {path} is already pinned to {saved['model_id']}")
        else:
            local = Path(spec["model_id"])
            if local.is_dir():
                spec["model_id"] = str(local.resolve())
                files = {p.name: sha256(p) for p in sorted(local.iterdir())
                         if p.is_file() and p.suffix in {".json", ".safetensors", ".bin", ".txt"}}
                if not files or "config.json" not in files:
                    raise ValueError(f"Invalid Qwen model directory: {local}")
                saved = {"model_id": spec["model_id"], "revision": None, "local_files": files}
            else:
                saved = {"model_id": spec["model_id"], "revision": HfApi().model_info(spec["model_id"]).sha}
                if not saved["revision"]:
                    raise ValueError("Could not resolve the immutable Qwen base revision")
            write_json(path, saved)
    if saved["revision"] is None:
        local = Path(saved["model_id"])
        for filename, digest in saved["local_files"].items():
            if sha256(local / filename) != digest:
                raise ValueError(f"Local Qwen base changed: {local / filename}")
    return dict(spec, model_id=saved["model_id"], revision=saved["revision"])


def loader(scans, batch_size, workers, device, epoch_seed):
    generator = torch.Generator().manual_seed(epoch_seed)
    return DataLoader(scans, batch_size=batch_size, num_workers=workers,
                      pin_memory=device.type == "cuda", generator=generator)


@torch.inference_mode()
def validate(model, scans, spec, device):
    settings, mode = spec["settings"], spec["view"]["mode"]
    model.eval()
    scores = defaultdict(list)
    iterator = loader(scans, spec["spec"]["micro_batch"], settings["workers"], device, spec["seed"])
    for batch in iterator:
        batch = move_batch(batch, device)
        with autocast(device, settings["precision"]):
            pred, _ = model(batch["raw"], batch["pitch"])
        pred = constrained(pred, batch["pitch"], settings["max_y_gradient"])
        error = pred - batch["gt"]
        score = error[:, 0].abs().mean(-1) if mode == "X" else error.norm(dim=1).mean(-1)
        for index, value in zip(batch["index"].tolist(), score.tolist()):
            scores[scans.records[index]["morphology"]].append(value)
    by_class = {key: float(np.mean(values)) for key, values in sorted(scores.items())}
    if not by_class or not all(math.isfinite(x) for x in by_class.values()):
        raise RuntimeError("Non-finite or missing validation scores")
    return {"metric": "dx_mae_nm" if mode == "X" else "epe_nm",
            "macro_nm": float(np.mean(list(by_class.values()))), "by_class_nm": by_class,
            "counts": {key: len(values) for key, values in sorted(scores.items())}}


def restore_rng(state, device):
    random.setstate(state["rng_python"])
    np.random.set_state(state["rng_numpy"])
    torch.set_rng_state(state["rng_torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["rng_cuda"])


def train(identity, root, output, device):
    settings = identity["settings"]
    config = identity["config"]
    mode = identity["view"]["mode"]
    spec = identity["spec"]
    seed, epochs = identity["seed"], settings["epochs"]
    micro, effective = spec["micro_batch"], settings["effective_batch"]
    budget = identity["view"]["equalized_exposures_per_epoch"]
    if effective % micro or budget % effective:
        raise ValueError("The effective batch must divide the epoch budget and be divisible by micro_batch")
    accumulation = effective // micro
    steps_per_epoch = budget // effective
    total_steps = steps_per_epoch * epochs
    seed_all(seed)
    training = Scans(root, identity["view"], "train")
    validation = Scans(root, identity["view"], "validation")
    checkpoint = output / "last.pt"
    relevant = [
        *(HERE / f"{name}.py" for name in ("train", "experiment", "methods")),
        *(ROOT / "afm_benchmark" / name for name in (
            "common.py", "models.py", "geometry.py", "affine_fusion.py", "native_adapter.py",
            "native_geometry.py", "trend.py", "vendor/model.py", "vendor/models_v5.py"
        )),
    ]
    source = {str(path.relative_to(ROOT)): sha256(path) for path in relevant}
    state = torch.load(checkpoint, map_location="cpu", weights_only=False) if checkpoint.exists() else None
    if state and (state["identity"] != identity or state["source"] != source):
        raise ValueError(f"Settings, dataset or source changed. Use a new --run-root to start over: {checkpoint}")
    if state and state["epoch"] == epochs and (output / "best.pt").is_file():
        write_json(output / "status.json", {"status": "completed", "updates": state["updates"],
                                            "exposures": state["exposures"],
                                            "training_seconds": state["training_seconds"]})
        return
    if state and not (output / "best.pt").is_file():
        raise ValueError(f"Missing selected checkpoint in {output}")
    model = make_model(identity["method"], spec, mode, device)
    grouped = defaultdict(list)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            grouped["lora" if "lora_" in name else "head"].append(parameter)
    groups = [{"params": params, "lr": spec.get("lora_lr", spec["head_lr"])
               if key == "lora" else spec["head_lr"]} for key, params in sorted(grouped.items())]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    warmup = max(1, round(total_steps * .03))

    def multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        phase = (step - warmup) / max(1, total_steps - warmup)
        return .1 + .9 * (1 + math.cos(math.pi * phase)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    first_epoch, best, seconds = 1, math.inf, 0.
    if state:
        restore_state(model, state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng(state, device)
        first_epoch, best, seconds = state["epoch"] + 1, state["best"], state["training_seconds"]
        del state
    write_json(output / "run.json", dict(identity=identity, source=source, environment=environment(),
                                        parameters=parameter_report(model), device=str(device),
                                        expected_updates=total_steps, expected_exposures=budget * epochs))
    for epoch in range(first_epoch, epochs + 1):
        model.train()
        epoch_data = Subset(training, epoch_indices(training, identity["view"], seed, epoch))
        batches = loader(epoch_data, micro, settings["workers"], device, seed + epoch)
        optimizer.zero_grad(set_to_none=True)
        start = time.perf_counter()
        loss_sum = torch.zeros((), device=device)
        for batch_index, batch in enumerate(batches, 1):
            batch = move_batch(batch, device)
            with autocast(device, settings["precision"]):
                pred, aux = model(batch["raw"], batch["pitch"])
            loss = losses(batch["raw"], batch["clean"], batch["pitch"], batch["gt"], batch["support"],
                          pred, aux, mode, settings["max_y_gradient"])
            (loss / accumulation).backward()
            loss_sum += loss.detach()
            if batch_index % accumulation == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update = (epoch - 1) * steps_per_epoch + batch_index // accumulation
                if update % 100 == 0:
                    print(f"{config} {identity['method']} epoch={epoch}/{epochs} step={update}/{total_steps} "
                          f"loss={loss_sum.item() / batch_index:.5f}", flush=True)
        sync(device)
        seconds += time.perf_counter() - start
        scores = validate(model, validation, identity, device)
        token_mapping = getattr(model, "last_token_info", None)
        if token_mapping is not None:
            write_json(output / "qwen_token_mapping.json", token_mapping)
        improved = scores["macro_nm"] < best
        best = min(best, scores["macro_nm"])
        state = dict(identity=identity, source=source, epoch=epoch, best=best, training_seconds=seconds,
                     updates=epoch * steps_per_epoch, exposures=epoch * budget, validation=scores)
        write_json(output / f"epoch_{epoch:02d}.json", dict(state, loss=loss_sum.item()/len(batches)))
        if improved:
            save_checkpoint(output / "best.pt", model, optimizer, scheduler, scaler, **state)
        save_checkpoint(checkpoint, model, optimizer, scheduler, scaler, **state)
        print(f"epoch={epoch} validation={scores['macro_nm']:.6f} nm best={best:.6f} nm", flush=True)
    write_json(output / "status.json", {"status": "completed", "updates": total_steps,
                                        "exposures": total_steps * effective, "training_seconds": seconds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, choices=CONFIGS)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--run-root", type=Path, default=HERE / "runs")
    parser.add_argument("--qwen-base", default=os.getenv("AFM_QWEN_BASE"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this process. Launch from the GPU server.")
    if args.method == "qwen" and device.type != "cuda":
        parser.error("Qwen NF4 formal training requires CUDA")
    configure_runtime()
    base_id = args.qwen_base
    if base_id and Path(base_id).is_dir():
        base_id = str(Path(base_id).resolve())
    identity, root, output = setup(args.config, args.method, args.run_root, base_id)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity["spec"] = model_spec(identity, output.parent.parent)
        write_json(output / "status.json", {"status": "running", "pid": os.getpid()})
        try:
            train(identity, root, output, device)
        except BaseException as exc:
            write_json(output / "status.json", {"status": "failed", "error": str(exc)})
            raise


if __name__ == "__main__":
    main()
