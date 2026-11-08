"""Geometry-first experiments. Formal training is launched explicitly by the user."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from afm_exp.dataset import FixedDataset, TrainingDataset
from afm_generalization.evaluation import evaluate_loader
from afm_qwen.checkpoint import read_state, restore_training, save_checkpoint
from afm_qwen.common import (ROOT, atomic_json, autocast, data_provenance, environment,
                             rng_state, restore_rng, run_lock, seed_all, to_device)
from afm_generalization.losses import auxiliary_losses, supervised
from afm_generalization.data import GeneralizationDataset
from afm_generalization.common import read_config, fingerprint
from afm_generalization.model import GeometryQwen as AFMQwen


class OverfitDataset(Dataset):
    def __init__(self, data, count, length, start=0):
        self.fixed = FixedDataset(data, "train")
        self.count, self.length, self.start = count, length, start
        if not 1 <= count <= len(self.fixed):
            raise ValueError("Invalid overfit subset")

    def __len__(self):
        return self.length - self.start

    def __getitem__(self, index):
        return self.fixed[(self.start + index) % self.count]


def train_dataset(generation, cfg, data, start=0):
    t = cfg["training"]
    batch = t["micro_batch"] * t["accumulation"]
    if t.get("overfit_count", 0):
        return OverfitDataset(data, t["overfit_count"], t["steps"] * batch, start)
    generation = generation.copy()
    excluded = cfg["protocol"].get("heldout_train_families", [])
    unknown = set(excluded) - set(generation["train_families"])
    if unknown:
        raise ValueError(f"Unknown inner holdout families: {unknown}")
    generation["train_families"] = [f for f in generation["train_families"] if f not in excluded]
    if not generation["train_families"]:
        raise ValueError("Empty training family set")
    return GeneralizationDataset(generation, t, start=start)


def optimizer_for(model, training):
    adapters, modules = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (adapters if "lora_" in name else modules).append(p)
    groups = [dict(params=modules, lr=training["head_lr"], label="new_modules")]
    if adapters:
        groups.append(dict(params=adapters, lr=training["adapter_lr"], label="adapter"))
    optimizer = torch.optim.AdamW(groups, weight_decay=training["weight_decay"])
    warmup = min(training["warmup_steps"], max(1, training["steps"] // 10))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, training["steps"] - warmup)
        return .05 + .95 * .5 * (1 + math.cos(math.pi * min(1., progress)))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def backward_batch(model, batch, cfg, device, divisor=1., regularize=False):
    t = cfg["training"]
    with autocast(device, t):
        estimates = model(batch["raw"])
        prediction = estimates[-1]
        loss, parts = supervised(estimates, batch, cfg["loss"])
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss; no update performed")
    (loss / divisor).backward()
    total = float(loss.detach())
    parts.update(identity=0., equivariance=0., counterfactual=0.)
    detached_prediction = prediction.detach()
    del loss, prediction, estimates
    if regularize:
        # Each generator yield is backwarded before requesting the next view.
        with autocast(device, t):
            for key, auxiliary, part in auxiliary_losses(model, detached_prediction, batch, cfg["regularization"]):
                if not torch.isfinite(auxiliary):
                    raise FloatingPointError("Nonfinite auxiliary loss")
                (auxiliary / divisor).backward()
                total += float(auxiliary.detach())
                parts[key] = part
                del auxiliary
    return total, parts


def check_gradients(model):
    report = {}
    for prefix in ("numeric.", "decoder.", "vision_project.", "backbone."):
        params = [(n, p) for n, p in model.named_parameters() if n.startswith(prefix) and p.requires_grad]
        if not params:
            continue
        gradients = [p.grad for _, p in params if p.grad is not None]
        nonzero = sum(bool(g.abs().max() > 0) for g in gradients)
        if len(gradients) != len(params) or not nonzero or not all(torch.isfinite(g).all() for g in gradients):
            raise AssertionError(f"Missing, zero or nonfinite gradients in {prefix}")
        report[prefix] = dict(trainable_tensors=len(params), gradient_tensors=len(gradients), nonzero_tensors=nonzero)
    if model.backbone is not None:
        if any(p.grad is not None for n, p in model.backbone.named_parameters() if "lora_" not in n):
            raise AssertionError("Frozen base received gradients")
    return report


def preflight(model, cfg, generation, data, device, output, provenance, sources, digest):
    t = cfg["training"]
    sample = to_device(next(iter(DataLoader(train_dataset(generation, cfg, data),
                                          batch_size=t["micro_batch"], num_workers=0))), device)
    model.train()
    loss, parts = backward_batch(model, sample, cfg, device, regularize=bool(cfg["regularization"]["identity"] or
                                                                            cfg["regularization"]["equivariance"] or cfg["regularization"]["counterfactual"]))
    gradients = check_gradients(model)
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad(), autocast(device, t):
        before = model(sample["raw"])[-1].float()
    assert before.shape == sample["dx"].shape and torch.isfinite(before).all()
    assert before.mean(1).abs().max() < 1e-4
    # Perturb saved trainable modules then restore them, including the adapter.
    # Checking only an unchanged in-memory state would miss incomplete saves.
    with tempfile.TemporaryDirectory(prefix="roundtrip_", dir=output) as temporary:
        model.save_components(temporary)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(.01)
        model.load_components(temporary)
        with torch.no_grad(), autocast(device, t):
            after = model(sample["raw"])[-1].float()
    torch.testing.assert_close(before, after, rtol=1e-4, atol=1e-5)
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
    report = dict(passed=True, optimizer_updates=0, operation="forward/backward + perturbed save/reload; NO training",
                  environment=environment(device), config=cfg, provenance=provenance, sources=sources, fingerprint=digest,
                  loss=loss, parts=parts, shape=list(before.shape), gradients=gradients,
                  parameters=model.parameter_report(), tokens=model.last_token_info, peak_allocated_gib=peak,
                  roundtrip_max_abs_px=float((before - after).abs().max()))
    atomic_json(report, output / "preflight.json")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-geometry", type=Path, help="Numeric geometry best checkpoint, for frozen/lora residual studies")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    parser.add_argument("--progress", choices=("auto", "always", "never"), default="always")
    parser.add_argument("--stop-after", type=int, help="Stop at this absolute optimizer step, keeping the original schedule")
    args = parser.parse_args()
    cfg = read_config(args.config)
    t = cfg["training"]
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA inaccessible in this execution environment. Run preflight on the GPU host.")
        if t["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 unavailable on selected GPU")
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    if args.preflight and args.resume:
        raise ValueError("Use fresh preflight output; resume is for actual training")
    if args.stop_after is not None and not 1 <= args.stop_after <= t["steps"]:
        raise ValueError("stop-after must be within the configured budget")
    generation, provenance = data_provenance(args.data)
    if cfg["model"].get("freeze_geometry") and not (args.init_geometry or args.resume):
        raise ValueError("Frozen geometry requires --init-geometry or --resume")
    if args.init_geometry and args.resume:
        raise ValueError("Do not reinitialize on resume")
    if args.init_geometry:
        source = read_state(args.init_geometry)
        if source["config"]["model"]["mode"] != "numeric":
            raise ValueError("Initialize from a numeric geometry checkpoint")
        for key in ("architecture", "channels", "dim", "radius", "encoder", "matching"):
            if source["config"]["model"][key] != cfg["model"][key]:
                raise ValueError(f"Geometry initialization mismatch: {key}")
        if source["provenance"] != provenance:
            raise ValueError("Geometry initialization data differ")
        from afm_qwen.common import sha256
        provenance["geometry_initialization"] = dict(
            checkpoint=str(args.init_geometry.resolve()),
            weights_sha256=sha256(args.init_geometry / "new_modules.pt"),
            source_fingerprint=source["fingerprint"], step=source["step"])
    elif args.resume:
        initial = read_state(args.resume)["provenance"].get("geometry_initialization")
        if initial:
            provenance["geometry_initialization"] = initial
    digest, sources = fingerprint(cfg, provenance)
    seed_all(t["seed"])
    with run_lock(args.output):
        occupied = [p for p in args.output.iterdir() if p.name != ".lock"]
        if occupied and not args.resume:
            raise FileExistsError("Nonempty output; choose a new directory or --resume output/last. Nothing overwritten.")
        if args.resume:
            if not (args.output / "last").exists() or args.resume.resolve() != (args.output / "last").resolve():
                raise ValueError("Resume the latest checkpoint in the same output directory")
            existing = read_state(args.resume)
            if existing["fingerprint"] != digest:
                raise ValueError("Configuration, source or data changed; resume refused before loading Qwen")
            if existing["environment"]["packages"] != environment(device)["packages"]:
                raise ValueError("Dependency versions changed; use the original environment")
        model = AFMQwen(cfg["model"], device)
        if args.init_geometry:
            model.initialize_geometry(args.init_geometry)
        if args.preflight:
            preflight(model, cfg, generation, args.data, device, args.output, provenance, sources, digest)
            return
        optimizer, scheduler = optimizer_for(model, t)
        state = dict(schema_version=1, step=0, samples_seen=0, micro_steps=0, auxiliary_samples=0,
                     skipped_updates=0, elapsed_s=0., best_score=None, fingerprint=digest,
                     config=cfg, provenance=provenance, sources=sources, environment=environment(device))
        if args.resume:
            state = restore_training(model, optimizer, scheduler, args.resume, digest)
            if state["samples_seen"] != state["step"] * t["micro_batch"] * t["accumulation"]:
                raise ValueError("Checkpoint sample counter does not match optimizer budget")
            # Store continuation separately; a crash may have left log lines after
            # the last durable checkpoint. No duplicate-step merge is implicit.
        session = time.time_ns()
        atomic_json(cfg, args.output / "training_config.json")
        atomic_json(dict(environment=environment(device), parameters=model.parameter_report(), sources=sources,
                         provenance=provenance, fingerprint=digest), args.output / "environment.json")
        dataset = train_dataset(generation, cfg, args.data, start=state["samples_seen"])
        loader = DataLoader(dataset, batch_size=t["micro_batch"], num_workers=t["workers"],
                            generator=torch.Generator().manual_seed(t["seed"]),
                            pin_memory=device.type == "cuda")
        val = DataLoader(FixedDataset(args.data, "val"), batch_size=t["micro_batch"], num_workers=0,
                         generator=torch.Generator().manual_seed(0))
        iterator = iter(loader)
        stop = args.stop_after or t["steps"]
        initial_elapsed = state["elapsed_s"]
        start_time = time.monotonic()
        show = args.progress == "always" or (args.progress == "auto" and sys.stderr.isatty())
        progress = tqdm(total=t["steps"], initial=state["step"], unit="optimizer step",
                        desc=args.output.name, disable=not show, dynamic_ncols=True, mininterval=1.)
        trainable = [p for p in model.parameters() if p.requires_grad]
        with (args.output / f"train_{session}.jsonl").open("w") as log:
            while state["step"] < stop:
                model.train()
                optimizer.zero_grad(set_to_none=True)
                step = state["step"] + 1
                regularize = (step > cfg["regularization"]["start_after"] and
                              step % cfg["regularization"]["every"] == 0)
                average_loss, average_parts = 0., {}
                for micro in range(t["accumulation"]):
                    batch = to_device(next(iterator), device)
                    loss, parts = backward_batch(model, batch, cfg, device, t["accumulation"], regularize)
                    average_loss += loss / t["accumulation"]
                    for key, value in parts.items():
                        average_parts[key] = average_parts.get(key, 0.) + value / t["accumulation"]
                    state["samples_seen"] += len(batch["raw"])
                    state["micro_steps"] += 1
                    if regularize:
                        state["auxiliary_samples"] += len(batch["raw"]) * sum(
                            cfg["regularization"][key] > 0 for key in ("identity", "equivariance", "counterfactual"))
                    progress.set_postfix(micro=f"{micro+1}/{t['accumulation']}", loss=f"{average_loss:.3f}",
                                         best=state["best_score"], refresh=False)
                # BF16 uses no GradScaler: nonfinite gradients stop before an
                # optimizer update, rather than silently skipping a loop step.
                norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                state["step"] = step
                progress.update(1)
                improved = False
                if step % t["eval_every"] == 0 or step == stop:
                    before_val = rng_state()
                    with autocast(device, t):
                        report = evaluate_loader(model, val, device, include_identity=True)
                    restore_rng(before_val)
                    score = report["macro_dx_mae_px"] + .5 * report["identity_macro_dx_mae_px"]
                    if not math.isfinite(score):
                        raise FloatingPointError("Nonfinite validation score")
                    excluded = cfg["protocol"].get("heldout_train_families", [])
                    if excluded:
                        import numpy as np
                        report["inner_holdout_macro_dx_mae_px"] = float(np.mean([
                            v["dx_mae_px"] for f, v in report["by_family"].items() if f in excluded]))
                        report["inner_seen_macro_dx_mae_px"] = float(np.mean([
                            v["dx_mae_px"] for f, v in report["by_family"].items() if f not in excluded]))
                    report.update(selection_score=score, selection_identity_weight=.5, optimizer_step=step)
                    improved = state["best_score"] is None or score < state["best_score"]
                    if improved:
                        state["best_score"] = score
                    atomic_json(report, args.output / f"validation_{session}_step_{step:06d}.json")
                    tqdm.write(f"step={step} val={report['macro_dx_mae_px']:.4f} "
                               f"identity={report['identity_macro_dx_mae_px']:.4f} score={score:.4f}")
                state["elapsed_s"] = initial_elapsed + time.monotonic() - start_time
                state["peak_allocated_gib"] = (max(state.get("peak_allocated_gib") or 0.,
                                                   torch.cuda.max_memory_allocated(device) / 2**30)
                                                if device.type == "cuda" else None)
                if improved or step % t["save_every"] == 0 or step == stop:
                    save_checkpoint(model, optimizer, scheduler, args.output, state, best=improved)
                if step == 1 or step % t["log_every"] == 0 or step == stop:
                    row = dict(optimizer_step=step, samples_seen=state["samples_seen"], micro_steps=state["micro_steps"],
                               auxiliary_samples=state["auxiliary_samples"], skipped_updates=0,
                               loss=average_loss, **average_parts, grad_norm=float(norm),
                               learning_rates=[g["lr"] for g in optimizer.param_groups],
                               elapsed_s=state["elapsed_s"], best_selection_score=state["best_score"],
                               peak_allocated_gib=state["peak_allocated_gib"])
                    log.write(json.dumps(row) + "\n")
                    log.flush()
            progress.close()
        print(f"Finished at optimizer step {state['step']}; last={args.output/'last'} best={args.output/'best'}")


if __name__ == "__main__":
    main()
