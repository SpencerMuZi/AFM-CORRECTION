"""Evaluate frozen test splits, retaining the original ground-truth valid mask."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from afm_exp.dataset import FixedDataset
from afm_exp.model import warp_rows
from afm_generalization.evaluation import evaluate_loader
from afm_exp.visualize import comparison
from afm_qwen.checkpoint import read_state
from afm_qwen.common import ROOT, atomic_json, autocast, data_provenance, environment, seed_all, sha256, to_device
from afm_qwen.evaluation import cluster_ci, small_model_comparisons, write_samples
from afm_generalization.model import GeometryQwen as AFMQwen


def load_model(checkpoint, device):
    state = read_state(checkpoint)
    seed_all(state["config"]["training"]["seed"])
    model = AFMQwen(state["config"]["model"], device)
    model.load_components(checkpoint)
    model.eval()
    return model, state


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    ap.add_argument("--splits", nargs="+", choices=("val", "test_id", "test_shape_ood", "test_drift_ood", "test_zero"),
                    default=["test_id", "test_shape_ood", "test_drift_ood", "test_zero"])
    ap.add_argument("--reference-root", type=Path, default=ROOT.parent / "AFM_DriftCorrection_Exp1")
    args = ap.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a fresh evaluation output directory")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    else:
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    model, state = load_model(args.checkpoint, device)
    _, provenance = data_provenance(args.data)
    training_provenance = {k: v for k, v in state["provenance"].items() if k != "geometry_initialization"}
    if provenance != training_provenance:
        raise ValueError("Evaluation generation config/train-val manifests differ from checkpoint")
    t = state["config"]["training"]
    from afm_generalization.common import fingerprint
    digest, _ = fingerprint(state["config"], state["provenance"])
    if digest != state["fingerprint"]:
        raise ValueError("Evaluation source differs from training; use original sources")
    results = dict(checkpoint=str(args.checkpoint.resolve()), step=state["step"],
                   best_selection_score=state["best_score"], config=state["config"],
                   budget={k: state.get(k) for k in ("samples_seen", "auxiliary_samples", "micro_steps", "skipped_updates",
                                                     "elapsed_s", "peak_allocated_gib")},
                   environment=environment(device), splits={}, data_provenance=provenance)
    args.output.mkdir(parents=True, exist_ok=True)
    for split in tqdm(args.splits, desc="Evaluation splits"):
        ds = FixedDataset(args.data, split)
        loader = DataLoader(ds, batch_size=t["micro_batch"], num_workers=0)
        predictions = []
        with autocast(device, t):
            report = evaluate_loader(model, loader, device, include_identity=split == "val",
                                     predictions=predictions)
        for sample in report["samples"]:
            # Signed Rq error supplements the absolute deviation from Exp1.
            sample["rq_signed_error_nm"] = sample["corrected_rq_nm"] - sample["clean_rq_nm"]
        report["manifest_sha256"] = sha256(args.data / "manifests" / f"{split}.jsonl")
        if split == "val":
            report["selection_score"] = report["macro_dx_mae_px"] + .5 * report["identity_macro_dx_mae_px"]
        report["paired_surface_ci_vs_no_correction"] = cluster_ci(report, ds.records)
        report["small_model_comparisons"] = small_model_comparisons(report, ds.records, split, args.reference_root)
        folder = args.output / split
        folder.mkdir()
        write_samples(folder / "per_image.csv", report["samples"])
        # Quantitative predictions AND a clearly labelled network PNG for every sample.
        with torch.no_grad():
            for record, predicted in tqdm(zip(ds.records, predictions), total=len(ds.records),
                                               desc=f"{split} outputs", leave=False):
                with np.load(args.data / record["npz"], allow_pickle=False) as arrays:
                    raw = torch.from_numpy(arrays["raw"].copy())[None, None].to(device)
                    dx = torch.from_numpy(predicted)[None].to(device)
                    corrected = warp_rows(raw, dx)[0, 0].cpu().numpy()
                    np.savez_compressed(folder / f"{record['id']}.npz", dx=predicted, corrected=corrected)
                    comparison(folder / f"{record['id']}.png", arrays,
                               f"NETWORK prediction | {record['id']}", predicted=predicted)
        results["splits"][split] = report
        atomic_json(results, args.output / "all_metrics.json")
    # Warmed, synchronized model latency; includes renderer + processor CPU work,
    # excludes disk I/O and weight loading. Not amortized by batch inference.
    sample = to_device(next(iter(DataLoader(FixedDataset(args.data, args.splits[0]), batch_size=1))), device)
    timings = []
    with torch.no_grad(), autocast(device, t):
        for iteration in range(13):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            model(sample["raw"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if iteration >= 3:
                timings.append(time.perf_counter() - start)
    results["inference"] = dict(median_single_image_ms=float(np.median(timings) * 1000),
                                p90_single_image_ms=float(np.percentile(timings, 90) * 1000),
                                timed_images=len(timings), warmup_images=3, includes="render + processor + model",
                                tokens=model.last_token_info,
                                peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None)
    atomic_json(results, args.output / "all_metrics.json")
    print(json.dumps({s: v["macro_dx_mae_px"] for s, v in results["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
