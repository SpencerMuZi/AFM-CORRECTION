"""One model forward per test sample; save real predictions for report figures."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate_qwen import load_model
from afm_exp.dataset import FixedDataset
from afm_exp.model import warp_rows
from afm_exp.objectives import evaluate_loader
from afm_qwen.checkpoint import read_state
from afm_qwen.common import ROOT, atomic_json, autocast, data_provenance, environment, sha256
from afm_qwen.evaluation import cluster_ci, small_model_comparisons, write_samples


class RecordingModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.predictions = []

    def forward(self, raw):
        estimates = self.model(raw)
        dx = estimates[-1].detach().float()
        corrected = warp_rows(raw, dx)
        self.predictions.extend(zip(dx.cpu().numpy(), corrected[:, 0].cpu().numpy()))
        return estimates


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    args = ap.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose fresh output; completed reports are never overwritten")
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    model, best = load_model(args.run / "best", device)
    last = read_state(args.run / "last")
    _, provenance = data_provenance(args.data)
    if provenance != best["provenance"]:
        raise ValueError("Data config/manifests changed")
    training = best["config"]["training"]
    recorder = RecordingModel(model)
    doc = dict(checkpoint=str((args.run / "best").resolve()), step=best["step"],
               config=best["config"], best_selection_score=best["best_score"],
               evaluation_role="post-training PILOT diagnostic; never used for checkpoint selection",
               total_training={k: last.get(k) for k in ("step", "samples_seen", "micro_steps", "auxiliary_samples",
                                                       "skipped_updates", "elapsed_s", "peak_allocated_gib")},
               selected_checkpoint_budget={k: best.get(k) for k in ("step", "samples_seen", "elapsed_s")},
               environment=environment(device), data_provenance=provenance, splits={})
    for split in ("test_id", "test_shape_ood", "test_drift_ood", "test_zero"):
        dataset = FixedDataset(args.data, split)
        loader = DataLoader(dataset, batch_size=training["micro_batch"], num_workers=0)
        recorder.predictions = []
        started = time.perf_counter()
        with autocast(device, training):
            report = evaluate_loader(recorder, tqdm(loader, desc=f"{args.run.name}/{split}"), device)
        if len(recorder.predictions) != len(dataset):
            raise AssertionError("Prediction count differs from fixed dataset")
        folder = args.output / split
        folder.mkdir()
        for record, sample, (dx, corrected) in zip(dataset.records, report["samples"], recorder.predictions):
            if record["id"] != sample["id"]:
                raise AssertionError("Prediction/manifest order differs")
            sample["surface_id"] = record["surface_id"]
            sample["drift_kind"] = record["drift_kind"]
            sample["rq_signed_error_nm"] = sample["corrected_rq_nm"] - sample["clean_rq_nm"]
            sample["predicted_abs_dx_mean_px"] = float(np.mean(np.abs(dx)))
            sample["predicted_dx_ptp_px"] = float(np.ptp(dx))
            np.savez_compressed(folder / f"{record['id']}.npz", dx=dx, corrected=corrected)
        report["manifest_sha256"] = sha256(args.data / "manifests" / f"{split}.jsonl")
        report["evaluation_wall_s"] = time.perf_counter() - started
        report["paired_surface_ci_vs_no_correction"] = cluster_ci(report, dataset.records)
        report["small_model_comparisons"] = small_model_comparisons(
            report, dataset.records, split, ROOT.parent / "AFM_DriftCorrection_Exp1")
        write_samples(folder / "per_image.csv", report["samples"])
        doc["splits"][split] = report
        atomic_json(doc, args.output / "all_metrics.json")
        recorder.predictions = []
    # Same warmed model-only latency protocol as evaluate_qwen.py. Includes raw
    # rendering and processor, excludes NPZ serialization and metric reductions.
    sample = FixedDataset(args.data, "val")[0]["raw"][None].to(device)
    times = []
    with torch.no_grad(), autocast(device, training):
        for index in range(13):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            model(sample)
            torch.cuda.synchronize(device)
            if index >= 3:
                times.append(time.perf_counter() - start)
    doc["inference"] = dict(median_single_image_ms=float(np.median(times) * 1000),
                            p90_single_image_ms=float(np.percentile(times, 90) * 1000),
                            timed_images=10, warmup_images=3,
                            includes="renderer + processor + model; excludes serialization/metrics",
                            tokens=model.last_token_info,
                            peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30)
    atomic_json(doc, args.output / "all_metrics.json")
    print(json.dumps({split: value["macro_dx_mae_px"] for split, value in doc["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
