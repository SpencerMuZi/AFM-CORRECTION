"""Score frozen v7 checkpoints on synthetic scans, real gratings, or isolated latency."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import torch

from afm_benchmark.common import autocast, configure_runtime, restore_state, sha256, sync, write_json
from afm_benchmark.traditional import mean_reference_dx
from .experiment import CONFIGS, HERE, METHODS, Scans, constrained, jsonl, setup, warp
from .methods import make_model
from .train import model_spec


def csv_write(path, rows):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, newline="", delete=False) as stream:
        temp = Path(stream.name)
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def save_scan(path, **arrays):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def motion_scores(pred, target, mode):
    if not (np.isfinite(pred).all() and np.isfinite(target).all()):
        return {"dx_mae_nm": None, "dy_mae_nm": None, "epe_nm": None}
    error = pred - target
    return {"dx_mae_nm": float(np.mean(np.abs(error[0]))),
            "dy_mae_nm": float(np.mean(np.abs(error[1]))) if mode == "XY" else None,
            "epe_nm": float(np.linalg.norm(error, axis=0).mean()) if mode == "XY" else None}


def height_rmse(image, clean, mask):
    if not mask.any() or not np.isfinite(image[mask]).all():
        return None
    return float(np.sqrt(np.mean(np.square(image[mask] - clean[mask], dtype=np.float64))))


def predict(model, raw, pitch, identity, device):
    raw = torch.as_tensor(np.ascontiguousarray(raw), dtype=torch.float32, device=device)[None, None]
    pitch = torch.as_tensor(pitch, dtype=torch.float32, device=device)[None]
    with autocast(device, identity["settings"]["precision"]):
        curves, _ = model(raw, pitch)
    curves = constrained(curves, pitch, identity["settings"]["max_y_gradient"])
    image, support = warp(raw, curves, pitch)
    return curves[0].cpu().numpy(), image[0].cpu().numpy(), support[0].cpu().numpy()


def periodic_miss(pred, gt, clean, pitch):
    """Flag candidate whole-period shifts using the clean row autocorrelation."""
    signal = clean - clean.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(signal, n=2 * signal.shape[1], axis=1)) ** 2
    autocorrelation = np.fft.irfft(power.mean(0))
    peaks, _ = find_peaks(autocorrelation[:clean.shape[1] // 3], distance=4)
    strong = peaks[(peaks >= 5) & (autocorrelation[peaks] > .45 * autocorrelation[0])]
    if not len(strong):
        return None
    period = strong[0] * pitch[0]
    return bool(np.mean(np.abs(pred[0] - gt[0]) >= period * .75) >= .10)


def synthetic_roi(common_mask, pitch):
    height, width = common_mask.shape
    margin_x, margin_y = (np.ceil(np.array([50., 35.]) / pitch) + 1).astype(int)
    interior = np.zeros_like(common_mask)
    interior[margin_y:height - margin_y, margin_x:width - margin_x] = True
    return common_mask & interior


def synthetic(model, scans, identity, device, output):
    folder = output / "synthetic_arrays"
    folder.mkdir(exist_ok=True)
    rows = []
    for index, record in enumerate(scans.records):
        batch = scans[index]
        raw, clean, pitch, target, roi = (batch["raw"][0], batch["clean"], batch["pitch"],
                                           batch["gt"], batch["support"])
        roi = synthetic_roi(roi, pitch)
        curves, corrected, support = predict(model, raw, pitch, identity, device)
        scores = motion_scores(curves, target, identity["view"]["mode"])
        coverage = float(support[roi].mean())
        failure = None
        if scores["dx_mae_nm"] is None or not np.isfinite(corrected[roi]).all():
            failure = "nonfinite_prediction"
        elif coverage < 1.:
            failure = "incomplete_fixed_roi"
        row = dict(config=identity["config"], method=identity["method"], seed=identity["seed"],
                   mode=identity["view"]["mode"], split="test", sample_id=record["sample_id"],
                   surface_id=record["parent_surface_id"], morphology=record["morphology"],
                   angle_deg=record["angle_deg"], coverage=coverage, failure=failure,
                   height_rmse_nm=height_rmse(corrected, clean, roi),
                   raw_height_rmse_nm=height_rmse(raw, clean, roi),
                   periodic_miss=periodic_miss(curves, target, clean, pitch), **scores)
        row.update({f"raw_{key}": val for key, val in
                    motion_scores(np.zeros_like(target), target, identity["view"]["mode"]).items()})
        save_scan(folder / f"{record['sample_id']}.npz", curves_nm=curves, corrected_nm=corrected,
                  predicted_support=support, scoring_roi=roi)
        rows.append(row)
        if (index + 1) % 96 == 0:
            print(f"Synthetic evaluated {index + 1}/{len(scans)}", flush=True)
    csv_write(output / "synthetic.csv", rows)


def fixed_real_roi(shape, pitch):
    height, width = shape
    x_pad, y_pad = np.ceil(np.array([80., 60.]) / pitch).astype(int)
    return (slice(y_pad, height - y_pad), slice(x_pad, width - x_pad))


def grating_edges(image, pitch):
    """Track signed edge extrema along lines, then report normal-distance geometry."""
    rows, width = image.shape
    guide = mean_reference_dx(image)
    columns = np.arange(width, dtype=float)
    margin = int(np.ceil(np.abs(guide).max())) + 3
    if 2 * margin >= width - 10:
        raise ValueError("edge_tracking_outside_roi")
    profile = np.median(np.stack([
        np.interp(columns + delta, columns, line) for line, delta in zip(image, guide)
    ]), axis=0)
    profile_grad = gaussian_filter1d(profile, 1.3, order=1)
    threshold = .24 * np.max(np.abs(profile_grad[margin:width - margin]))
    if threshold <= 1e-6:
        raise ValueError("flat_grating_profile")
    gradients = gaussian_filter1d(image, 1.3, order=1, axis=-1)
    groups = []
    for sign in (1, -1):
        anchors = find_peaks(sign * profile_grad, prominence=threshold, distance=8)[0]
        anchors = anchors[(anchors >= margin) & (anchors < width - margin)]
        if len(anchors) < 3:
            raise ValueError("insufficient_grating_edges")
        neighbor_gap = np.median(np.diff(anchors))
        radius = int(np.clip(np.floor(neighbor_gap / 5), 3, 14))
        traces = []
        for anchor in anchors:
            centers = np.rint(anchor + guide).astype(int)
            choices = centers[:, None] + np.arange(-radius, radius + 1)
            if choices.min() < 1 or choices.max() >= width - 1:
                continue
            trial = sign * np.take_along_axis(gradients, choices, 1)
            maxima = trial.argmax(1)
            native_rows = np.arange(rows)
            peak = choices[native_rows, maxima]
            a, b, c = [sign * gradients[native_rows, peak + offset] for offset in (-1, 0, 1)]
            fraction = np.divide(.5 * (a - c), a - 2 * b + c, out=np.zeros_like(b),
                                 where=np.abs(a - 2 * b + c) > 1e-10)
            if np.mean((b < .5 * threshold) | (maxima == 0) | (maxima == 2 * radius)) > .15:
                continue
            traces.append((peak + np.clip(fraction, -.5, .5)) * pitch[0])
        if len(traces) < 3:
            raise ValueError("unreliable_grating_edge_tracks")
        groups.append(np.array(traces))
    return groups


def grating_metrics(edges, y_pitch, normalizer=None):
    rows = edges[0].shape[1]
    y = np.arange(rows, dtype=float) * y_pitch
    yc = y - y.mean()
    all_edges = np.concatenate(edges, axis=0)
    slope = (all_edges * yc).sum(1) / (yc ** 2).sum()
    if normalizer is None:
        normalizer = float(np.hypot(1., np.median(slope)))
    residual = (all_edges - all_edges.mean(1, keepdims=True) - slope[:, None] * yc) / normalizer
    spacing = np.concatenate([np.diff(group, axis=0).ravel() for group in edges]) / normalizer
    median = np.median(spacing)
    return {"edge_rmse_nm": float(np.sqrt(np.mean(residual ** 2))),
            "pitch_mad_nm": float(np.median(np.abs(spacing - median))),
            "pitch_median_nm": float(median), "edge_count": int(len(all_edges))}, normalizer


def real(model, root, identity, device, output):
    folder = output / "real_arrays"
    folder.mkdir(exist_ok=True)
    rows = []
    for record in jsonl(root / "real_afm_68/manifest.jsonl"):
        pitch = np.array(record["csv_axis_pitch_nm"], dtype=np.float32)
        raw_m = np.loadtxt(root / record["original_csv"], delimiter=",")
        offset = float(np.median(raw_m)) * 1e9
        raw = (raw_m * 1e9 - offset).astype(np.float32)
        roi = fixed_real_roi(raw.shape, pitch)
        # CSV columns represent the fast sampling order. The instrument labels that physical axis Y.
        curves, corrected, support = predict(model, raw, pitch, identity, device)
        row = dict(config=identity["config"], method=identity["method"], seed=identity["seed"],
                   mode=identity["view"]["mode"], morphology="B", sample_id=record["sample_id"],
                   fast_instrument_axis=record["instrument_fast_scan_label"],
                   coverage=float(support[roi].mean()), failure=None, raw_failure=None)
        try:
            baseline, normalizer = grating_metrics(grating_edges(raw[roi], pitch), pitch[1])
            row.update({f"raw_{key}": val for key, val in baseline.items()})
        except ValueError as exc:
            row["raw_failure"] = str(exc)
            baseline, normalizer = {}, None
        try:
            if row["coverage"] < 1.:
                raise ValueError("incomplete_fixed_roi")
            if not np.isfinite(corrected[roi]).all():
                raise ValueError("nonfinite_prediction")
            metrics, _ = grating_metrics(grating_edges(corrected[roi], pitch), pitch[1], normalizer)
            row.update(metrics)
            if baseline:
                row.update({f"delta_{key}": metrics[key] - baseline[key] for key in
                            ("edge_rmse_nm", "pitch_mad_nm", "pitch_median_nm")})
        except ValueError as exc:
            row["failure"] = str(exc)
        save_scan(folder / f"{record['sample_id']}.npz", raw_nm=raw, corrected_nm=corrected,
                  curves_nm=curves, supported=support, pitch_nm=pitch, height_offset_nm=offset,
                  roi=np.asarray([(part.start, part.stop) for part in roi]))
        rows.append(row)
    csv_write(output / "real.csv", rows)


def profile(model, scans, identity, device, output):
    if device.type != "cuda":
        raise ValueError("The profile phase requires CUDA")
    buckets = [[i for i, row in enumerate(scans.records)
                if row["morphology"] == kind and row["angle_deg"] == angle]
               for kind in "ABC" for angle in (0, 90)]
    selected = [candidates[i] for i in range(16) for candidates in buckets]
    inputs = [(sample["raw"][0], sample["pitch"]) for sample in (scans[i] for i in selected)]
    for raw, pitch in inputs[:12]:
        predict(model, raw, pitch, identity, device)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for raw, pitch in inputs:
        sync(device)
        start = time.perf_counter()
        predict(model, raw, pitch, identity, device)
        sync(device)
        times.append((time.perf_counter() - start) * 1000)
    write_json(output / "profile.json", {
        "config": identity["config"], "method": identity["method"], "seed": identity["seed"],
        "samples": len(times), "batch": 1, "warmup": 12, "shape": list(inputs[0][0].shape),
        "gpu": torch.cuda.get_device_name(device), "precision": identity["settings"]["precision"],
        "model_spec": identity["spec"], "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
    })


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, choices=CONFIGS)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--run-root", type=Path, default=HERE / "runs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--phase", choices=("evaluate", "profile"), default="evaluate")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this process")
    configure_runtime()
    expected, root, output = setup(args.config, args.method, args.run_root)
    checkpoint = output / "best.pt"
    if not checkpoint.is_file() or json.loads((output / "status.json").read_text())["status"] != "completed":
        parser.error(f"Expected completed training and a best checkpoint at {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    identity = state["identity"]
    for key in ("config", "method", "dataset_sha256", "views_sha256"):
        if expected[key] != identity[key]:
            raise ValueError(f"Checkpoint {key} differs from the requested experiment")
    with (output / f"{args.phase}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = model_spec(identity, output.parent.parent)
        if spec != identity["spec"]:
            raise ValueError("Checkpoint Qwen base differs from the campaign pin")
        model = make_model(identity["method"], spec, identity["view"]["mode"], device)
        restore_state(model, state["model"])
        del state
        model.eval()
        scans = Scans(root, identity["view"], "test")
        if args.phase == "profile":
            profile(model, scans, identity, device, output)
        else:
            synthetic(model, scans, identity, device, output)
            real(model, root, identity, device, output)
            write_json(output / "evaluation.json", dict(
                checkpoint_sha256=sha256(checkpoint), synthetic_records=len(scans), real_records=68,
                evaluated_with=os.environ.get("CUDA_VISIBLE_DEVICES"), status="completed"
            ))


if __name__ == "__main__":
    main()
