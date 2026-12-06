"""Run the existing Ophus implementation on the frozen v2 test pairs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import platform
import time

import numpy as np

import os
from scipy.ndimage import map_coordinates

from afm_benchmark.common import ROOT, sha256, write_json

os.environ.setdefault("MPLCONFIGDIR", "/tmp/icme2027-v7-mpl")
from comparison_experiments.v6.reports.orthogonal_20261120.ophus_reference import (
    nominal_origins, solve_reference,
)
from .dataset_geometry import inverse_scan
from .evaluate import csv_write, height_rmse, motion_scores, save_scan, synthetic_roi
from .experiment import HERE, jsonl


def resample(image, size):
    rows = (np.arange(size) + .5) * (image.shape[0] / size) - .5
    columns = (np.arange(size) + .5) * (image.shape[1] / size) - .5
    return map_coordinates(image, np.meshgrid(rows, columns, indexing="ij"), order=1, mode="nearest")


def solve(job):
    root, pair, mode, out = job
    pair_id = pair["pair_id"]
    result_path = out / f"{pair_id}.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    suffix = mode.lower()
    data = []
    for entry in pair["scans"]:
        with np.load(root / entry["arrays"]) as record:
            data.append({key: record[key] for key in (
                f"raw_{suffix}", "clean", "pitch_nm", "valid_mask_common", "dx_nm", f"dy_{suffix}_nm"
            )})
    shape = data[0]["clean"].shape
    size = shape[0]
    fov = pair["fov_nm"][0]
    iso_pitch = fov / size
    a, b = [resample(scan[f"raw_{suffix}"], size) for scan in data]
    # The v6 Ophus port's B frame has fast -Y and slow +X. V2 records +Y/-X.
    rows, fused = [], {}
    start = time.perf_counter()
    try:
        state = solve_reference(a, b[::-1, ::-1], steps=32, linear_steps=2, search=.08)
        seconds = time.perf_counter() - start
        origins = state["scan_origins_px"]
        directions = state["scan_directions"]
        if not np.isfinite(origins).all():
            raise ValueError("nonfinite_line_origins")
        offsets = origins - nominal_origins(size, state["corrected_nm"].shape, directions)
        # Array world basis is (row, column). Slow normals follow the port's line order.
        slow = np.array([[1., 0.], [0., 1.]])
        fast_nm = -np.einsum("sdr,sd->sr", offsets, directions) * iso_pitch
        slow_nm = -np.einsum("sdr,sd->sr", offsets, slow) * iso_pitch
        curves = np.stack((fast_nm, slow_nm), axis=1)
        curves[1] = -curves[1, :, ::-1]
        curves -= curves.mean(axis=-1, keepdims=True)
        if mode == "X":
            curves[:, 1] = 0
        # Enforce the same continuous slow-axis gradient cap as the single-scan models.
        else:
            largest = np.max(np.abs(np.diff(curves[:, 1], axis=1)), axis=1)
            y_pitch = np.asarray([item["pitch_nm"][1] for item in data])
            curves[:, 1] *= np.minimum(1., .35 * y_pitch / np.maximum(largest, 1e-9))[:, None]

        translation = offsets.mean(axis=(0, 2))
        canvas_start = (np.asarray(state["corrected_nm"].shape) - size) / 2
        index = np.arange(size)
        grid = np.meshgrid(index + canvas_start[0] + translation[0] + .25,
                           index + canvas_start[1] + translation[1] + .25, indexing="ij")
        fused_image = map_coordinates(state["corrected_nm"], grid, order=1, mode="constant")
        d0, d1 = [map_coordinates(d / 4, grid, order=1, mode="constant") for d in state["density"]]
        iso_roi = resample(synthetic_roi(data[0]["valid_mask_common"], data[0]["pitch_nm"]).astype(float),
                           size) >= .999
        fused = dict(pair_id=pair_id, mode=mode, morphology=pair["morphology"], seconds=seconds,
                     coverage=float((np.maximum(d0, d1)[iso_roi] >= .95).mean()),
                     height_rmse_nm=height_rmse(fused_image, resample(data[0]["clean"], size), iso_roi))
        arrays = dict(fused_height_nm=fused_image, curves_nm=curves)
        for i, (entry, scan) in enumerate(zip(pair["scans"], data)):
            clean, pitch = scan["clean"], scan["pitch_nm"]
            roi = synthetic_roi(scan["valid_mask_common"], pitch)
            coords, support = inverse_scan(*curves[i], shape, pitch)
            corrected = map_coordinates(scan[f"raw_{suffix}"], coords, order=1, mode="nearest")
            truth = np.stack((scan["dx_nm"], scan[f"dy_{suffix}_nm"]))
            coverage = float(support[roi].mean())
            rows.append(dict(pair_id=pair_id, mode=mode, morphology=pair["morphology"],
                             angle_deg=entry["angle_deg"], sample_id=entry["sample_id"],
                             coverage=coverage, failure="incomplete_fixed_roi" if coverage < 1 else None,
                             height_rmse_nm=height_rmse(corrected, clean, roi),
                             **motion_scores(curves[i], truth, mode)))
            arrays[f"corrected_{i}_nm"] = corrected
            arrays[f"supported_{i}"] = support
        save_scan(out / f"{pair_id}.npz", **arrays)
    except (ValueError, RuntimeError, FloatingPointError, IndexError, np.linalg.LinAlgError) as exc:
        message = f"{type(exc).__name__}: {exc}"
        rows = [dict(pair_id=pair_id, mode=mode, morphology=pair["morphology"], sample_id=item["sample_id"],
                     angle_deg=item["angle_deg"], coverage=0, failure=message) for item in pair["scans"]]
        fused = dict(pair_id=pair_id, mode=mode, morphology=pair["morphology"], coverage=0,
                     seconds=time.perf_counter() - start, failure=message)
    result = dict(scans=rows, fused=fused)
    write_json(result_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("X", "XY", "both"), default="both")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run-root", type=Path, default=HERE / "runs")
    args = parser.parse_args()
    root = ROOT / "dataset_v2"
    pairs = jsonl(root / "test/pairs.jsonl")
    for mode in ("X", "XY") if args.mode == "both" else (args.mode,):
        out = args.run_root.resolve() / "ophus" / mode
        parts = out / "pairs"
        parts.mkdir(parents=True, exist_ok=True)
        with (out / "solve.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            identity = {"manifest_sha256": sha256(root / "test/pairs.jsonl"),
                        "dataset_sha256": sha256(root / "provenance.json"),
                        "solver_sha256": sha256(Path(__file__)),
                        "port_sha256": sha256(ROOT / "comparison_experiments/v6/reports/orthogonal_20261120/ophus_reference.py"),
                        "mode": mode, "cpu": platform.processor() or platform.machine(), "scans_per_pair": 2}
            meta = out / "provenance.json"
            if meta.exists() and json.loads(meta.read_text()) != identity:
                raise ValueError(f"Ophus provenance changed. Use a new --run-root for {mode}.")
            write_json(meta, identity)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(solve, (root, pair, mode, parts)) for pair in pairs]
                results = []
                for i, future in enumerate(as_completed(futures), 1):
                    results.append(future.result())
                    if i % 24 == 0:
                        print(f"Ophus {mode} {i}/{len(pairs)} pairs", flush=True)
            records = sorted((row for result in results for row in result["scans"]), key=lambda row: row["sample_id"])
            fused = sorted((result["fused"] for result in results), key=lambda row: row["pair_id"])
            csv_write(out / "target_scans.csv", records)
            csv_write(out / "fused_pairs.csv", fused)


if __name__ == "__main__":
    main()
