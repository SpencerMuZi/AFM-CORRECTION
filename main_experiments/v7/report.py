"""Aggregate surface-paired synthetic results, real gratings, and inference costs."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from afm_benchmark.common import ROOT, write_json
from .evaluate import csv_write
from .experiment import CONFIGS, HERE, METHODS, jsonl


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def values(rows, key):
    return [float(row[key]) for row in rows if row.get(key) not in ("", None)]


def stats(rows, key):
    numbers = values(rows, key)
    return {f"{key}_mean": float(np.mean(numbers)) if numbers else None,
            f"{key}_median": float(np.median(numbers)) if numbers else None,
            f"{key}_p90": float(np.percentile(numbers, 90)) if numbers else None,
            f"{key}_usable": len(numbers)}


def by_surface(rows, metrics):
    surfaces = defaultdict(list)
    for row in rows:
        surfaces[row["surface_id"]].append(row)
    result = []
    for surface, items in sorted(surfaces.items()):
        item = dict(surface_id=surface, morphology=items[0]["morphology"])
        for metric in metrics:
            measured = values(items, metric)
            item[metric] = float(np.mean(measured)) if len(measured) == len(items) else None
        result.append(item)
    return result


def synthetic_table(rows, metrics):
    surface = by_surface(rows, metrics)
    groups = {kind: [row for row in surface if row["morphology"] == kind] for kind in "ABC"}
    table = []
    for kind, items in groups.items():
        scans = [row for row in rows if row["morphology"] == kind]
        item = dict(morphology=kind, n_surfaces=len(items), n_scans=len(scans),
                    failures=sum(bool(row.get("failure")) for row in scans),
                    periodic_misses=sum(row.get("periodic_miss") == "True" for row in scans))
        for key in metrics:
            item.update(stats(items, key))
        item.update(stats(scans, "coverage"))
        table.append(item)
    overall = dict(morphology="macro_ABC", n_surfaces=len(surface), n_scans=len(rows),
                   failures=sum(row["failures"] for row in table),
                   periodic_misses=sum(row["periodic_misses"] for row in table))
    for key in (*metrics, "coverage"):
        for stat in ("mean", "p90", "median"):
            metric = f"{key}_{stat}"
            candidates = [row[metric] for row in table if row[metric] is not None]
            overall[metric] = float(np.mean(candidates)) if len(candidates) == 3 else None
        overall[f"{key}_usable"] = sum(item[f"{key}_usable"] for item in table)
    return [overall, *table]


def paired(scope, method, config, morphology, a, b, metrics):
    a = {row["surface_id"]: row for row in by_surface(a, metrics)}
    b = {row["surface_id"]: row for row in by_surface(b, metrics)}
    keys = sorted(set(a) & set(b))
    rows = []
    for metric in metrics:
        series = [a[key][metric] - b[key][metric] for key in keys
                  if a[key][metric] is not None and b[key][metric] is not None]
        rows.append(dict(scope=scope, method=method, config=config, morphology=morphology, metric=metric,
                         paired_surfaces=len(series), expected_surfaces=len(keys),
                         mean_delta_nm=float(np.mean(series)) if series else None,
                         median_delta_nm=float(np.median(series)) if series else None,
                         p90_delta_nm=float(np.percentile(series, 90)) if series else None))
    return rows


def example_figure(root, runs, report, data, config):
    if not all((config, method) in data for method in METHODS):
        return
    records = {row["sample_id"]: row for row in jsonl(root / "test/manifest.jsonl")}
    method_rows = {method: {row["sample_id"]: row for row in data[config, method]} for method in METHODS}
    mode = "X" if config == "1" else "XY"
    cols = ("Clean", f"Observed {mode}", "Numeric v6", "Qwen")
    row_groups = []
    for kind in "ABC":
        options = [row for row in data[config, "numeric"] if row["morphology"] == kind
                   and row["height_rmse_nm"] and method_rows["qwen"][row["sample_id"]]["height_rmse_nm"]]
        if options:
            target = np.median(values(options, "raw_height_rmse_nm"))
            row_groups.append(("Representative", min(
                options, key=lambda row: abs(float(row["raw_height_rmse_nm"]) - target)
                )["sample_id"]))
    error_cases = []
    for method in METHODS:
        rows = data[config, method]
        ranked = [row for row in rows if row["height_rmse_nm"] and row["raw_height_rmse_nm"]]
        if ranked:
            selected = max(ranked, key=lambda row: (bool(row["failure"]), row["periodic_miss"] == "True",
                           float(row["height_rmse_nm"]) / max(float(row["raw_height_rmse_nm"]), 1e-8)))
            error_cases.append((f"{method} difficult", selected["sample_id"]))
    if not row_groups:
        return
    row_groups += error_cases
    size = 220
    canvas = Image.new("RGB", (len(cols) * (size + 18) + 18, 54 + len(row_groups) * (size + 36)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    for col, title in enumerate(cols):
        draw.text((18 + col * (size + 18), 12), title, fill="black", font=font)
    selected = []
    for index, (tag, sample_id) in enumerate(row_groups):
        record = records[sample_id]
        by_method = {}
        with np.load(root / record["arrays"]) as data_file:
            clean, observed = data_file["clean"], data_file[f"raw_{mode.lower()}"]
        for method in METHODS:
            with np.load(runs / config / method / "synthetic_arrays" / (sample_id + ".npz")) as arrays:
                by_method[method] = arrays["corrected_nm"]
        lo, hi = np.percentile(clean, [1, 99])
        for col, image in enumerate((clean, observed, *by_method.values())):
            image = np.nan_to_num(image, nan=lo, posinf=hi, neginf=lo)
            pixels = np.rint(np.clip((image - lo) / (hi-lo), 0, 1) * 255).astype(np.uint8)
            tile = ImageOps.colorize(Image.fromarray(pixels), "#160b28", "#ffdc85")
            canvas.paste(tile.resize((size, size), Image.Resampling.BICUBIC),
                         (18 + col * (size + 18), 52 + index * (size + 36)))
        category = tag
        draw.text((18, 56 + index * (size + 36) + size),
                  f"{category} · {record['morphology']} · {sample_id}", fill="black", font=font)
        selected.append({"category": category, "sample_id": sample_id})
    canvas.save(report / f"synthetic_examples_{mode}.png")
    write_json(report / f"synthetic_examples_{mode}.json", selected)


def real_examples(runs, destination, real_data):
    relevant = ("2", "4-B")
    if not all((config, method) in real_data for config in relevant for method in METHODS):
        return
    lookups = {key: {row["sample_id"]: row for row in values} for key, values in real_data.items()}
    all_rows = real_data["4-B", "qwen"]
    usable = [row for row in all_rows if row.get("delta_edge_rmse_nm") not in (None, "")]
    if not usable:
        return
    representative = float(np.median([float(row["delta_edge_rmse_nm"]) for row in usable]))
    selected = [
        ("Median paired change", min(usable, key=lambda row: abs(float(row["delta_edge_rmse_nm"]) - representative))),
        ("Largest edge residual increase", max(usable, key=lambda row: float(row["delta_edge_rmse_nm"]))),
    ]
    columns = ("Observed", "Numeric XY", "Qwen XY", "Numeric XY / B held out", "Qwen XY / B held out")
    size, spacing, row_height = 240, 12, 292
    canvas = Image.new("RGB", (len(columns) * (size + spacing) + spacing, 42 + row_height * len(selected)),
                       "white")
    draw, font = ImageDraw.Draw(canvas), ImageFont.truetype("DejaVuSans.ttf", 15)
    for i, title in enumerate(columns):
        draw.text((spacing + i * (size + spacing), 10), title, fill="black", font=font)
    sources = []
    for i, (label, row) in enumerate(selected):
        sample_id = row["sample_id"]
        images = []
        for config in relevant:
            for method in METHODS:
                path = runs / config / method / "real_arrays" / (sample_id + ".npz")
                with np.load(path) as data:
                    roi = tuple(slice(*item) for item in data["roi"])
                    if not images:
                        images.append(data["raw_nm"][roi])
                        pitch = data["pitch_nm"]
                    images.append(data["corrected_nm"][roi])
        lo, hi = np.percentile(images[0], [1, 99])
        y = 38 + i * row_height
        for col, img in enumerate(images):
            normalized = np.clip((np.nan_to_num(img, nan=lo) - lo) / max(hi - lo, 1e-8), 0, 1)
            tile = ImageOps.colorize(Image.fromarray(np.rint(normalized * 255).astype(np.uint8)),
                                     "#160b28", "#ffdc85")
            width_nm, height_nm = img.shape[1] * pitch[0], img.shape[0] * pitch[1]
            scale = size / max(width_nm, height_nm)
            shape = int(round(width_nm * scale)), int(round(height_nm * scale))
            x = spacing + col * (size + spacing) + (size - shape[0]) // 2
            canvas.paste(tile.resize(shape, Image.Resampling.BICUBIC), (x, y + (size - shape[1]) // 2))
        draw.text((spacing, y + size + 10), f"{label} · {sample_id}", fill="black", font=font)
        sources.append(dict(category=label, sample_id=sample_id, measurements={
            f"{config}/{method}": lookups[config, method][sample_id]
            for config in relevant for method in METHODS
        }))
    canvas.save(destination / "real_grating_examples.png")
    write_json(destination / "real_grating_examples.json", sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=HERE / "runs")
    args = parser.parse_args()
    runs = args.run_root.resolve()
    dest = runs / "report"
    dest.mkdir(exist_ok=True, parents=True)
    synth, real, profiles, fused, differences = [], [], [], [], []
    data, real_data, missing = {}, {}, []
    metrics = ("dx_mae_nm", "dy_mae_nm", "epe_nm", "height_rmse_nm")
    for config in CONFIGS:
        for method in METHODS:
            out = runs / config / method
            if (out / "evaluation.json").exists():
                scans = read(out / "synthetic.csv")
                real_rows = read(out / "real.csv")
                if len(scans) != 768 or len(real_rows) != 68:
                    raise ValueError(f"Incomplete synthetic or real output: {out}")
                data[config, method] = scans
                real_data[config, method] = real_rows
                tags = dict(config=config, method=method, mode=scans[0]["mode"])
                for angle in (None, "0", "90"):
                    filtered = [row for row in scans if angle is None or row["angle_deg"] == angle]
                    if filtered:
                        synth.extend(dict(tags, angle=angle, **row) for row in synthetic_table(
                            filtered, (*metrics, *(f"raw_{key}" for key in metrics))))
                real_row = dict(tags, n_scans=68, failures=sum(bool(row["failure"]) for row in real_rows),
                                raw_failures=sum(bool(row["raw_failure"]) for row in real_rows),
                                pitch_warn_over_5pct=sum(
                                    bool(row.get("delta_pitch_median_nm")) and
                                    abs(float(row["delta_pitch_median_nm"])) > .05 * float(row["raw_pitch_median_nm"])
                                    for row in real_rows
                                ))
                for key in ("edge_rmse_nm", "pitch_mad_nm", "pitch_median_nm"):
                    for prefix in ("", "raw_", "delta_"):
                        real_row.update(stats(real_rows, prefix + key))
                real.append(real_row)
            else:
                missing.append(f"{config}/{method}/evaluate")
            path = out / "profile.json"
            if path.is_file():
                profile = json.loads(path.read_text())
                profile.pop("model_spec")
                profiles.append(profile)
            else:
                missing.append(f"{config}/{method}/profile")

    for config in CONFIGS:
        if all((config, method) in data for method in METHODS):
            for kind in "ABC":
                differences.extend(paired(
                    "qwen_minus_numeric", "qwen-minus-numeric", config, kind,
                    [row for row in data[config, "qwen"] if row["morphology"] == kind],
                    [row for row in data[config, "numeric"] if row["morphology"] == kind],
                    metrics
                ))
        if "-" not in config:
            continue
        group, held_out = config.split("-")
        full = "1" if group == "3" else "2"
        for method in METHODS:
            if (config, method) in data and (full, method) in data:
                for kind in "ABC":
                    differences.extend(paired(
                        "held_out_minus_full" if held_out == kind else "seen_minus_full", method, config, kind,
                        [row for row in data[config, method] if row["morphology"] == kind],
                        [row for row in data[full, method] if row["morphology"] == kind],
                        metrics
                    ))

    for mode in ("X", "XY"):
        out = runs / "ophus" / mode
        if not (out / "fused_pairs.csv").is_file():
            missing.append(f"ophus/{mode}")
            continue
        orthogonal = read(out / "target_scans.csv")
        for row in orthogonal:
            row["surface_id"] = row["pair_id"]
        for angle in (None, "0", "90"):
            filtered = [row for row in orthogonal if angle is None or row["angle_deg"] == angle]
            synth.extend(dict(config="shared", method="ophus_target_scan", mode=mode, angle=angle, **row)
                         for row in synthetic_table(filtered, metrics))
        pairs = read(out / "fused_pairs.csv")
        for kind in ("A", "B", "C", "all"):
            items = [row for row in pairs if kind == "all" or row["morphology"] == kind]
            item = dict(mode=mode, morphology=kind, n_pairs=len(items),
                        failures=sum(bool(row.get("failure")) for row in items))
            for key in ("height_rmse_nm", "seconds", "coverage"):
                item.update(stats(items, key))
            fused.append(item)

    for name, rows in (("synthetic", synth), ("paired_differences", differences), ("real_gratings", real),
                       ("single_scan_cost", profiles), ("ophus_fused_cost_and_quality", fused)):
        if rows:
            csv_write(dest / f"{name}.csv", rows)
    for config in ("1", "2"):
        example_figure(ROOT / "dataset_v2", runs, dest, data, config)
    real_examples(runs, dest, real_data)
    write_json(dest / "status.json", {"missing": missing, "complete": not missing,
                                     "learning_runs_evaluated": len(data)})
    print(f"Report files: {dest}. Pending outputs: {len(missing)}", flush=True)


if __name__ == "__main__":
    main()
