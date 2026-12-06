"""Build the v2 simulated AFM data, split manifests, previews and real-data inventory."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from dataset.generate_dataset import seed_for, sha_file, write_json
from .dataset_geometry import (
    check_coordinate_contract,
    drift_labels,
    inverse_scan,
    local_to_world,
    oracle_error,
    sample_surface,
    surface_parameters,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("dataset_config.json")
DRIFT_MODES = ("X", "XY")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def simulate_scan(cfg, kind, params, parent_seed, view, angle):
    rows, cols = shape = tuple(cfg["shape"])
    fov = params["fov_nm"]
    pitch = fov / cols, fov / rows
    x = (np.arange(cols, dtype=np.float32)[None, :] + 0.5 - cols / 2) * pitch[0]
    y = (np.arange(rows, dtype=np.float32)[:, None] + 0.5 - rows / 2) * pitch[1]
    seeds = {name: seed_for(parent_seed, view, name) for name in ("dx", "dy", "noise")}
    dx, dy = drift_labels(cfg, np.random.default_rng(seeds["dx"]),
                          np.random.default_rng(seeds["dy"]), rows, pitch[1])
    axes = local_to_world(angle)
    clean = sample_surface(kind, params, axes, x, y)
    zero_y = np.zeros_like(dy)
    geometry_x = sample_surface(kind, params, axes, x - dx[:, None], y)
    geometry_xy = sample_surface(kind, params, axes, x - dx[:, None], y - dy[:, None])
    coords_x, mask_x = inverse_scan(dx, zero_y, shape, pitch)
    coords_xy, mask_xy = inverse_scan(dx, dy, shape, pitch)
    common = mask_x & mask_xy
    rng_noise = np.random.default_rng(seeds["noise"])
    sigma = float(rng_noise.uniform(*cfg["noise_sigma_nm"]))
    noise = sigma * rng_noise.standard_normal(shape, dtype=np.float32)

    arrays = dict(
        clean=clean, raw_x=geometry_x + noise, raw_xy=geometry_xy + noise,
        dx_nm=dx, dy_x_nm=zero_y, dy_xy_nm=dy, valid_mask_x=mask_x,
        valid_mask_xy=mask_xy, valid_mask_common=common,
        observed_y_x_nm=y[:, 0].copy(), observed_y_xy_nm=y[:, 0] - dy,
        pitch_nm=np.asarray(pitch, dtype=np.float64), local_to_world=axes,
        fov_nm=np.array([fov, fov], dtype=np.float64), angle_deg=np.float64(angle),
    )
    coverage = {"X": float(mask_x.mean()), "XY": float(mask_xy.mean()),
                "common": float(common.mean())}
    max_y_gradient = float(np.max(np.abs(np.diff(dy))) / pitch[1])
    if coverage["common"] < 0.75 or max_y_gradient > cfg["max_y_gradient"] + 1e-6:
        raise ValueError(f"Unexpected scan coverage or gradient: {coverage}, {max_y_gradient}")
    if not all(np.all(np.isfinite(arrays[key])) for key in ("clean", "raw_x", "raw_xy")):
        raise ValueError("Non-finite simulated heights")
    if max(abs(float(dx.mean())), abs(float(dy.mean()))) > 1e-4:
        raise ValueError("Displacement labels must be centered")

    errors = {
        "X": oracle_error(geometry_x, clean, coords_x, common),
        "XY": oracle_error(geometry_xy, clean, coords_xy, common),
    }
    contrast = float(np.ptp(np.percentile(clean, [5, 95])))
    return arrays, dict(
        angle_deg=angle, shape=list(shape), fov_nm=arrays["fov_nm"].tolist(),
        pitch_nm=list(pitch), local_to_world=axes.tolist(), scan_seeds=seeds,
        noise_sigma_nm=sigma, max_abs_dx_nm=float(np.max(np.abs(dx))),
        max_abs_dy_nm=float(np.max(np.abs(dy))), max_abs_dy_gradient=max_y_gradient,
        valid_fraction=coverage, oracle_rmse_nm=errors,
        oracle_rmse_fraction_of_contrast={mode: err / contrast for mode, err in errors.items()},
        clean_sha256=hashlib.sha256(clean.tobytes()).hexdigest(),
    )


def generate_surface(job):
    cfg, dest, split, kind, index = job
    parent_id = f"v2_{split}_{kind}_{index:05d}"
    parent_seed = seed_for(cfg["seed"], parent_id, "surface")
    params = surface_parameters(kind, cfg["morphologies"][kind], np.random.default_rng(parent_seed))
    if split == "train":
        rng_angles = np.random.default_rng(seed_for(parent_seed, "angles"))
        angles = rng_angles.uniform(0, 90, cfg["train_views_per_surface"]).tolist()
    else:
        angles = cfg["fixed_angles_deg"]

    records = []
    for view, angle in enumerate(angles):
        sample_id = f"{parent_id}_s{view:02d}"
        arrays, metadata = simulate_scan(cfg, kind, params, parent_seed, view, angle)
        relative = Path(split) / kind / f"{sample_id}.npz"
        path = dest / relative
        np.savez(path, **arrays)
        records.append(dict(
            sample_id=sample_id, parent_surface_id=parent_id, split=split,
            morphology=kind, arrays=relative.as_posix(), arrays_sha256=sha_file(path),
            **metadata,
        ))
    parent = dict(parent_surface_id=parent_id, parent_seed=parent_seed,
                  split=split, morphology=kind, surface_parameters=params)
    pair = None
    if split != "train":
        pair = dict(pair_id=parent_id, parent_surface_id=parent_id, split=split, morphology=kind,
                    fov_nm=records[0]["fov_nm"],
                    scans=[{key: record[key] for key in ("sample_id", "angle_deg", "arrays")}
                           for record in records])
    return parent, records, pair


def copy_references(cfg, dest):
    folder = dest / "references"
    folder.mkdir()
    rows = []
    for kind, params in cfg["morphologies"].items():
        source = ROOT / params["reference"]
        target = folder / source.name
        shutil.copy2(source, target)
        with Image.open(target) as reference:
            size = list(reference.size)
        rows.append(dict(morphology=kind, source=source.name, copy=target.relative_to(dest).as_posix(),
                         sha256=sha_file(target), image_size_px=size))
    write_jsonl(folder / "manifest.jsonl", rows)


def real_header(path):
    fields = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.startswith("#"):
                break
            key, separator, value = line.removeprefix("#").strip().partition(",")
            if separator:
                fields[key] = value.strip()
    return fields


def copy_real(dest):
    old_root = ROOT / "dataset"
    old_manifest = old_root / "real_afm_68/manifest.jsonl"
    old_rows = read_jsonl(old_manifest)
    if len({row["sample_id"] for row in old_rows}) != 68 or len(old_rows) != 68:
        raise ValueError("Expected exactly 68 unique real scans in the source manifest")
    folder = dest / "real_afm_68/original_csv"
    folder.mkdir(parents=True)
    rows = []
    for row in old_rows:
        source = old_root / row["original_csv"]
        target = folder / source.name
        header = real_header(source)
        shape = [int(header[key]) for key in ("ImageHeightPixel", "ImageWidthPixel")]
        fov_m = [float(header[key]) for key in ("ImageWidth", "ImageHeight")]
        if shape != row["raw_shape"] or header["ImageDataUnit"] != "m":
            raise ValueError(f"Unexpected real-scan metadata: {source}")
        shutil.copy2(source, target)
        digest = sha_file(target)
        if digest != row["original_csv_sha256"]:
            raise ValueError(f"Real-scan checksum mismatch: {source}")
        rows.append(dict(
            sample_id=row["sample_id"], source=source.relative_to(ROOT).as_posix(),
            original_csv=target.relative_to(dest).as_posix(), original_csv_sha256=digest,
            raw_shape=shape, height_unit="m", instrument_fast_scan_label=header["FastScanDirection"],
            instrument_image_reconstruction=header.get("ImageReconstructionProfile"),
            fov_m=fov_m, csv_axis_pitch_nm=[fov_m[0] * 1e9 / shape[1], fov_m[1] * 1e9 / shape[0]],
            independent_drift_ground_truth=False,
        ))
    write_jsonl(folder.parent / "manifest.jsonl", rows)
    return len(rows)


def old_surface_inventory():
    roots = ROOT / "dataset/parent_records"
    paths = sorted(roots.glob("*/*/*.json"))
    if not paths:
        raise ValueError(f"No previous parent inventory found at {roots}")
    ids, seeds, hashes = set(), set(), set()
    for path in paths:
        row = json.loads(path.read_text())
        ids.add(row["parent_surface_id"])
        seeds.add(row["parent_seed"])
        hashes.update(sample["ground_truth_array_sha256"] for sample in row["samples"])
    return ids, seeds, hashes


def validate(cfg, dest, parents, records, pairs, real_count):
    legacy_ids, legacy_seeds, legacy_hashes = old_surface_inventory()
    parent_ids = {parent["parent_surface_id"] for parent in parents}
    parent_seeds = {parent["parent_seed"] for parent in parents}
    scans = {row["sample_id"]: row for row in records}
    clean_hashes = {row["clean_sha256"] for row in records}
    if len(parents) != len(parent_ids) or len(parents) != len(parent_seeds):
        raise ValueError("Duplicate v2 surface IDs or seeds")
    if len(scans) != len(records) or len(clean_hashes) != len(records):
        raise ValueError("Duplicate v2 scan IDs or clean arrays")
    if parent_ids & legacy_ids or parent_seeds & legacy_seeds or clean_hashes & legacy_hashes:
        raise ValueError("Overlap with the previous synthetic dataset")
    parents_by_id = {row["parent_surface_id"]: row for row in parents}
    counts = Counter((row["split"], row["morphology"]) for row in records)
    parent_counts = Counter((row["split"], row["morphology"]) for row in parents)
    for split, expected in cfg["surfaces_per_class"].items():
        views = cfg["train_views_per_surface"] if split == "train" else len(cfg["fixed_angles_deg"])
        for kind in cfg["morphologies"]:
            if counts[split, kind] != expected * views or parent_counts[split, kind] != expected:
                raise ValueError(f"Unexpected split count for {split}/{kind}")

    paired_scan_ids = set()
    for pair in pairs:
        first, second = [scans[scan["sample_id"]] for scan in pair["scans"]]
        if [first["angle_deg"], second["angle_deg"]] != cfg["fixed_angles_deg"]:
            raise ValueError("Invalid orthogonal pair angles")
        for scan in (first, second):
            if (scan["parent_surface_id"] != pair["parent_surface_id"] or
                    scan["fov_nm"] != pair["fov_nm"] or scan["split"] != pair["split"]):
                raise ValueError("Invalid orthogonal pair parent, field of view or split")
            if scan["sample_id"] in paired_scan_ids:
                raise ValueError("An orthogonal scan appears twice")
            paired_scan_ids.add(scan["sample_id"])
        if set(first["scan_seeds"].values()) & set(second["scan_seeds"].values()):
            raise ValueError("Orthogonal scans must have independent drift/noise draws")

    groups = defaultdict(list)
    paths = set()
    for record in records:
        split, kind = record["split"], record["morphology"]
        parent = parents_by_id[record["parent_surface_id"]]
        if (split, kind) != (parent["split"], parent["morphology"]):
            raise ValueError("A scan escaped its parent split or morphology")
        if split == "train":
            if not 0 <= record["angle_deg"] < 90 or record["sample_id"] in paired_scan_ids:
                raise ValueError("Unexpected training acquisition angle or pair assignment")
        elif record["sample_id"] not in paired_scan_ids:
            raise ValueError("Missing fixed-angle scan in a pair manifest")
        paths.add(dest / record["arrays"])
        groups[split, kind].append(record)
    if paths != set(dest.glob("*/*/*.npz")):
        raise ValueError("Array inventory does not match scan manifests")

    results = []
    for (split, kind), entries in sorted(groups.items()):
        for mode in DRIFT_MODES:
            errors = np.array([row["oracle_rmse_nm"][mode] for row in entries])
            normalized = np.array([row["oracle_rmse_fraction_of_contrast"][mode] for row in entries])
            results.append(dict(split=split, morphology=kind, mode=mode, scans=len(entries),
                                oracle_rmse_median_nm=float(np.median(errors)),
                                oracle_rmse_p95_nm=float(np.percentile(errors, 95)),
                                oracle_fraction_of_contrast_p95=float(np.percentile(normalized, 95)),
                                minimum_common_coverage=min(row["valid_fraction"]["common"] for row in entries)))
    return dict(status="passed", simulated_npz_files=len(records), independent_surfaces=len(parents),
                orthogonal_pairs=Counter(pair["split"] for pair in pairs), original_csv_files=real_count,
                prior_dataset_surfaces_checked=len(legacy_ids), duplicate_prior_surfaces=0,
                duplicate_prior_clean_arrays=0, coordinate_contract="passed",
                per_split_class_mode=results)


def write_experiment_views(dest, cfg, records):
    full_budget = sum(row["split"] == "train" for row in records)
    classes = list(cfg["morphologies"])
    axes = {"X": {"raw": "raw_x", "dx_nm": "dx_nm", "dy_nm": "dy_x_nm", "mask": "valid_mask_x"},
            "XY": {"raw": "raw_xy", "dx_nm": "dx_nm", "dy_nm": "dy_xy_nm", "mask": "valid_mask_xy"}}
    views = {}
    for mode, full_id, fold_id in (("X", "1", "3"), ("XY", "2", "4")):
        for held_out in (None, *classes):
            case = full_id if held_out is None else f"{fold_id}-{held_out}"
            seen = [kind for kind in classes if kind != held_out]
            views[case] = dict(mode=mode, npz_keys=axes[mode], held_out=held_out,
                               train=dict(manifest="train/manifest.jsonl", include_morphologies=seen),
                               validation=dict(manifest="validation/manifest.jsonl", include_morphologies=seen),
                               test=dict(manifest="test/manifest.jsonl", include_morphologies=classes),
                               equalized_exposures_per_epoch=full_budget)
    write_json(dest / "experiment_views.json", views)


def previews(dest, cfg, test_rows):
    folder = dest / "previews"
    folder.mkdir()
    labels = ["Reference", "Clean 0 deg", "X drift 0 deg", "XY drift 0 deg", "Clean 90 deg", "XY drift 90 deg"]
    width, height = 205, 172
    output = Image.new("RGB", (len(labels) * width, 3 * height + 32), "white")
    draw = ImageDraw.Draw(output)
    for column, label in enumerate(labels):
        draw.text((column * width + 8, 10), label, fill="black")
    for index, (kind, params) in enumerate(cfg["morphologies"].items()):
        group = [row for row in test_rows if row["morphology"] == kind and row["angle_deg"] == 0]
        exemplar = min(group, key=lambda row: abs(row["max_abs_dx_nm"] - 30))
        target = next(row for row in test_rows if row["parent_surface_id"] == exemplar["parent_surface_id"]
                      and row["angle_deg"] == 90)
        with Image.open(dest / "references" / params["reference"]) as reference:
            thumb = ImageOps.contain(reference.convert("RGB"), (width - 16, height - 18))
        with np.load(dest / exemplar["arrays"]) as a, np.load(dest / target["arrays"]) as b:
            lo, hi = np.percentile(a["clean"], [1, 99])
            tiles = [thumb]
            for value in (a["clean"], a["raw_x"], a["raw_xy"], b["clean"], b["raw_xy"]):
                pixels = np.rint(np.clip((value - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
                colored = ImageOps.colorize(Image.fromarray(pixels), "#160b28", "#ffdc85")
                # Resample to square physical aspect for display only.
                tiles.append(colored.resize((height - 18, height - 18)))
        for column, tile in enumerate(tiles):
            x = column * width + (width - tile.width) // 2
            y = 32 + index * height + (height - tile.height) // 2
            output.paste(tile, (x, y))
        draw.text((7, 35 + index * height), kind, fill="black")
    output.save(folder / "morphologies.png")


def presentation_examples(dest, scans):
    folder = dest / "previews"
    examples = folder / "examples"
    examples.mkdir()
    headings = ("Clean surface", "X drift", "XY drift")
    keys = ("clean", "raw_x", "raw_xy")
    size, left, row_height = 340, 165, 405
    canvas = Image.new("RGB", (left + 3 * (size + 22) + 95, 3 * row_height + 66), "#fcfcfd")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
    label = ImageFont.truetype("DejaVuSans.ttf", 18)
    small = ImageFont.truetype("DejaVuSans.ttf", 14)
    for index, heading in enumerate(headings):
        draw.text((left + index * (size + 22), 22), heading, font=title, fill="#21182e")

    selections = {}
    names = {"A": "Round bumps", "B": "Parallel grating", "C": "Staggered holes"}
    for index, (kind, angle) in enumerate(zip(names, (18, 45, 12))):
        candidates = [
            row for row in scans
            if row["split"] == "train" and row["morphology"] == kind
        ]
        record = min(candidates, key=lambda row: (
            abs(row["angle_deg"] - angle) / 18
            + abs(row["max_abs_dx_nm"] - 38) / 17
            + abs(row["max_abs_dy_nm"] - 33) / 14
        ))
        y = 67 + index * row_height
        fov = record["fov_nm"][0]
        bar_nm = 100 if kind != "C" else 1000
        draw.text((16, y + 12), kind, font=title, fill="#21182e")
        draw.text((16, y + 51), names[kind], font=small, fill="#21182e")
        draw.text((16, y + 83), f"Scan {record['angle_deg']:.1f}°", font=small, fill="#21182e")
        draw.text((16, y + 110), f"FOV {fov / 1000:.2f} µm", font=small, fill="#21182e")
        draw.line((16, y + 155, 16 + size * bar_nm / fov, y + 155), fill="#21182e", width=4)
        draw.text((16, y + 167), "100 nm" if kind != "C" else "1 µm", font=small, fill="#21182e")
        paths = {}
        descriptions = (
            "No injected drift",
            f"max |dx| {record['max_abs_dx_nm']:.1f} nm",
            f"max |dx| {record['max_abs_dx_nm']:.1f} nm   ·   max |dy| {record['max_abs_dy_nm']:.1f} nm",
        )
        with np.load(dest / record["arrays"]) as data:
            lo, hi = np.percentile(data["clean"], (1, 99))
            for column, (key, description) in enumerate(zip(keys, descriptions)):
                encoded = np.rint(np.clip((data[key] - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
                tile = ImageOps.colorize(Image.fromarray(encoded), "#160b28", "#ffdc85")
                path = examples / f"{kind}_{key}.png"
                paths[key] = path.relative_to(dest).as_posix()
                tile.resize((640, 640), Image.Resampling.BICUBIC).save(path)
                x = left + column * (size + 22)
                canvas.paste(tile.resize((size, size), Image.Resampling.BICUBIC), (x, y))
                draw.text((x, y + size + 12), description, font=label, fill="#21182e")
        ramp = np.broadcast_to(np.linspace(255, 0, size, dtype=np.uint8)[:, None], (size, 12))
        ramp_image = ImageOps.colorize(Image.fromarray(ramp), "#160b28", "#ffdc85")
        x = left + 3 * (size + 22)
        canvas.paste(ramp_image, (x, y))
        for position, value in ((y, hi), (y + size // 2, (hi + lo) / 2), (y + size - 17, lo)):
            draw.text((x + 17, position), f"{round(value)} nm", font=small, fill="#21182e")
        selections[kind] = dict(sample_id=record["sample_id"], arrays=record["arrays"],
                                angle_deg=record["angle_deg"], fov_nm=fov,
                                max_abs_dx_nm=record["max_abs_dx_nm"],
                                max_abs_dy_nm=record["max_abs_dy_nm"],
                                height_scale_nm=[float(lo), float(hi)], png=paths)
    canvas.save(folder / "clean_x_xy.png")
    write_json(folder / "selection.json", selections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dataset_v2")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preview-only", action="store_true", help="Build 3 surfaces per class/split")
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination.exists():
        parser.error(f"Output already exists: {destination}")
    cfg = json.loads(CONFIG.read_text())
    if args.preview_only:
        cfg["surfaces_per_class"] = dict.fromkeys(cfg["surfaces_per_class"], 3)
    check_coordinate_contract()
    dest = Path(tempfile.mkdtemp(prefix=f".{destination.name}-build-", dir=destination.parent))
    print(f"Staging dataset in {dest}", flush=True)
    shutil.copyfile(CONFIG.with_name("DATASET_README.md"), dest / "README.md")
    write_json(dest / "generation_config.json", cfg)
    copy_references(cfg, dest)
    real_count = copy_real(dest)

    jobs = []
    for split, count in cfg["surfaces_per_class"].items():
        for kind in cfg["morphologies"]:
            (dest / split / kind).mkdir(parents=True)
            jobs.extend((cfg, dest, split, kind, i) for i in range(count))
    parents, scans, pairs = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (parent, records, pair) in enumerate(pool.map(generate_surface, jobs, chunksize=3), 1):
            parents.append(parent)
            scans.extend(records)
            if pair is not None:
                pairs.append(pair)
            if index % 384 == 0 or index == len(jobs):
                print(f"Generated {index}/{len(jobs)} surfaces, {len(scans)} scans", flush=True)
    report = validate(cfg, dest, parents, scans, pairs, real_count)
    for split in cfg["surfaces_per_class"]:
        folder = dest / split
        write_jsonl(folder / "surfaces.jsonl", [row for row in parents if row["split"] == split])
        write_jsonl(folder / "manifest.jsonl", [row for row in scans if row["split"] == split])
        if split != "train":
            write_jsonl(folder / "pairs.jsonl", [row for row in pairs if row["split"] == split])
    write_experiment_views(dest, cfg, scans)
    previews(dest, cfg, [row for row in scans if row["split"] == "test"])
    presentation_examples(dest, scans)
    write_json(dest / "validation_report.json", report)
    artifacts = [CONFIG, Path(__file__), Path(__file__).with_name("dataset_geometry.py"),
                 ROOT / "dataset/generate_dataset.py"]
    write_json(dest / "provenance.json", dict(
        dataset_id=cfg["dataset_id"], numpy_version=np.__version__,
        source_sha256={str(path.relative_to(ROOT)): sha_file(path) for path in artifacts},
        config_sha256=sha_file(dest / "generation_config.json"),
        manifest_sha256={str(path.relative_to(dest)): sha_file(path)
                         for path in sorted(dest.rglob("*.jsonl"))},
    ))
    dest.rename(destination)
    print(f"Validated dataset: {destination}", flush=True)


if __name__ == "__main__":
    main()
