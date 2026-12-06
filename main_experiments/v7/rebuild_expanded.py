"""Extend the existing v2 training split, keeping the original validation and test scans."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
import json

from main_experiments.v7 import generate_dataset as generator


ROOT = generator.ROOT
SPLITS = ("train", "validation", "test")
TARGET_DRIFT_IMAGES_PER_CLASS = 20000


def copy_checked(source, destination, entry, file_key, hash_key):
    relative = entry[file_key]
    shutil.copyfile(source / relative, destination / relative)
    if generator.sha_file(destination / relative) != entry[hash_key]:
        raise ValueError(f"Checksum mismatch: {relative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "dataset_v2")
    parser.add_argument("--output", type=Path, default=ROOT / "dataset_v2_expanded")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    source = args.source.resolve()
    destination = args.output.resolve()
    if destination.exists():
        parser.error(f"Output already exists: {destination}")
    config = json.loads((source / "generation_config.json").read_text())
    old_counts = dict(config["surfaces_per_class"])
    classes = list(config["morphologies"])
    train_views = config["train_views_per_surface"]
    fixed_views = len(config["fixed_angles_deg"])
    fixed_scans = fixed_views * sum(old_counts[split] for split in SPLITS[1:])
    train_surfaces, remainder = divmod(TARGET_DRIFT_IMAGES_PER_CLASS // 2 - fixed_scans, train_views)
    if remainder or train_surfaces <= old_counts["train"]:
        raise ValueError("Target count is incompatible with the source dataset")
    config["surfaces_per_class"]["train"] = train_surfaces
    config["dataset_id"] += "_expanded_20k"

    generator.check_coordinate_contract()
    dest = Path(tempfile.mkdtemp(prefix=f".{destination.name}-build-", dir=destination.parent))
    print(f"Staging dataset in {dest}", flush=True)
    for split in SPLITS:
        for kind in classes:
            (dest / split / kind).mkdir(parents=True)
    parents = [row for split in SPLITS for row in generator.read_jsonl(source / split / "surfaces.jsonl")]
    scans = [row for split in SPLITS for row in generator.read_jsonl(source / split / "manifest.jsonl")]
    pairs = [row for split in SPLITS[1:] for row in generator.read_jsonl(source / split / "pairs.jsonl")]
    real = generator.read_jsonl(source / "real_afm_68/manifest.jsonl")
    (dest / "real_afm_68/original_csv").mkdir(parents=True)
    generator.copy_references(config, dest)
    jobs = [(source, dest, row, "arrays", "arrays_sha256") for row in scans]
    jobs.extend((source, dest, row, "original_csv", "original_csv_sha256") for row in real)
    with ThreadPoolExecutor(max_workers=8) as executor:
        for index, _ in enumerate(executor.map(lambda job: copy_checked(*job), jobs), 1):
            if index % 4608 == 0 or index == len(jobs):
                print(f"Copied and checked {index}/{len(jobs)} source files", flush=True)
    generator.write_jsonl(dest / "real_afm_68/manifest.jsonl", real)

    jobs = [
        (config, dest, "train", kind, index)
        for kind in classes
        for index in range(old_counts["train"], train_surfaces)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, (parent, records, _) in enumerate(executor.map(generator.generate_surface, jobs, chunksize=3), 1):
            parents.append(parent)
            scans.extend(records)
            if index % 384 == 0 or index == len(jobs):
                print(f"Generated {index}/{len(jobs)} new training surfaces", flush=True)

    parents.sort(key=lambda row: row["parent_surface_id"])
    scans.sort(key=lambda row: row["sample_id"])
    report = generator.validate(config, dest, parents, scans, pairs, len(real))
    by_group = Counter((row["split"], row["morphology"]) for row in scans)
    report["scans_per_class_by_split"] = {
        split: {kind: by_group[split, kind] for kind in classes} for split in SPLITS
    }
    report["drift_images_per_class"] = {
        kind: 2 * sum(by_group[split, kind] for split in SPLITS) for kind in classes
    }
    if set(report["drift_images_per_class"].values()) != {TARGET_DRIFT_IMAGES_PER_CLASS}:
        raise ValueError("The expanded dataset does not meet the image count")
    report["new_training_surfaces"] = len(jobs)
    report["new_training_scans"] = len(jobs) * train_views
    generator.write_json(dest / "validation_report.json", report)
    generator.write_json(dest / "generation_config.json", config)
    for split in SPLITS:
        for name, rows in (("surfaces.jsonl", parents), ("manifest.jsonl", scans)):
            if split == "train":
                generator.write_jsonl(dest / split / name, [row for row in rows if row["split"] == split])
            else:
                shutil.copyfile(source / split / name, dest / split / name)
        if split != "train":
            shutil.copyfile(source / split / "pairs.jsonl", dest / split / "pairs.jsonl")
    generator.write_experiment_views(dest, config, scans)
    generator.previews(dest, config, [row for row in scans if row["split"] == "test"])
    generator.presentation_examples(dest, scans)
    columns = [
        f"| 训练 | {train_surfaces:,} | 4 个独立的连续随机角度 | {len(classes) * train_surfaces * train_views:,} |",
        f"| 验证 | {old_counts['validation']:,} | 0° 与 90° | {len(classes) * old_counts['validation'] * fixed_views:,} |",
        f"| 测试 | {old_counts['test']:,} | 0° 与 90° | {len(classes) * old_counts['test'] * fixed_views:,} |",
    ]
    readme = (source / "README.md").read_text()
    readme = readme.replace("数据集 v2\n", "数据集 v2 扩充版\n", 1)
    first = readme.index("| 训练 |")
    last = readme.index("\n\n", first)
    readme = readme[:first] + "\n".join(columns) + readme[last:]
    readme = readme.replace(
        "以 `validation_report.json` 的实际数量为准。",
        "每种形貌有 10,000 个模拟扫描，每个扫描保存 X 和 XY 两种漂移图，合计 20,000 张。"
        "扩充版增加训练母表面，沿用 v2 的验证、测试和 68 份实测数据。",
        1,
    )
    readme = readme.replace('root = Path("dataset_v2")', 'root = Path("dataset_v2_expanded")', 1)
    readme = readme.replace(
        "python -m main_experiments.v7.generate_dataset --output /path/to/new/dataset_v2",
        "PYTHONPATH=. python dataset_v2_expanded/rebuild_expanded.py --source dataset_v2 --output /path/to/new/dataset_v2_expanded",
        1,
    )
    (dest / "README.md").write_text(readme)
    shutil.copyfile(__file__, dest / "rebuild_expanded.py")
    generator.write_json(
        dest / "provenance.json",
        {
            "dataset_id": config["dataset_id"],
            "source_v2_provenance_sha256": generator.sha_file(source / "provenance.json"),
            "config_sha256": generator.sha_file(dest / "generation_config.json"),
            "source_sha256": {
                "rebuild_expanded.py": generator.sha_file(dest / "rebuild_expanded.py"),
                str(Path(generator.__file__).relative_to(ROOT)): generator.sha_file(generator.__file__),
                "main_experiments/v7/dataset_geometry.py": generator.sha_file(
                    ROOT / "main_experiments/v7/dataset_geometry.py"
                ),
            },
            "manifest_sha256": {
                str(path.relative_to(dest)): generator.sha_file(path)
                for path in sorted(dest.rglob("*.jsonl"))
            },
        },
    )
    dest.rename(destination)
    print(f"Validated expanded dataset: {destination}", flush=True)


if __name__ == "__main__":
    main()
