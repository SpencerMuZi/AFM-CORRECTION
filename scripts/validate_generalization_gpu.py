"""Bounded GPU validation; never launches the formal or pilot training suites."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError("Use a new validation directory")
    args.output.mkdir(parents=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS="4",
               HF_HOME=str(ROOT / ".cache/huggingface"), HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false")
    import torch
    from afm_qwen.checkpoint import read_state
    from afm_qwen.common import atomic_json
    from scripts.make_generalization_configs import make_config

    report = dict(status="running", physical_gpu=args.gpu, stages={},
                  scope="GPU correctness, short optimizer/restart checks and eight-image training diagnostic; no formal experiment",
                  test_splits_read=[], started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))

    def run(label, script, arguments):
        command = [sys.executable, str(ROOT / script)] + list(map(str, arguments))
        print(f"START {label}", flush=True)
        start = time.monotonic()
        with (args.output / f"{label}.log").open("w") as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        report["stages"][label] = dict(exit_code=result.returncode, elapsed_s=time.monotonic()-start,
                                       command=command, log=f"{label}.log")
        if result.returncode:
            report["status"] = "failed"
            atomic_json(report, args.output / "validation.json")
            print((args.output / f"{label}.log").read_text()[-7000:], flush=True)
            raise RuntimeError(f"{label} failed; see {args.output / (label+'.log')}")
        atomic_json(report, args.output / "validation.json")
        print(f"PASS {label} ({report['stages'][label]['elapsed_s']:.1f}s)", flush=True)

    # Balanced nonzero train/val fixtures, copying only existing TRAIN/VAL data.
    data = args.output / "fixture_data"
    (data / "manifests").mkdir(parents=True)
    shutil.copyfile(ROOT / "data/generation_config.json", data / "generation_config.json")
    for split in ("train", "val"):
        records = [json.loads(s) for s in (ROOT / f"data/manifests/{split}.jsonl").read_text().splitlines()]
        chosen = {}
        for record in records:
            if not record["is_zero"] and record["family"] not in chosen:
                chosen[record["family"]] = record
        for record in chosen.values():
            dst = data / record["npz"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "data" / record["npz"], dst)
        (data / f"manifests/{split}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in chosen.values()))
    report["fixture"] = dict(train_images=8, val_images=8, families=list(chosen), balanced=True)
    config_dir = args.output / "configs"
    config_dir.mkdir()

    def config(name, cfg):
        path = config_dir / f"{name}.json"
        atomic_json(cfg, path)
        return path

    def train(label, cfg, extra=()):
        run(label, "train_generalization.py", ["--config", cfg, "--data", data,
                                               "--output", args.output / label, "--progress", "never", *extra])

    for variant in ("baseline", "geometry", "aug", "regularized", "robust"):
        path = config(variant, make_config(variant, "pilot", 20261104))
        train(f"preflight_{variant}", path, ["--preflight"])

    smoke = make_config("robust", "pilot", 20261104)
    smoke["training"].update(steps=4, accumulation=2, workers=0, eval_every=4, save_every=2, log_every=1)
    smoke["regularization"].update(start_after=0, every=1)
    smoke_path = config("numeric_smoke", smoke)
    train("numeric_smoke", smoke_path, ["--stop-after", "2"])
    run("numeric_resume", "train_generalization.py", ["--config", smoke_path, "--data", data,
        "--output", args.output / "numeric_smoke", "--resume", args.output / "numeric_smoke/last", "--progress", "never"])
    train("numeric_continuous", smoke_path)
    a = torch.load(args.output / "numeric_smoke/last/new_modules.pt", weights_only=True, map_location="cpu")
    b = torch.load(args.output / "numeric_continuous/last/new_modules.pt", weights_only=True, map_location="cpu")
    report["numeric_resume_max_parameter_difference"] = max(float((a[k]-b[k]).abs().max()) for k in a)
    for key in a:
        torch.testing.assert_close(a[key], b[key], rtol=2e-3, atol=2e-4)

    # Learning diagnostic on eight TRAIN images, not an accuracy benchmark.
    diagnostic = make_config("geometry", "overfit", 20261104)
    diagnostic["training"].update(workers=0, eval_every=100, save_every=100)
    diagnostic_path = config("overfit_diagnostic", diagnostic)
    train("overfit_diagnostic", diagnostic_path)
    run("numeric_evaluation", "evaluate_generalization.py", ["--checkpoint", args.output / "numeric_smoke/best",
        "--data", data, "--output", args.output / "numeric_evaluation", "--splits", "val"])

    source = args.output / "numeric_smoke/best"
    for variant in ("frozen", "lora"):
        cfg = make_config(variant, "pilot", 20261104)
        cfg["training"].update(steps=2, accumulation=1, workers=0, eval_every=2, save_every=1, log_every=1)
        cfg["regularization"].update(every=1, start_after=0)
        path = config(variant+"_smoke", cfg)
        train("preflight_"+variant, path, ["--preflight", "--init-geometry", source])
        extra = ["--init-geometry", source]
        if variant == "lora":
            extra += ["--stop-after", "1"]
        train(variant+"_smoke", path, extra)
        if variant == "lora":
            run("lora_resume", "train_generalization.py", ["--config", path, "--data", data,
                "--output", args.output / "lora_smoke", "--resume", args.output / "lora_smoke/last", "--progress", "never"])
        state = read_state(args.output / f"{variant}_smoke/last")
        before = torch.load(source / "new_modules.pt", weights_only=True, map_location="cpu")
        after = torch.load(args.output / f"{variant}_smoke/last/new_modules.pt", weights_only=True, map_location="cpu")
        assert all(torch.equal(value, after[key]) for key, value in before.items() if key.startswith("numeric."))
        report[variant] = dict(step=state["step"], skipped_updates=state["skipped_updates"],
            auxiliary_samples=state["auxiliary_samples"], geometry_unchanged=True,
            peak_allocated_gib=state["peak_allocated_gib"], elapsed_s=state["elapsed_s"])
    run("lora_evaluation", "evaluate_generalization.py", ["--checkpoint", args.output / "lora_smoke/best",
        "--data", data, "--output", args.output / "lora_evaluation", "--splits", "val"])
    report["status"] = "passed"
    report["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    atomic_json(report, args.output / "validation.json")
    print(f"PASS all GPU checks; report={args.output/'validation.json'}", flush=True)


if __name__ == "__main__":
    main()
