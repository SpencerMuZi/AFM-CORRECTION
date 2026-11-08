"""Short real-backbone BF16/optimizer/checkpoint tests, never formal training."""
import argparse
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
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError("Use a new validation directory")
    args.output.mkdir(parents=True)
    import torch
    from safetensors.torch import load_file
    from afm_qwen.common import atomic_json, seed_all, sha256
    from afm_qwen.checkpoint import read_state
    from afm_dino.model import DinoCorrector
    from scripts.make_dino_configs import make_config, VARIANTS
    torch.set_num_threads(4)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS="4",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    report = dict(status="running", stages={}, models={}, formal_started=False, test_splits_read=[], physical_gpu=args.gpu)

    def run(label, script, arguments):
        command = [sys.executable, str(ROOT/script)]+list(map(str, arguments))
        print("START", label, flush=True)
        start = time.monotonic()
        with (args.output/f"{label}.log").open("w") as log:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        report["stages"][label] = dict(command=command, exit_code=process.returncode, elapsed_s=time.monotonic()-start)
        if process.returncode:
            report["status"] = "failed"
            atomic_json(report, args.output/"validation.json")
            print((args.output/f"{label}.log").read_text()[-6000:], flush=True)
            raise RuntimeError(label+" failed")
        atomic_json(report, args.output/"validation.json")
        print(f"PASS {label} ({time.monotonic()-start:.1f}s)", flush=True)

    data = args.output/"fixture_data"
    (data/"manifests").mkdir(parents=True)
    shutil.copyfile(ROOT/"data/generation_config.json", data/"generation_config.json")
    for split in ("train", "val"):
        chosen = {}
        for line in (ROOT/f"data/manifests/{split}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if not r["is_zero"] and r["family"] not in chosen:
                chosen[r["family"]] = r
        for r in chosen.values():
            dst = data/r["npz"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/"data"/r["npz"], dst)
        (data/f"manifests/{split}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in chosen.values()))
    (args.output/"configs").mkdir()
    for variant in VARIANTS:
        cfg = make_config(variant, "formal", 20261104)
        cfg["training"].update(steps=2, eval_every=2, save_every=1, log_every=1)
        cfg["regularization"].update(start_after=0, every=1)
        cfg["protocol"].update(stage="gpu_validation", primary_samples=16)
        path = args.output/"configs"/f"{variant}.json"
        atomic_json(cfg, path)
        common = ["--config", path, "--data", data, "--progress", "never"]
        run(f"preflight_{variant}", "train_dino.py", common+["--output", args.output/f"preflight_{variant}", "--preflight"])
        extra = ["--stop-after", "1"] if variant == "finetune" else []
        run(f"smoke_{variant}", "train_dino.py", common+["--output", args.output/f"smoke_{variant}", *extra])
        if variant == "finetune":
            run("resume_finetune", "train_dino.py", common+["--output", args.output/"smoke_finetune",
                "--resume", args.output/"smoke_finetune/last"])
        state = read_state(args.output/f"smoke_{variant}/last")
        assert (state["step"], state["samples_seen"], state["auxiliary_samples"], state["skipped_updates"]) == (2,16,48,0)
        seed_all(cfg["training"]["seed"])
        initial = DinoCorrector(cfg["model"], "cpu")
        before = {n:p.detach().clone() for n,p in initial.named_parameters() if p.requires_grad}
        if variant != "numeric" and not variant.startswith("random_"):
            public = load_file(str(ROOT/"assets/dinov2_small/model.safetensors"))
            assert all(torch.equal(v, public[n]) for n,v in initial.backbone.state_dict().items())
            del public
        initial.load_components(args.output/f"smoke_{variant}/last")
        delta = {}
        for prefix in ("numeric.", "decoder.", "vision_project.", "backbone."):
            keys = [n for n in before if n.startswith(prefix)]
            if keys:
                params = dict(initial.named_parameters())
                norm = sum(float((params[n].detach()-before[n]).square().sum()) for n in keys)**.5
                assert norm > 0, (variant, prefix)
                delta[prefix] = norm
        preflight = json.loads((args.output/f"preflight_{variant}/preflight.json").read_text())
        report["models"][variant] = dict(step=2, primary_samples=16, auxiliary_samples=48,
            skipped_updates=0, peak_allocated_gib=state["peak_allocated_gib"], parameter_changes_l2=delta,
            preflight_roundtrip_max_abs_px=preflight["roundtrip_max_abs_px"], parameters=initial.parameter_report())
        del initial, before
    for variant in ("random_frozen", "finetune"):
        run(f"evaluate_{variant}", "evaluate_dino.py", ["--checkpoint", args.output/f"smoke_{variant}/best",
            "--data", data, "--output", args.output/f"evaluate_{variant}", "--splits", "val"])
    legacy = read_state(ROOT/"runs/generalization_v3/formal/robust_seed20261104/last")
    assert all(sha256(ROOT/name)==digest for name,digest in legacy["sources"].items())
    report["legacy_sources_unchanged"] = True
    report["status"] = "passed"
    atomic_json(report, args.output/"validation.json")
    print("PASS all DINO GPU checks:", args.output/"validation.json", flush=True)


if __name__ == "__main__":
    main()
