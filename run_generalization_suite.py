"""Train only by default. Test evaluation is a separate, explicit action."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from afm_qwen.common import ROOT, run_lock, data_provenance, sha256
from afm_qwen.checkpoint import read_state
from afm_generalization.common import read_config, fingerprint
from scripts.make_generalization_configs import VARIANTS, SEEDS


def run(command, env):
    print("RUN", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), cwd=ROOT, env=env, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=("overfit", "pilot", "lomo", "formal"))
    ap.add_argument("--gpu", required=True, type=int)
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=["baseline", "geometry", "robust"])
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--evaluate-only", action="store_true", help="Evaluate completed formal jobs; no training")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--evaluation-name", default="evaluation", help="Use evaluation_audit for a fresh audit")
    args = ap.parse_args()
    if Path(args.evaluation_name).name != args.evaluation_name or args.evaluation_name in (".", ".."):
        ap.error("evaluation-name must be one directory name")
    if args.evaluate_only and args.stage != "formal":
        ap.error("Test evaluation is only available for the formal stage")
    seeds = args.seeds or (SEEDS if args.stage == "formal" else [SEEDS[0]])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HOME=str(ROOT / ".cache/huggingface"),
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4")
    jobs = []
    _, base_provenance = data_provenance(args.data)
    # Validate every selected job before starting any test evaluation.
    for seed in seeds:
        for variant in args.variants:
            name = f"{variant}_seed{seed}"
            config = ROOT / "configs/generalization_v3" / f"{args.stage}_{name}.json"
            cfg = read_config(config)
            output = ROOT / "runs/generalization_v3" / args.stage / name
            complete = False
            command = [sys.executable, ROOT / "train_generalization.py", "--config", config,
                       "--output", output, "--data", args.data, "--progress", "always"]
            if (output / "last/state.pt").is_file():
                state = read_state(output / "last")
                if state["config"] != cfg:
                    raise ValueError(f"Config changed: {output}")
                provenance = dict(base_provenance)
                if "geometry_initialization" in state["provenance"]:
                    provenance["geometry_initialization"] = state["provenance"]["geometry_initialization"]
                digest, _ = fingerprint(cfg, provenance)
                if digest != state["fingerprint"]:
                    raise ValueError(f"Source/data changed: {output}")
                complete = state["step"] == cfg["training"]["steps"]
                if not complete:
                    command += ["--resume", output / "last"]
            elif variant in ("frozen", "lora"):
                # Numeric pretraining budget is additional and reported separately.
                source_stage = "pilot" if args.stage == "overfit" else args.stage
                initialization = ROOT / "runs/generalization_v3" / source_stage / f"robust_seed{seed}" / "best"
                if not args.dry_run:
                    last = read_state(initialization.parent / "last")
                    if last["step"] != last["config"]["training"]["steps"]:
                        raise ValueError("Complete numeric pretraining first")
                command += ["--init-geometry", initialization]
            if args.evaluate_only and not complete:
                raise ValueError(f"Finish ALL selected formal jobs before test evaluation: {output}")
            jobs.append((output, command, complete))
    with run_lock(ROOT / "runs/generalization_v3" / f"_gpu{args.gpu}_launcher"):
        for output, command, complete in jobs:
            if args.evaluate_only:
                evaluation = output / args.evaluation_name
                if (evaluation / "all_metrics.json").is_file():
                    report = json.loads((evaluation / "all_metrics.json").read_text())
                    if len(report.get("splits", {})) == 4 and "inference" in report:
                        print(f"Evaluation already complete: {evaluation}")
                        continue
                if not args.dry_run and evaluation.exists() and any(evaluation.iterdir()):
                    evaluation.rename(output / f"evaluation_interrupted_{time.time_ns()}")
                command = [sys.executable, ROOT / "evaluate_generalization.py", "--checkpoint", output / "best",
                           "--output", evaluation, "--data", args.data]
            elif complete:
                print(f"Training already complete: {output}")
                continue
            elif not args.dry_run and output.exists() and any(output.iterdir()) and not (output / "last/state.pt").is_file():
                archived = output.with_name(output.name + f"_interrupted_{time.time_ns()}")
                output.rename(archived)
                print(f"Preserved interrupted directory: {archived}")
            if args.dry_run:
                print("DRY RUN", " ".join(map(str, command)))
            else:
                run(command, env)


if __name__ == "__main__":
    main()
