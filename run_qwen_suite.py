"""Sequential jobs on one explicitly selected GPU; resumes existing last checkpoints."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from afm_qwen.common import ROOT, run_lock
from afm_qwen.checkpoint import read_state


def run(command, env):
    print("RUN", " ".join(str(v) for v in command), flush=True)
    subprocess.run([str(v) for v in command], cwd=ROOT, env=env, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=("overfit", "pilot", "formal"))
    ap.add_argument("--gpu", required=True, type=int)
    ap.add_argument("--variants", nargs="+", default=["numeric", "frozen", "lora"],
                    choices=("numeric", "frozen", "lora", "frozen4bit", "qlora"))
    ap.add_argument("--seeds", type=int, nargs="+")
    args = ap.parse_args()
    seeds = args.seeds or ([20261104, 20261105, 20261106] if args.stage == "formal" else [20261104])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HOME=str(ROOT / ".cache/huggingface"),
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4")
    with run_lock(ROOT / "runs/qwen" / f"_gpu{args.gpu}_launcher"):
        for seed in seeds:
            for variant in args.variants:
                name = f"{variant}_seed{seed}"
                config = ROOT / "configs/qwen" / f"{args.stage}_{name}.json"
                if not config.is_file():
                    raise FileNotFoundError(f"No prespecified configuration: {config}")
                output = ROOT / "runs/qwen" / args.stage / name
                command = [sys.executable, ROOT / "train_qwen.py", "--config", config,
                           "--output", output, "--progress", "always"]
                if (output / "last/state.pt").is_file():
                    state = read_state(output / "last")
                    if state["config"] != json.loads(config.read_text()):
                        raise ValueError(f"Config changed for {output}")
                    complete = state["step"] == state["config"]["training"]["steps"]
                    if not complete:
                        command += ["--resume", output / "last"]
                else:
                    complete = False
                    if output.exists() and any(output.iterdir()):
                        # Preserve interrupted output with no durable checkpoint.
                        # Never silently overwrite or discard it.
                        archived = output.with_name(name + f"_interrupted_{time.time_ns()}")
                        output.rename(archived)
                        print(f"Preserved checkpoint-free interrupted directory: {archived}", flush=True)
                if not complete:
                    run(command, env)
                # Pilot never reads test splits. Formal evaluation runs only after
                # all prespecified method choices have been fixed by the user.
                if args.stage == "formal":
                    evaluation = output / "evaluation"
                    if not (evaluation / "all_metrics.json").exists():
                        if evaluation.exists() and any(evaluation.iterdir()):
                            evaluation.rename(output / f"evaluation_interrupted_{time.time_ns()}")
                        run([sys.executable, ROOT / "evaluate_qwen.py", "--checkpoint", output / "best",
                             "--output", evaluation], env)
                    else:
                        report = json.loads((evaluation / "all_metrics.json").read_text())
                        if len(report.get("splits", {})) != 4 or "inference" not in report:
                            evaluation.rename(output / f"evaluation_interrupted_{time.time_ns()}")
                            run([sys.executable, ROOT / "evaluate_qwen.py", "--checkpoint", output / "best",
                                 "--output", evaluation], env)


if __name__ == "__main__":
    main()
