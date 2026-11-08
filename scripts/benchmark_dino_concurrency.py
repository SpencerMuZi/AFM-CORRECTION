"""Short measured aggregate throughput at 1/2/3 independent jobs per GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def worker(args):
    import torch
    from torch.utils.data import DataLoader
    from afm_exp.dataset import FixedDataset
    from afm_dino.model import DinoCorrector
    from afm_qwen.common import atomic_json, seed_all, to_device
    from scripts.make_dino_configs import make_config
    from train_dino import backward_batch, optimizer_for
    torch.set_num_threads(args.cpu_threads)
    device = torch.device("cuda:0")
    cfg = make_config("finetune", "formal", 20261104)
    seed_all(cfg["training"]["seed"])
    model = DinoCorrector(cfg["model"], device)
    model.train()
    optimizer, _ = optimizer_for(model, cfg["training"])
    batch = to_device(next(iter(DataLoader(FixedDataset(args.data, "train"), batch_size=8))), device)

    def update(aux):
        optimizer.zero_grad(set_to_none=True)
        for begin in (0, 4):
            sample = {k:v[begin:begin+4] for k,v in batch.items()}
            backward_batch(model, sample, cfg, device, divisor=2, regularize=aux)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
        optimizer.step()

    update(False)
    update(True)
    torch.cuda.synchronize()
    (args.output/"ready").touch()
    while not (args.output.parent/"start").exists():
        time.sleep(.02)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for i in range(args.updates):
        update(i % 4 == 3)
    torch.cuda.synchronize()
    end = time.monotonic()
    atomic_json(dict(updates=args.updates, start=start, end=end, elapsed_s=end-start,
                     updates_per_second=args.updates/(end-start),
                     peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                     peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30), args.output/"result.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--cpu-threads", type=int, default=2)
    ap.add_argument("--updates", type=int, default=8)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--worker", action="store_true")
    args = ap.parse_args()
    if args.worker:
        worker(args)
        return
    from afm_qwen.common import atomic_json
    if args.output.exists():
        raise FileExistsError("Choose a new benchmark output directory")
    args.output.mkdir(parents=True)
    summary = dict(cases=[], gpus=args.gpus, cpu_threads=args.cpu_threads,
                   scope="DINO finetune, fixed TRAIN inputs, effective batch 8, 25% full auxiliary updates; shared GPUs; excludes online synthesis/validation",
                   formal_training=False)
    for level in args.levels:
        folder = args.output/f"jobs_per_gpu_{level}"
        folder.mkdir()
        children = []
        print(f"START benchmark {level} jobs/GPU", flush=True)
        try:
            for slot in range(level):
                for gpu in args.gpus:
                    output = folder/f"gpu{gpu}_slot{slot}"
                    output.mkdir()
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1",
                               OMP_NUM_THREADS=str(args.cpu_threads), MKL_NUM_THREADS=str(args.cpu_threads),
                               OPENBLAS_NUM_THREADS=str(args.cpu_threads))
                    log = (output/"worker.log").open("w")
                    command = [sys.executable, __file__, "--worker", "--cpu-threads", str(args.cpu_threads),
                               "--updates", str(args.updates), "--data", str(args.data), "--output", str(output)]
                    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                    children.append((process, log, output))
            deadline = time.monotonic()+240
            while not all((output/"ready").exists() for _,_,output in children):
                if time.monotonic()>deadline or any(p.poll() is not None for p,_,_ in children):
                    raise RuntimeError("Benchmark worker failed before ready; inspect worker.log")
                time.sleep(.1)
            (folder/"start").touch()
            deadline = time.monotonic()+240
            while any(p.poll() is None for p,_,_ in children):
                if time.monotonic()>deadline:
                    raise RuntimeError("Benchmark timeout")
                time.sleep(.2)
            if any(p.returncode for p,_,_ in children):
                raise RuntimeError("Benchmark worker failed; inspect worker.log")
            results = [json.loads((out/"result.json").read_text()) for _,_,out in children]
            duration = max(r["end"] for r in results)-min(r["start"] for r in results)
            case = dict(jobs_per_gpu=level, jobs_total=len(children), active_span_s=duration,
                        total_measured_updates=sum(r["updates"] for r in results),
                        aggregate_updates_per_second=sum(r["updates"] for r in results)/duration,
                        mean_individual_update_s=sum(r["elapsed_s"]/r["updates"] for r in results)/len(results),
                        max_process_allocated_gib=max(r["peak_allocated_gib"] for r in results),
                        max_process_reserved_gib=max(r["peak_reserved_gib"] for r in results))
            summary["cases"].append(case)
            atomic_json(summary, args.output/"summary.json")
            print(json.dumps(case), flush=True)
        finally:
            import signal
            for p,log,_ in children:
                if p.poll() is None:
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            for p,log,_ in children:
                p.wait()
                log.close()
    best = max(summary["cases"], key=lambda r:r["aggregate_updates_per_second"])
    summary["best_observed_jobs_per_gpu"] = best["jobs_per_gpu"]
    atomic_json(summary, args.output/"summary.json")


if __name__ == "__main__":
    main()
