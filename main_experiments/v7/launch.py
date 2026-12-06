"""Queue any subset of the formal v7 configurations across physical GPUs."""

import argparse
from collections import defaultdict, deque
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIGS = ("1", "2", "3-A", "3-B", "3-C", "4-A", "4-B", "4-C")
EXPAND = {"3": CONFIGS[2:5], "4": CONFIGS[5:], "all": CONFIGS}
METHODS = ("numeric", "qwen")


@dataclass
class Task:
    config: str
    method: str
    stages: deque
    gpu: str = ""
    stage: str = ""
    process: subprocess.Popen | None = None
    started: float = 0.


def query_gpus():
    command = ["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.free", "--format=csv,noheader,nounits"]
    output = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT)
    result = {}
    for line in output.splitlines():
        gpu, uuid, total, free = (field.strip() for field in line.split(","))
        result[gpu] = (int(total), int(free), uuid)
    return result


def cuda_gpu_reader(gpus):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Neither nvidia-smi nor the PyTorch CUDA runtime can access the GPUs")
    count = torch.cuda.device_count()
    indices = {gpu: int(gpu) for gpu in gpus if int(gpu) < count}
    properties = {gpu: torch.cuda.get_device_properties(index) for gpu, index in indices.items()}

    def query():
        result = {}
        for gpu, index in indices.items():
            free, total = torch.cuda.mem_get_info(index)
            uuid = str(properties[gpu].uuid)
            if not uuid.startswith(("GPU-", "MIG-")):
                uuid = "GPU-" + uuid
            result[gpu] = (total // 2**20, free // 2**20, uuid)
        return result

    return query


def command(task, stage, args):
    if stage == "orthogonal":
        return [sys.executable, "-u", "-m", "main_experiments.v7.orthogonal",
                "--mode", task.config, "--workers", str(args.orthogonal_workers),
                "--run-root", str(args.run_root)]
    module = "train" if stage == "train" else "evaluate"
    cmd = [sys.executable, "-u", "-m", f"main_experiments.v7.{module}", "--config", task.config,
           "--method", task.method, "--run-root", str(args.run_root), "--device", "cuda:0"]
    if stage == "profile":
        cmd += ["--phase", "profile"]
    return cmd


def start(task, gpu, uuid, args, logs):
    task.gpu = gpu
    task.stage = task.stages.popleft()
    task.started = time.monotonic()
    cmd = command(task, task.stage, args)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
    env.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    if gpu == "cpu":
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[name] = "1"
    logfile = logs / f"{task.config}_{task.method}_{task.stage}.log"
    device = "cpu" if gpu == "cpu" else f"gpu={gpu}"
    with logfile.open("a", buffering=1) as log:
        print(f"{device}: {shlex.join(cmd)}", file=log)
        task.process = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                        env=env, start_new_session=True)
    print(f"START {device} {task.config}/{task.method}/{task.stage} pid={task.process.pid} {logfile}", flush=True)


def fits(task, gpu, active, memory, estimates, args):
    running = active[gpu]
    total, free, _ = memory[gpu]
    need = estimates[task.method]
    # Account for jobs whose memory may still be growing during startup.
    startup = sum(estimates[other.method] for other in running
                  if time.monotonic() - other.started < args.startup_seconds)
    return (len(running) < args.slots
            and sum(estimates[other.method] for other in running) + need + args.reserve_mib <= total
            and need + args.reserve_mib + startup <= free
            and (task.method != "qwen" or sum(other.method == "qwen" for other in running) < args.qwen_slots))


def placement(task, active, memory, estimates, args):
    allowed = [gpu for gpu in args.gpus if fits(task, gpu, active, memory, estimates, args)]
    if not allowed:
        return None
    return min(allowed, key=lambda gpu: (
        len(active[gpu]),
        sum(other.method == task.method for other in active[gpu]),
        sum(estimates[other.method] for other in active[gpu]),
        -memory[gpu][1],
    ))


def run(args, queue, cpu_queue):
    estimates = {"numeric": args.numeric_mib, "qwen": args.qwen_mib}
    logs = args.run_root / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    active = defaultdict(list)
    failures = False
    last_progress = time.monotonic()

    def handle_stop(_sig, _frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, handle_stop)
    try:
        # GPU availability is checked before dispatching any part of a mixed run.
        read_memory = query_gpus
        try:
            memory = read_memory()
        except (OSError, subprocess.CalledProcessError, ValueError) as exc:
            detail = exc.output.strip() if isinstance(exc, subprocess.CalledProcessError) else str(exc)
            print(f"nvidia-smi unavailable ({detail}). Using PyTorch CUDA-visible indices.", flush=True)
            read_memory = cuda_gpu_reader(args.gpus)
            memory = read_memory()
        if any(gpu not in memory for gpu in args.gpus):
            raise ValueError(f"Configured GPUs unavailable: {args.gpus}, found {list(memory)}")
        while queue or cpu_queue or any(active.values()):
            for gpu in (*args.gpus, "cpu"):
                for task in list(active[gpu]):
                    code = task.process.poll()
                    if code is None:
                        continue
                    device = "cpu" if gpu == "cpu" else f"gpu={gpu}"
                    print(f"EXIT {device} {task.config}/{task.method}/{task.stage} code={code}", flush=True)
                    active[gpu].remove(task)
                    if gpu != "cpu":
                        last_progress = time.monotonic()
                    if code != 0:
                        failures = True
                    elif task.stages:
                        queue.appendleft(task)
            if queue:
                memory = read_memory()
                if any(gpu not in memory for gpu in args.gpus):
                    raise ValueError(f"Configured GPUs unavailable: {args.gpus}, found {list(memory)}")
                for task in list(queue):
                    gpu = placement(task, active, memory, estimates, args)
                    if gpu is not None:
                        start(task, gpu, memory[gpu][2], args, logs)
                        queue.remove(task)
                        active[gpu].append(task)
                        last_progress = time.monotonic()
                if queue and not any(active[gpu] for gpu in args.gpus):
                    waited = time.monotonic() - last_progress
                    if waited > args.idle_timeout:
                        raise RuntimeError(f"Timed out waiting for GPUs with sufficient free VRAM: {memory}")
            while cpu_queue:
                task = cpu_queue.popleft()
                start(task, "cpu", "", args, logs)
                active["cpu"].append(task)
            if queue or any(active.values()):
                time.sleep(5)
    except BaseException:
        for tasks in active.values():
            for task in tasks:
                if task.process.poll() is None:
                    try:
                        os.killpg(task.process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
        raise
    return int(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", default=["all"], choices=[*CONFIGS, *EXPAND])
    parser.add_argument("--method", choices=(*METHODS, "both"), default="both")
    parser.add_argument("--phase", choices=("all", "train", "evaluate", "profile"), default="all")
    parser.add_argument("--include-orthogonal", action="store_true",
                        help="Also queue the CPU Ophus X and XY test jobs")
    parser.add_argument("--orthogonal-workers", type=int, default=4,
                        help="CPU worker processes per Ophus job")
    parser.add_argument("--gpus", nargs="+", default=["0", "1"])
    parser.add_argument("--slots", type=int, default=3, help="Maximum simultaneous tasks per physical GPU")
    parser.add_argument("--qwen-slots", type=int, default=2)
    parser.add_argument("--qwen-mib", type=int, default=7800)
    parser.add_argument("--numeric-mib", type=int, default=4800)
    parser.add_argument("--reserve-mib", type=int, default=1800)
    parser.add_argument("--startup-seconds", type=int, default=60)
    parser.add_argument("--idle-timeout", type=int, default=900)
    parser.add_argument("--run-root", type=Path, default=HERE / "runs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.run_root = args.run_root.resolve()
    if len(set(args.gpus)) != len(args.gpus) or not all(item.isdigit() for item in args.gpus):
        parser.error("--gpus must be distinct physical GPU indices")
    if args.slots < 1 or args.qwen_slots < 1:
        parser.error("Slot limits must be positive")
    if args.orthogonal_workers < 1:
        parser.error("--orthogonal-workers must be positive")
    if args.include_orthogonal and args.phase not in ("all", "evaluate"):
        parser.error("--include-orthogonal requires --phase all or evaluate")
    if args.phase == "profile":
        args.slots = 1
    methods = METHODS if args.method == "both" else (args.method,)
    configs = list(dict.fromkeys(c for value in args.configs for c in EXPAND.get(value, (value,))))
    requested = ("train", "evaluate") if args.phase == "all" else (args.phase,)
    queue = deque(Task(config, method, deque(requested)) for config in configs for method in methods)
    cpu_queue = deque(Task(mode, "ophus", deque(("orthogonal",)))
                      for mode in ("X", "XY") if args.include_orthogonal)
    if args.dry_run:
        print(f"configs={','.join(configs)} tasks={len(queue) + len(cpu_queue)} "
              f"gpus={','.join(args.gpus)} slots/GPU={args.slots} Qwen slots/GPU={args.qwen_slots} "
              f"gpu_tasks={len(queue)} cpu_tasks={len(cpu_queue)}")
        for task in (*queue, *cpu_queue):
            for stage in task.stages:
                print(shlex.join(command(task, stage, args)))
        return 0
    lock_dir = HERE / "runs" / ".gpu_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for gpu in sorted(args.gpus, key=int):
            lease = locks.enter_context((lock_dir / f"gpu{gpu}.lock").open("a"))
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error(f"GPU {gpu} already has a v7 launcher; use its queue or select other GPUs.")
        return run(args, queue, cpu_queue)


if __name__ == "__main__":
    sys.exit(main())
