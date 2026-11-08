"""Schedule independent DINO experiments across multiple GPUs and slots."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from afm_qwen.common import ROOT, atomic_json, data_provenance, run_lock
from afm_qwen.checkpoint import read_state
from afm_dino.common import read_config, fingerprint
from scripts.make_dino_configs import VARIANTS, SEEDS


def prepare_output(output):
    """Preserve incomplete output, after checking that no trainer owns it."""
    output = Path(output)
    with run_lock(output):
        occupied = [p for p in output.iterdir() if p.name != ".lock"]
        if occupied and not (output/"last/state.pt").is_file():
            archive = output.with_name(output.name+f"_interrupted_{time.time_ns()}")
            output.rename(archive)
            output.mkdir()
            return archive
    return None


def latest_progress(output, previous_files, initial_step):
    files = sorted(p for p in Path(output).glob("train_*.jsonl") if p not in previous_files)
    if files:
        with files[-1].open("rb") as stream:
            stream.seek(max(0, files[-1].stat().st_size-12000))
            for line in reversed(stream.read().splitlines()):
                try:
                    value = json.loads(line)
                    if "optimizer_step" in value:
                        return value
                except (ValueError, UnicodeDecodeError):
                    continue
    return dict(optimizer_step=initial_step)


def stop_children(active, grace_s=15):
    # Every child has a private session. Signals affect only our own trainers
    # and their DataLoader workers, never unrelated GPU processes.
    for job in active:
        if job["process"].poll() is None:
            try:
                os.killpg(job["process"].pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    deadline = time.monotonic()+grace_s
    while time.monotonic() < deadline and any(j["process"].poll() is None for j in active):
        time.sleep(.1)
    for job in active:
        if job["process"].poll() is None:
            try:
                os.killpg(job["process"].pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic()+3
    while time.monotonic() < deadline and any(j["process"].poll() is None for j in active):
        time.sleep(.1)
    for job in active:
        if job["process"].poll() is None:
            try:
                os.killpg(job["process"].pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        job["process"].wait()
        job["log_handle"].close()


def schedule(jobs, gpus, slots, log_dir, env, *, progress_every=10., min_free_gib=2.5,
             memory_reader=None):
    """Generic subprocess pool, also testable with CPU fixture commands."""
    if len(gpus) != len(set(gpus)) or slots < 1:
        raise ValueError("GPUs must be unique and slots must be positive")
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(dict(gpus=gpus, jobs_per_gpu=slots, progress_every=progress_every,
                     min_free_gib=min_free_gib,
                     runtime_environment={k:env.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                     jobs=[dict(name=j["name"], command=list(map(str,j["command"])),
                                output=str(j["output"]), initial_step=j.get("initial_step",0)) for j in jobs]),
                log_dir/"settings.json")
    pending, active, done, failed = list(jobs), [], [], []
    interrupted = [0]
    originals = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        originals[sig] = signal.getsignal(sig)
        signal.signal(sig, lambda number, _frame: interrupted.__setitem__(0, number))
    last_progress = -float("inf")
    next_memory_check, memory = 0., {}

    def write_status(status):
        atomic_json(dict(status=status, gpus=gpus, jobs_per_gpu=slots,
                         pending=[j["name"] for j in pending], completed=done, failed=failed,
                         active=[dict(name=j["name"], gpu=j["gpu"], slot=j["slot"], pid=j["process"].pid,
                                      step=j["progress"].get("optimizer_step"), total=j.get("steps"),
                                      log=str(j["log_path"])) for j in active]), log_dir/"status.json")

    try:
        print(f"Pool: GPUs={gpus}, {slots} jobs/GPU, up to {len(gpus)*slots} jobs total. Logs: {log_dir}", flush=True)
        while pending or active:
            if interrupted[0] or failed:
                break
            for job in active[:]:
                code = job["process"].poll()
                if code is None:
                    continue
                job["log_handle"].close()
                active.remove(job)
                info = dict(name=job["name"], gpu=job["gpu"], exit_code=code, log=str(job["log_path"]))
                (done if code == 0 else failed).append(info)
                print(f"[GPU {job['gpu']}] {'DONE' if code==0 else 'FAILED'} {job['name']} | {job['log_path']}", flush=True)
                if code:
                    print(job["log_path"].read_text(errors="replace")[-3500:], flush=True)
            if failed:
                break
            now = time.monotonic()
            if memory_reader and min_free_gib and now >= next_memory_check:
                memory = memory_reader()
                if not set(gpus).issubset(memory):
                    raise ValueError(f"Requested GPUs {gpus} are not all present: {sorted(memory)}")
                next_memory_check = now+5
            for slot in range(slots):
                for gpu in gpus:
                    if not pending or any(j["gpu"]==gpu and j["slot"]==slot for j in active):
                        continue
                    if memory_reader and min_free_gib and memory.get(gpu, 0) < min_free_gib:
                        continue
                    job = dict(pending.pop(0))
                    output = Path(job["output"])
                    if job.get("prepare_output", True):
                        archive = prepare_output(output)
                        if archive:
                            print(f"Preserved interrupted output: {archive}", flush=True)
                    previous = set(output.glob("train_*.jsonl"))
                    child_env = dict(env, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
                    path = log_dir/(job["name"]+".log")
                    handle = path.open("w")
                    try:
                        process = subprocess.Popen(list(map(str, job["command"])), cwd=ROOT, env=child_env,
                                                   stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                    except BaseException:
                        handle.close()
                        raise
                    job.update(gpu=gpu, slot=slot, process=process, log_handle=handle, log_path=path,
                               previous_files=previous, progress=dict(optimizer_step=job.get("initial_step", 0)))
                    active.append(job)
                    print(f"[GPU {gpu} slot {slot}] START {job['name']} | {path}", flush=True)
                    # Reserve a conservative allowance until the next driver read;
                    # avoid launching several jobs against the same stale reading.
                    if memory_reader and min_free_gib:
                        memory[gpu] = memory.get(gpu, 0)-min_free_gib
            if now-last_progress >= progress_every:
                for job in active:
                    job["progress"] = latest_progress(job["output"], job["previous_files"], job.get("initial_step", 0))
                    row = job["progress"]
                    step = row.get("optimizer_step", 0)
                    total = job.get("steps")
                    pct = f" ({100*step/total:.1f}%)" if total else ""
                    filled = min(20, max(0, int(20*step/total))) if total else 0
                    bar = "["+"#"*filled+"."*(20-filled)+"]"
                    loss = f" loss={row['loss']:.4f}" if "loss" in row else ""
                    print(f"[GPU {job['gpu']} slot {job['slot']}] {job['name']}: {bar} {step}/{total or '?'}{pct}{loss}", flush=True)
                if pending and not active:
                    print(f"Waiting for >= {min_free_gib:.1f} GiB free on a requested GPU; queued={len(pending)}", flush=True)
                write_status("running")
                last_progress = now
            time.sleep(.2)
    finally:
        stopped = [dict(name=j["name"], gpu=j["gpu"], log=str(j["log_path"])) for j in active]
        if active:
            print("Stopping this launcher's remaining children; restart uses their latest durable checkpoints.", flush=True)
        stop_children(active)
        for sig, handler in originals.items():
            signal.signal(sig, handler)
        atomic_json(dict(status="interrupted" if interrupted[0] else ("failed" if failed or pending or stopped else "complete"),
                         gpus=gpus, jobs_per_gpu=slots, completed=done, failed=failed,
                         stopped=stopped, pending=[j["name"] for j in pending]), log_dir/"status.json")
    return 128+interrupted[0] if interrupted[0] else (1 if failed else 0)


def free_memory():
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True)
    return {int(i):float(m)/1024 for i,m in (line.split(",") for line in result.stdout.splitlines() if line.strip())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("overfit", "pilot", "lomo", "formal"), default="formal")
    ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--jobs-per-gpu", type=int, default=3)
    ap.add_argument("--cpu-threads", type=int, default=2)
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--data", type=Path, default=ROOT/"data")
    ap.add_argument("--progress-every", type=float, default=10.)
    ap.add_argument("--min-free-gib", type=float, default=2.5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.jobs_per_gpu < 1 or args.cpu_threads < 1 or args.progress_every <= 0 or args.min_free_gib < 0:
        ap.error("Concurrency, threads and progress interval must be positive; memory threshold nonnegative")
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        ap.error("GPU indexes must be unique and nonnegative")
    if len(set(args.variants)) != len(args.variants):
        ap.error("Variants must be unique")
    seeds = args.seeds or (SEEDS if args.stage=="formal" else [SEEDS[0]])
    if len(set(seeds)) != len(seeds):
        ap.error("Seeds must be unique")
    _, provenance = data_provenance(args.data)
    jobs = []
    for seed in seeds:
        for variant in args.variants:
            name = f"{variant}_seed{seed}"
            config = ROOT/"configs/dino"/f"{args.stage}_{name}.json"
            cfg = read_config(config)
            output = ROOT/"runs/dino"/args.stage/name
            command = [sys.executable, ROOT/"train_dino.py", "--config", config, "--data", args.data,
                       "--output", output, "--progress", "never"]
            step = 0
            if (output/"last/state.pt").is_file():
                state = read_state(output/"last")
                if state["config"] != cfg or state["fingerprint"] != fingerprint(cfg, provenance)[0]:
                    raise ValueError(f"Config/source/data differ: {output}")
                step = state["step"]
                if step == cfg["training"]["steps"]:
                    print("SKIP completed", name, flush=True)
                    continue
                command += ["--resume", output/"last"]
            jobs.append(dict(name=name, command=command, output=output, initial_step=step,
                             steps=cfg["training"]["steps"]))
    if args.dry_run:
        for i, job in enumerate(jobs):
            if job["output"].exists() and not (job["output"]/"last/state.pt").exists() and any(
                    p.name != ".lock" for p in job["output"].iterdir()):
                print(f"Will preserve old output and restart from step 0: {job['output']}")
            print(f"DRY RUN job={job['name']} initial_gpu={args.gpus[i%len(args.gpus)]} resume_step={job['initial_step']}: "+
                  " ".join(map(str, job["command"])))
        print(f"{len(jobs)} pending jobs; up to {len(args.gpus)*args.jobs_per_gpu} concurrent")
        return
    if not jobs:
        print("All selected experiments are already complete.")
        return
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               HF_HOME=str(ROOT/".cache/huggingface"), OMP_NUM_THREADS=str(args.cpu_threads),
               MKL_NUM_THREADS=str(args.cpu_threads), OPENBLAS_NUM_THREADS=str(args.cpu_threads))
    session = ROOT/"runs/dino/_parallel_logs"/str(time.time_ns())
    with ExitStack() as stack:
        for gpu in sorted(args.gpus):
            stack.enter_context(run_lock(ROOT/"runs/dino"/f"_gpu{gpu}_launcher"))
        # Same per-GPU locks as the serial launcher; never run both launchers on
        # the same GPU concurrently. Per-output trainer locks remain in force.
        code = schedule(jobs, args.gpus, args.jobs_per_gpu, session, env,
                        progress_every=args.progress_every, min_free_gib=args.min_free_gib,
                        memory_reader=free_memory)
    print(f"Launcher finished with code {code}. Session status: {session/'status.json'}", flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
