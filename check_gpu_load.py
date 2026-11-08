"""Short, isolated CUDA load check using the actual training/evaluation entrypoints.

Run explicitly: python check_gpu_load.py --steps 30
Uses reports/generalization_v3_gpu_load/<timestamp>, never formal run directories.
"""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
VARIANTS=("baseline","aug_reference","surface_only","zero_only","small_only","balanced",
          "random25","random50","mixstyle25","mixstyle50","row_encoder","row_ncc")


def worker(args):
    import torch
    torch.set_num_threads(4)
    torch.cuda.init()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    result={"variant":args.variant,"gpu":os.environ.get("CUDA_VISIBLE_DEVICES"),
            "batch_size":8,"workers":2,"amp":True,"steps":args.steps,
            "pid":os.getpid(),"gpu_name":torch.cuda.get_device_name(),"passed":False}
    run=args.output/args.variant
    try:
        cfg=json.loads((args.config_dir/f"{args.variant}.json").read_text())
        cfg.update(steps=args.steps,eval_every=args.steps,log_every=5,batch_size=8,workers=2)
        if args.protocol=="morphology":
            cfg["selection"].update(holdout_families=["steps_mesa","curved_lines"],holdout_weight=.5)
        config=args.output/"_configs"/f"{args.variant}.json"
        config.write_text(json.dumps(cfg,indent=2)+"\n")
        sys.argv=[str(ROOT/"train.py"),"--config",str(config),"--output",str(run),"--progress","never"]
        runpy.run_path(str(ROOT/"train.py"),run_name="__main__")
        torch.cuda.synchronize()
        result.update(train_and_validation_s=time.monotonic()-started,
                      training_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      training_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        # Inspect CPU copies: leave CUDA peak measurements unaffected.
        ck=torch.load(run/"last.pt",map_location="cpu",weights_only=False)
        effective=ck["scheduler"]["last_epoch"]
        result.update(effective_optimizer_updates=effective,amp_skipped_updates=args.steps-effective,
                      final_selection_score=ck["best_selection_score"])
        if not all(bool(torch.isfinite(v).all()) for v in ck["model"].values()):
            raise FloatingPointError("Checkpoint contains nonfinite weights")
        del ck
        with (run/"train_log.csv").open() as fh:
            rows=list(csv.DictReader(fh))
        timed=[r for r in rows if int(r["step"])>=5]
        if len(timed)>1:
            result["training_seconds_per_step_after_step5"]=(float(timed[-1]["elapsed_s"])-float(timed[0]["elapsed_s"]))/(
                int(timed[-1]["step"])-int(timed[0]["step"]))
        torch.cuda.reset_peak_memory_stats()
        eval_started=time.monotonic()
        sys.argv=[str(ROOT/"evaluate.py"),"--checkpoint",str(run/"best.pt"),
                  "--output",str(run/"evaluation"),"--splits","val","--batch-size","8"]
        runpy.run_path(str(ROOT/"evaluate.py"),run_name="__main__")
        torch.cuda.synchronize()
        result.update(evaluation_s=time.monotonic()-eval_started,
                      evaluation_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      evaluation_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,passed=True)
    except BaseException as exc:
        result.update(error=repr(exc),traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        result["wall_s"]=time.monotonic()-started
        (args.output/f"{args.variant}_profile.json").write_text(json.dumps(result,indent=2)+"\n")
    return 0 if result["passed"] else 1


def gpu_snapshot():
    result=subprocess.run(["nvidia-smi","--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                           "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=10,check=True)
    return [{"gpu":r[0].strip(),"name":r[1].strip(),"total_mib":int(r[2]),
             "used_mib":int(r[3]),"utilization_pct":int(r[4])}
            for r in csv.reader(result.stdout.splitlines())]


def check_gpu_admission(snapshot,gpus,require_idle=False,min_free_mib=0):
    """Busy devices can be shared when the requested memory headroom exists."""
    if min_free_mib<0:raise ValueError('Minimum free memory must be nonnegative')
    if not set(gpus)<=set(r['gpu'] for r in snapshot):
        raise RuntimeError('Requested GPU devices unavailable')
    selected=[r for r in snapshot if r['gpu'] in gpus]
    if require_idle and any(r['used_mib']>2048 or r['utilization_pct']>20 for r in selected):
        raise RuntimeError('GPUs are busy. Run the six-slot smoke check after the current tasks finish; no new jobs started.')
    insufficient=[r for r in selected if r['total_mib']-r['used_mib']<min_free_mib]
    if insufficient:
        details=', '.join(f"GPU {r['gpu']}: {r['total_mib']-r['used_mib']} MiB free" for r in insufficient)
        raise RuntimeError(f'Insufficient memory headroom ({details}); need at least {min_free_mib} MiB per GPU. No new jobs started.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",type=int,default=30)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--gpus",nargs=2,default=["0","1"])
    parser.add_argument("--config-dir",type=Path,default=ROOT/"configs/generalization_v3")
    parser.add_argument("--variants",nargs="+",default=list(VARIANTS))
    parser.add_argument("--protocol",choices=("morphology","drift","joint"),default="morphology")
    parser.add_argument('--require-idle',action='store_true',help='Refuse to add six jobs to busy GPUs')
    parser.add_argument('--min-free-mib',type=int,default=0,help='Allow shared GPUs when each has at least this much free memory')
    parser.add_argument("--variant",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.steps<10 or len(set(args.gpus))!=2:
        parser.error("Need >=10 steps and two distinct GPUs")
    if args.min_free_mib<0:parser.error('--min-free-mib must be nonnegative')
    if args.variant:
        return worker(args)
    if len(set(args.variants))!=len(args.variants) or any(Path(n).name!=n or not (args.config_dir/f'{n}.json').is_file() for n in args.variants):
        parser.error("Variants must be unique configuration stems")
    baseline=gpu_snapshot()
    check_gpu_admission(baseline,args.gpus,args.require_idle,args.min_free_mib)
    default_folder="generalization_v4_gpu_load" if args.protocol=="drift" else "generalization_v3_gpu_load"
    if args.protocol=='joint':default_folder='generalization_v5_gpu_load'
    args.output=(args.output or ROOT/"reports"/default_folder/datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"_configs").mkdir()
    slots=[gpu for _ in range(3) for gpu in args.gpus]
    active={}
    pending=list(args.variants)
    profiles=[]
    samples=[]
    started=time.monotonic()
    print(f"Load-check output: {args.output}",flush=True)
    print(json.dumps({"initial_gpu_state":baseline}),flush=True)
    try:
        while pending or active:
            for slot,gpu in enumerate(slots):
                if slot in active or not pending:
                    continue
                name=pending.pop(0)
                log=(args.output/f"{name}.log").open("w")
                command=[sys.executable,"-u",str(Path(__file__).resolve()),"--variant",name,
                         "--steps",str(args.steps),"--output",str(args.output),
                         "--config-dir",str(args.config_dir.resolve()),"--protocol",args.protocol]
                env={**os.environ,"CUDA_VISIBLE_DEVICES":gpu,"OMP_NUM_THREADS":"4","OPENBLAS_NUM_THREADS":"1"}
                process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                active[slot]={"process":process,"log":log,"variant":name,"gpu":gpu}
                print(f"GPU {gpu}, slot {slot}: {name}",flush=True)
            sample={"elapsed_s":round(time.monotonic()-started,2),"gpus":gpu_snapshot(),
                    "active_jobs":[{"gpu":i["gpu"],"variant":i["variant"],"pid":i["process"].pid} for i in active.values()]}
            samples.append(sample)
            with (args.output/"gpu_samples.jsonl").open("a") as fh:
                fh.write(json.dumps(sample)+"\n")
            for slot,item in list(active.items()):
                code=item["process"].poll()
                if code is None:
                    continue
                item["log"].close()
                path=args.output/f"{item['variant']}_profile.json"
                profile=json.loads(path.read_text()) if path.exists() else {
                    "variant":item["variant"],"gpu":item["gpu"],"passed":False,"error":"Worker exited without profile"}
                profile["exit_code"]=code
                profiles.append(profile)
                del active[slot]
                print(json.dumps(profile),flush=True)
            time.sleep(1.)
    finally:
        for item in active.values():
            if item["process"].poll() is None:
                os.killpg(item["process"].pid,signal.SIGTERM)
                try:
                    item["process"].wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(item["process"].pid,signal.SIGKILL)
                    item["process"].wait()
            item["log"].close()
    summary={"passed":len(profiles)==len(args.variants) and all(p["passed"] and p["exit_code"]==0 for p in profiles),
             "admission_policy":{"require_idle":args.require_idle,"min_free_mib":args.min_free_mib},
             "steps_per_run":args.steps,"batch_size":8,"workers_per_run":2,"jobs_per_gpu":3,
             "wall_s":time.monotonic()-started,"initial_gpu_state":baseline,"profiles":profiles,
             "gpu_observations":{gpu:{"peak_used_mib":max(g["used_mib"] for s in samples for g in s["gpus"] if g["gpu"]==gpu),
                "max_active_jobs":max(sum(j["gpu"]==gpu for j in s["active_jobs"]) for s in samples),
                "peak_utilization_pct":max(g["utilization_pct"] for s in samples for g in s["gpus"] if g["gpu"]==gpu)} for gpu in args.gpus},
             "purpose":"Short load check only; checkpoints are not formal experiment results"}
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k!="profiles"}),flush=True)
    return 0 if summary["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
