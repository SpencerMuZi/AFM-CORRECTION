"""Run configurable concurrent experiments per GPU, then evaluate and compare."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from summarize_ablations import summarize

ROOT=Path(__file__).resolve().parent
VARIANTS=("baseline","aug","matching","regularized","combined")


def resume_plan(job,resume):
    """Validate without mutating outputs; missing checkpoints require a fresh run."""
    run=job["run"]
    checkpoint=None
    restart=False
    complete=(job["evaluation"]/"all_metrics.json").is_file()
    if run.exists() and any(run.iterdir()):
        if not resume:
            raise ValueError(f"Existing output: {run}; use --resume or a new --output")
        config=run/"training_config.json"
        checkpoint=next((run/name for name in ("last.pt","best.pt") if (run/name).is_file()),None)
        if config.exists():
            if json.loads(config.read_text())!=job["config"]:
                raise ValueError(f"Resume config differs: {run}")
        elif checkpoint is not None or complete:
            raise ValueError(f"Cannot verify checkpoint config: {config}")
        restart=checkpoint is None and not complete
    incomplete_evaluation=job["evaluation"].exists() and not (job["evaluation"]/"all_metrics.json").is_file()
    if incomplete_evaluation and not resume:
        raise ValueError(f"Incomplete evaluation directory: {job['evaluation']}; use --resume")
    return {"checkpoint":checkpoint,"restart":restart,"archive_evaluation":incomplete_evaluation and not restart}


def prepare_resume(job,plan,output):
    """Archive interrupted artifacts under the launcher lock; never delete them."""
    path=job["run"] if plan["restart"] else job["evaluation"] if plan["archive_evaluation"] else None
    if path is not None:
        archive=output/"_interrupted"/f"{job['name']}_{path.name}_{time.time_ns()}"
        archive.parent.mkdir(parents=True,exist_ok=True)
        path.rename(archive)
        action="Restarting from step 0 (no checkpoint)" if plan["restart"] else "Retrying interrupted evaluation"
        print(f"{action}: {job['name']}; previous files preserved at {archive}",flush=True)
    job["resume_checkpoint"]=plan["checkpoint"]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpus",nargs="+",default=["0","1"])
    ap.add_argument("--jobs-per-gpu",type=int,default=3,help="Concurrent train/evaluation tasks per GPU (default: 3)")
    ap.add_argument("--config-dir",type=Path,default=ROOT/"configs/generalization")
    ap.add_argument("--variants",nargs="+",help="Config stems; defaults to v2 variants or all JSONs in --config-dir")
    ap.add_argument("--seeds",nargs="+",type=int,default=[20261104])
    ap.add_argument("--output",type=Path,default=ROOT/"runs/generalization_v2")
    ap.add_argument("--data",type=Path,default=ROOT/"data")
    ap.add_argument("--steps",type=int)
    ap.add_argument("--batch-size",type=int)
    ap.add_argument("--workers",type=int)
    ap.add_argument("--holdout-families",nargs="+",help="Exclude source families from training and use val for development OOD selection")
    ap.add_argument("--evaluation-splits",nargs="+",default=["test_id","test_shape_ood","test_drift_ood","test_zero"])
    ap.add_argument("--evaluation-families",nargs="+",help="Filter evaluation to selected morphology families")
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--dry-run",action="store_true",help="Print schedule without creating files or starting processes")
    args=ap.parse_args()
    if args.variants is None:
        args.variants=(list(VARIANTS) if args.config_dir.resolve()==(ROOT/"configs/generalization").resolve()
                       else [p.stem for p in sorted(args.config_dir.glob("*.json"))])
    if not args.variants:
        ap.error("No experiment JSON configs found")
    for variant in args.variants:
        if Path(variant).name!=variant or not (args.config_dir/f"{variant}.json").is_file():
            ap.error(f"Unknown variant: {variant}")
    if args.jobs_per_gpu<1:
        ap.error("--jobs-per-gpu must be >= 1")
    if len(set(args.gpus))!=len(args.gpus) or len(set(args.variants))!=len(args.variants) or len(set(args.seeds))!=len(args.seeds):
        ap.error("GPU ids, variants and seeds must not contain duplicates")
    for key in ("steps","batch_size","workers"):
        value=getattr(args,key)
        if value is not None and value<(0 if key=="workers" else 1):
            ap.error(f"Invalid --{key.replace('_','-')}")
    output=args.output.resolve()
    jobs=[]
    for seed in args.seeds:
        for variant in args.variants:
            cfg=json.loads((args.config_dir/f"{variant}.json").read_text())
            cfg["seed"]=seed
            if args.holdout_families:
                cfg.setdefault("selection",{}).update(holdout_families=args.holdout_families,holdout_weight=.5)
            for key in ("steps","batch_size","workers"):
                if getattr(args,key) is not None:
                    cfg[key]=getattr(args,key)
            name=f"{variant}_seed{seed}"
            jobs.append({"name":name,"config":cfg,"run":output/name,"evaluation":output/name/"evaluation"})
    # Fail before starting any process if a source holdout is invalid.
    from afm_exp.selection import configure_holdout
    generation=json.loads((args.data/"generation_config.json").read_text())
    for job in jobs:
        configure_holdout(generation,job["config"].get("selection",{}))
        saved_evaluation=job["evaluation"]/"all_metrics.json"
        if saved_evaluation.exists() and set(json.loads(saved_evaluation.read_text())["splits"])!=set(args.evaluation_splits):
            ap.error(f"Evaluation splits differ for {job['name']}; use a new --output")
        if saved_evaluation.exists() and json.loads(saved_evaluation.read_text()).get("families")!=args.evaluation_families:
            ap.error(f"Evaluation families differ for {job['name']}; use a new --output")
    if args.dry_run:
        for job in jobs:
            print(json.dumps({"run":job["name"],"eligible_gpus":args.gpus,
                              "jobs_per_gpu":args.jobs_per_gpu,"max_concurrent_jobs":len(args.gpus)*args.jobs_per_gpu,
                              "steps":job["config"]["steps"],"train_samples":job["config"]["steps"]*job["config"]["batch_size"],
                              "output":str(job["run"]),"evaluation_after_training":True,
                              "selection":job["config"].get("selection",{}),
                              "evaluation_splits":args.evaluation_splits,"evaluation_families":args.evaluation_families,
                              "model":job["config"]["model"]}))
        return
    # Check all output paths before starting any jobs.
    for job in jobs:
        try:
            job["resume_plan"]=resume_plan(job,args.resume)
        except ValueError as exc:
            ap.error(str(exc))
    output.mkdir(parents=True,exist_ok=True)
    with (output/".launcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            ap.error("Another launcher is already using this output directory")
        (output/"_configs").mkdir(exist_ok=True)
        (output/"_logs").mkdir(exist_ok=True)
        manifest={"created_at":time.strftime("%Y-%m-%dT%H:%M:%S%z"),"python":sys.executable,
                  "gpus":args.gpus,"jobs_per_gpu":args.jobs_per_gpu,"argv":sys.argv,"source_sha256":{}}
        for source in [ROOT/"train.py",ROOT/"evaluate.py",ROOT/"run_ablations.py",ROOT/"prepare_drift_probes.py",
                       ROOT/'DriftNet/scripts/model.py',*sorted((ROOT/"afm_exp").glob("*.py"))]:
            manifest["source_sha256"][str(source.relative_to(ROOT))]=hashlib.sha256(source.read_bytes()).hexdigest()
        (output/f"manifest_{time.time_ns()}.json").write_text(json.dumps(manifest,indent=2))
        pending=[]
        for job in jobs:
            prepare_resume(job,job["resume_plan"],output)
            config=output/"_configs"/f"{job['name']}.json"
            config.write_text(json.dumps(job["config"],indent=2)+"\n")
            job["config_path"]=config
            if args.resume and (job["evaluation"]/"all_metrics.json").is_file():
                print(f"Already finished: {job['name']}",flush=True)
            else:
                pending.append(job)
        active={}
        failures=[]
        # Interleave GPUs so a partial final wave is distributed across cards.
        slots=[gpu for _ in range(args.jobs_per_gpu) for gpu in args.gpus]

        def start(job,gpu,position,stage):
            env={**os.environ,"CUDA_VISIBLE_DEVICES":gpu,"OMP_NUM_THREADS":"4","OPENBLAS_NUM_THREADS":"1"}
            if stage=="train":
                command=[sys.executable,"-u",str(ROOT/"train.py"),"--data",str(args.data.resolve()),
                         "--config",str(job["config_path"]),"--output",str(job["run"]),
                         "--progress","always","--progress-position",str(position)]
                if job["resume_checkpoint"] is not None:
                    command.extend(("--resume",str(job["resume_checkpoint"])))
            else:
                command=[sys.executable,"-u",str(ROOT/"evaluate.py"),"--data",str(args.data.resolve()),
                         "--checkpoint",str(job["run"]/"best.pt"),"--output",str(job["evaluation"]),
                         "--batch-size",str(job["config"]["batch_size"]),"--splits",*args.evaluation_splits]
                if args.evaluation_families:command.extend(("--families",*args.evaluation_families))
            fh=(output/"_logs"/f"{job['name']}.log").open("a")
            fh.write(json.dumps({"stage":stage,"gpu":gpu,"command":command})+"\n")
            fh.flush()
            process=subprocess.Popen(command,env=env,stdout=fh,start_new_session=True)
            active[position]={"job":job,"gpu":gpu,"position":position,"stage":stage,"process":process,"log":fh}
            print(f"GPU {gpu} slot {position} {stage}: {job['name']}",flush=True)

        try:
            while pending or active:
                for position,gpu in enumerate(slots):
                    if position not in active and pending:
                        start(pending.pop(0),gpu,position,"train")
                for position,item in list(active.items()):
                    code=item["process"].poll()
                    if code is None:
                        continue
                    item["log"].close()
                    del active[position]
                    if code:
                        failures.append({"run":item["job"]["name"],"stage":item["stage"],"exit_code":code})
                        print(f"FAILED: {failures[-1]}",flush=True)
                    elif item["stage"]=="train":
                        start(item["job"],item["gpu"],position,"evaluate")
                    else:
                        print(f"Finished: {item['job']['name']}",flush=True)
                time.sleep(.3)
        finally:
            for item in active.values():
                if item["process"].poll() is None:
                    try:
                        os.killpg(item["process"].pid,signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        item["process"].wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(item["process"].pid,signal.SIGKILL)
                        item["process"].wait()
                item["log"].close()
        reference=(ROOT/"runs/eval_context_multishape/all_metrics.json"
                   if args.config_dir.resolve()==(ROOT/"configs/generalization").resolve()
                   and "test_id" in args.evaluation_splits else None)
        summarize(output,reference)
        (output/"failures.json").write_text(json.dumps(failures,indent=2))
        print(f"Comparison: {output/'comparison.csv'}",flush=True)
        if failures:
            raise SystemExit(1)


if __name__=="__main__":
    main()
