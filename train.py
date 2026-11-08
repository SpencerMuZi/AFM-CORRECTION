"""Train on NVIDIA CUDA, or run --preflight without updating any weights."""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from afm_exp.dataset import FixedDataset, TrainingDataset
from afm_exp.factory import build_model
from afm_exp.objectives import training_loss,evaluate_loader,regularization_loss
from afm_exp.selection import configure_holdout,validation_score

ROOT=Path(__file__).resolve().parent


def to_device(batch,device):
    return {k:v.to(device,non_blocking=True) if torch.is_tensor(v) else v for k,v in batch.items()}


def atomic_save(value,path):
    temporary=path.with_suffix(".tmp")
    torch.save(value,temporary)
    os.replace(temporary,path)


def experiment_fingerprint(data,cfg):
    digest=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode())
    for name in ("train","val"):
        digest.update((data/"manifests"/f"{name}.jsonl").read_bytes())
    return digest.hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=ROOT/"data")
    ap.add_argument("--config",type=Path,default=ROOT/"configs/train.json")
    ap.add_argument("--output",type=Path,default=ROOT/"runs/context_multishape")
    ap.add_argument("--device",choices=["cuda","cpu"])
    ap.add_argument("--source",choices=["online","disk"])
    ap.add_argument("--encoder",choices=["context","row"])
    ap.add_argument("--train-families",nargs="+")
    ap.add_argument("--batch-size",type=int)
    ap.add_argument("--workers",type=int)
    ap.add_argument("--steps",type=int)
    ap.add_argument("--seed",type=int)
    ap.add_argument("--resume",type=Path)
    ap.add_argument("--progress",choices=["auto","always","never"],default="auto")
    ap.add_argument("--progress-position",type=int,default=0)
    ap.add_argument("--preflight",action="store_true",help="Forward/backward check only; no optimizer step or checkpoint")
    args=ap.parse_args()
    cfg=json.loads((args.data/"generation_config.json").read_text())
    training=json.loads(args.config.read_text())
    for attr,key in (("device","device"),("source","source"),("batch_size","batch_size"),
                     ("workers","workers"),("steps","steps"),("seed","seed")):
        if getattr(args,attr) is not None:
            training[key]=getattr(args,attr)
    if args.encoder:
        training["model"]["encoder"]=args.encoder
    if args.train_families:
        if not set(args.train_families)<=set(cfg["train_families"]):
            raise ValueError("Training families must be a subset of the configured training families")
        cfg["train_families"]=args.train_families
    if training["steps"]<1 or training["batch_size"]<1 or training["workers"]<0:
        raise ValueError("Invalid steps, batch size or worker count")
    regularization=training.get("regularization",{})
    regularize_every=regularization.get("every",1)
    if regularize_every<1:
        raise ValueError("regularization.every must be >= 1")
    selection=training.get("selection",{})
    if selection.get('anchor'):
        anchor=selection['anchor']
        for path,digest in anchor['files_sha256'].items():
            if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=digest:
                raise ValueError(f'Joint validation anchor file changed: {path}')
    cfg=configure_holdout(cfg,selection)
    selection_identity_weight=selection.get("identity_weight",0.)
    probe_root=None
    probe_fingerprint=None
    if selection.get("drift_probe"):
        from prepare_drift_probes import verify_probe
        probe_root=Path(selection["drift_probe"]["root"])
        if not probe_root.is_absolute():probe_root=ROOT/probe_root
        _,probe_fingerprint=verify_probe(probe_root,args.data)
    device=torch.device(training["device"])
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install the NVIDIA build of PyTorch; use --device cpu only for checks.")
    torch.manual_seed(training["seed"])
    np.random.seed(training["seed"])
    if device.type=="cpu":
        torch.set_num_threads(min(4,os.cpu_count() or 1))
    amp=bool(training["amp"] and device.type=="cuda")
    model=build_model(training["model"]).to(device)
    fingerprint=experiment_fingerprint(args.data,cfg)
    if probe_fingerprint:
        fingerprint=hashlib.sha256((fingerprint+probe_fingerprint).encode()).hexdigest()
    if args.preflight:
        ds=TrainingDataset(cfg,training,args.data)
        batch=to_device(next(iter(DataLoader(ds,batch_size=min(training["batch_size"],2),num_workers=0))),device)
        model.train()
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
            estimates=model(batch["raw"])
            loss,parts=training_loss(estimates,batch,training["loss"])
            if regularization:
                auxiliary,auxiliary_parts=regularization_loss(model,estimates,batch,regularization)
                loss=loss+auxiliary
                parts.update(auxiliary_parts)
        loss.backward()  # derivative check only; NEVER optimizer.step()
        gradients=[p.grad for p in model.parameters() if p.grad is not None]
        assert torch.isfinite(loss) and all(torch.isfinite(g).all() for g in gradients)
        assert any(bool(g.abs().max()>0) for g in gradients)
        assert all(p.shape==batch["dx"].shape for p in estimates)
        report={"passed":True,"operation":"forward/backward only; zero optimizer updates; no trained weights",
                "device":str(device),"torch":torch.__version__,"amp":amp,"shape":list(batch["raw"].shape),
                "parameter_count":sum(p.numel() for p in model.parameters()),"loss":float(loss.detach()),
                "loss_parts":parts,"source":training["source"],"model":training["model"],
                "augmentation":training.get("augmentation",{}),"selection":selection,
                "train_families":cfg["train_families"],
                "data_fingerprint":fingerprint}
        args.output.mkdir(parents=True,exist_ok=True)
        (args.output/"preflight.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))
        return
    if args.output.exists() and any(args.output.iterdir()) and args.resume is None:
        raise FileExistsError("Run directory is not empty. Choose a new --output or use --resume.")
    args.output.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW(model.parameters(),lr=training["learning_rate"],weight_decay=training["weight_decay"])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=training["steps"],eta_min=training["learning_rate"]*.05)
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    start,best=0,float("inf")
    best_macro=float("inf")
    best_unconstrained=float('inf')
    if args.resume:
        ck=torch.load(args.resume,map_location=device,weights_only=False)
        if ck["data_fingerprint"]!=fingerprint or ck["training"]!=training:
            raise ValueError("Resume configuration/data differ from checkpoint. Use the original configuration.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start=ck["step"]
        best=ck.get("best_selection_score",ck["best_validation_macro_dx_mae_px"])
        best_macro=ck["best_validation_macro_dx_mae_px"]
        best_unconstrained=ck.get('best_unconstrained_selection_score',float('inf'))
        torch.set_rng_state(ck["torch_rng_state"].cpu())
        if device.type=="cuda" and ck.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng_state"]])
    environment={"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
                 "device":str(device),"cuda_runtime":torch.version.cuda,
                 "gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                 "amp":amp,"data_fingerprint":fingerprint,
                 "cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),
                 "reproducibility":"Seeded samples/checkpoints; CUDA grid_sample backward can be nondeterministic."}
    (args.output/"training_config.json").write_text(json.dumps(training,indent=2))
    (args.output/"generation_config.json").write_text(json.dumps(cfg,indent=2))
    (args.output/"environment.json").write_text(json.dumps(environment,indent=2))
    ds=TrainingDataset(cfg,training,args.data,start=start*training["batch_size"])
    workers=training["workers"]
    loader=DataLoader(ds,batch_size=training["batch_size"],num_workers=workers,
                      pin_memory=device.type=="cuda",persistent_workers=workers>0)
    validation=DataLoader(FixedDataset(args.data,"val"),batch_size=training["batch_size"],num_workers=0)
    probe_validation=(DataLoader(FixedDataset(probe_root,"val_drift_probe"),batch_size=training["batch_size"],num_workers=0)
                      if probe_root else None)
    log_path=args.output/"train_log.csv"
    append=log_path.exists() and start>0
    fields=["step","loss","curve","difference","image","gradient","lr","elapsed_s"]
    if training["loss"].get("shear",0)>0:fields.append("shear")
    if regularization:
        fields.extend(("identity","equivariance"))
    t0=time.monotonic()
    show_progress=args.progress=="always" or (args.progress=="auto" and sys.stderr.isatty())
    progress=tqdm(total=training["steps"],initial=start,desc=args.output.name,
                  unit="step",dynamic_ncols=True,disable=not show_progress,
                  position=args.progress_position,mininterval=1.)
    with log_path.open("a" if append else "w",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=fields)
        if not append:
            writer.writeheader()
        for step,batch in enumerate(loader,start=start+1):
            model.train()
            batch=to_device(batch,device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                estimates=model(batch["raw"])
                loss,parts=training_loss(estimates,batch,training["loss"])
                if regularization:
                    parts.update(identity=0.,equivariance=0.)
                    if step%regularize_every==0:
                        auxiliary,auxiliary_parts=regularization_loss(model,estimates,batch,regularization)
                        loss=loss+auxiliary
                        parts.update(auxiliary_parts)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            previous_scale=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale()>=previous_scale:
                scheduler.step()
            progress.update(1)
            if step%training["log_every"]==0 or step==1:
                row={"step":step,"loss":float(loss.detach()),**parts,"lr":opt.param_groups[0]["lr"],
                     "elapsed_s":round(time.monotonic()-t0,1)}
                writer.writerow(row)
                fh.flush()
                print(json.dumps(row),flush=True)
                progress.set_postfix(loss=f"{row['loss']:.3f}",best=f"{best:.3f}",refresh=False)
            if step%training["eval_every"]==0 or step==training["steps"]:
                report=evaluate_loader(model,validation,device,include_identity=selection_identity_weight>0)
                if probe_validation is not None:
                    report["drift_probe"]=evaluate_loader(model,probe_validation,device)
                metric=validation_score(report,selection)
                improved=metric<best
                raw_metric=report.get('unconstrained_selection_score',metric)
                raw_improved=raw_metric<best_unconstrained
                best_unconstrained=min(best_unconstrained,raw_metric)
                best=min(best,metric)
                if improved:
                    best_macro=report["macro_dx_mae_px"]
                (args.output/f"validation_step_{step:06d}.json").write_text(json.dumps(report,indent=2))
                checkpoint={"schema_version":1,"model":model.state_dict(),"model_config":model.config,
                            "optimizer":opt.state_dict(),"scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),
                            "step":step,"best_validation_macro_dx_mae_px":best_macro,
                            "best_selection_score":best,"training":copy.deepcopy(training),
                            "generation":copy.deepcopy(cfg),"data_fingerprint":fingerprint,
                            "torch_rng_state":torch.get_rng_state(),
                            "cuda_rng_state":torch.cuda.get_rng_state_all() if device.type=="cuda" else None}
                if selection.get('guards'):
                    checkpoint.update(guard_feasible=report['guard_feasible'],
                                      best_unconstrained_selection_score=best_unconstrained)
                atomic_save(checkpoint,args.output/"last.pt")
                if improved:
                    atomic_save(checkpoint,args.output/"best.pt")
                    if report.get('guard_feasible',False):atomic_save(checkpoint,args.output/'best_feasible.pt')
                if selection.get('guards') and raw_improved:
                    atomic_save(checkpoint,args.output/'best_unconstrained.pt')
                print(f"validation step={step} macro_dx_MAE={report['macro_dx_mae_px']:.4f}px "
                      f"selection_score={metric:.4f} best_score={best:.4f}",flush=True)
                progress.set_postfix(val=f"{report['macro_dx_mae_px']:.3f}",best=f"{best:.3f}")
    progress.close()
    print(f"Finished. Best checkpoint: {args.output/'best.pt'}")


if __name__=="__main__":
    main()
