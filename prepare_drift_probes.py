"""Generate fixed drift-development views of val surfaces; never read any test split."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import numpy as np
from afm_exp.synthesis import stable_seed,warp_numpy,correction_mask

ROOT=Path(__file__).resolve().parent
KINDS=("probe_sinusoid","probe_gaussian","probe_triangle")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe_curve(rows,rng,max_px,kind):
    t=np.linspace(0,1,rows)
    if kind=="probe_sinusoid":
        curve=np.sin(2*np.pi*rng.uniform(1.,5.)*t+rng.uniform(0,2*np.pi))
    elif kind=="probe_gaussian":
        curve=np.exp(-.5*((t-rng.uniform(.25,.75))/rng.uniform(.04,.18))**2)
    elif kind=="probe_triangle":
        curve=2/np.pi*np.arcsin(np.sin(2*np.pi*(rng.uniform(.8,4.)*t+rng.uniform(0,1))))
    else:
        raise ValueError("Unknown development probe; final test drift kinds are not allowed")
    curve-=curve.mean()
    curve*=rng.uniform(3.,max_px)/max(float(np.abs(curve).max()),1e-8)
    return curve.astype(np.float32)


def verify_probe(root,data):
    spec=json.loads((root/"probe_spec.json").read_text())
    if spec["source_val_manifest_sha256"]!=digest(data/"manifests/val.jsonl") or spec["base_generation_sha256"]!=digest(data/"generation_config.json"):
        raise ValueError("Drift development cache differs from source val data")
    if spec["generator_sha256"]!=digest(Path(__file__)):
        raise ValueError("Probe generator changed; use a new probe output directory")
    records=[json.loads(line) for line in (root/"manifests/val_drift_probe.jsonl").read_text().splitlines()]
    if len(records)!=spec["samples"] or len({r["id"] for r in records})!=len(records):
        raise ValueError("Incomplete or duplicate drift-development samples")
    for record in records:
        if record["drift_kind"] not in KINDS or digest(root/record["npz"])!=record["npz_sha256"]:
            raise ValueError("Probe data integrity check failed")
    fingerprint=hashlib.sha256((root/"probe_spec.json").read_bytes()+(root/"manifests/val_drift_probe.jsonl").read_bytes()).hexdigest()
    return spec,fingerprint


def prepare(data,output,seed=20261107):
    output.mkdir(parents=True,exist_ok=True)
    with (output/".prepare.lock").open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (output/"probe_spec.json").exists():
            spec,_=verify_probe(output,data)
            if spec["seed"]!=seed:raise ValueError("Cached probe seed differs")
            return spec
        cfg=json.loads((data/"generation_config.json").read_text())
        source=[json.loads(line) for line in (data/"manifests/val.jsonl").read_text().splitlines() if line.strip()]
        surfaces={}
        for r in source:
            surfaces.setdefault(r["surface_id"],r)
        records=[]
        (output/"samples").mkdir(exist_ok=True);(output/"manifests").mkdir(exist_ok=True)
        for sid,r in sorted(surfaces.items()):
            if r["family"] not in cfg["train_families"]:raise ValueError("Probe val uses a nontraining morphology")
            with np.load(data/r["npz"],allow_pickle=False) as z:clean=z["clean"].copy()
            for kind in KINDS:
                rng=np.random.default_rng(stable_seed(seed,"drift-validation-v4",sid,kind))
                dx=probe_curve(len(clean),rng,cfg["drift_max_px"],kind)
                geometry=warp_numpy(clean,-dx)
                sigma=float(rng.uniform(*cfg["noise_sigma_nm"]))
                raw=geometry+rng.normal(0,sigma,clean.shape).astype(np.float32)
                sample_id=f"{sid}__{kind}"
                path=output/"samples"/f"{sample_id}.npz"
                temp=path.with_suffix('.tmp')
                with temp.open('wb') as fh:
                    np.savez_compressed(fh,clean=clean,raw=raw,geometry_raw=geometry,dx=dx,dy=np.zeros_like(dx),dz=np.zeros_like(dx),valid_mask=correction_mask(dx,clean.shape[1]))
                temp.replace(path)
                records.append({"id":sample_id,"family":r["family"],"surface_id":sid,"drift_kind":kind,
                                "npz":str(path.relative_to(output)),"npz_sha256":digest(path),"source_val_id":r["id"],
                                "is_zero":False,"noise_sigma_nm":sigma})
        manifest=output/"manifests/val_drift_probe.jsonl"
        manifest.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in records))
        (output/"generation_config.json").write_text(json.dumps(cfg,indent=2)+'\n')
        spec={"schema":1,"seed":seed,"samples":len(records),"surfaces":len(surfaces),"kinds":list(KINDS),
              "source_val_manifest_sha256":digest(data/"manifests/val.jsonl"),"base_generation_sha256":digest(data/"generation_config.json"),
              "generator_sha256":digest(Path(__file__)),"purpose":"development validation only; never training; shares val clean surfaces",
              "parameters":{"sinusoid_cycles":[1,5],"gaussian_center":[.25,.75],"gaussian_width":[.04,.18],"triangle_cycles":[.8,4],"max_abs_amplitude_px":[3,cfg['drift_max_px']]}}
        (output/"probe_spec.json").write_text(json.dumps(spec,indent=2)+'\n')
        verify_probe(output,data)
        return spec


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--output',type=Path,default=ROOT/'data/drift_validation_v4')
    parser.add_argument('--seed',type=int,default=20261107)
    args=parser.parse_args()
    print(json.dumps(prepare(args.data,args.output,args.seed),indent=2))
