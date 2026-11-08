"""Generate a fixed audit/training set, disjoint by source surface identity."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from afm_exp.synthesis import make_surface, make_sample, stable_seed, TRAIN_FAMILIES, HELDOUT_FAMILIES
from afm_exp.visualize import comparison, overview, save_height, build_preview_gallery

ROOT = Path(__file__).resolve().parent


def write_csv(path,array,header):
    np.savetxt(path,array,delimiter=",",fmt="%.7g",header=header)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",type=Path,default=ROOT/"configs/experiment.json")
    ap.add_argument("--output",type=Path,default=ROOT/"data")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg["rows"]<65 or cfg["cols"]<64 or cfg["drift_max_px"]>=cfg["cols"]/3:
        raise ValueError("Need rows>=65, cols>=64 and max drift < cols/3")
    if set(cfg["train_families"])&set(cfg["heldout_families"]):
        raise ValueError("Held-out shape families must be disjoint")
    if set(cfg["train_families"])-set(TRAIN_FAMILIES) or set(cfg["heldout_families"])-set(HELDOUT_FAMILIES):
        raise ValueError("Unknown or incorrectly partitioned shape family")
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output is not empty: {out}. Choose a new --output directory.")
    out.mkdir(parents=True,exist_ok=True)
    (out/"manifests").mkdir()
    (out/"previews").mkdir()
    shutil.copyfile(args.config,out/"generation_config.json")
    examples,counts,surface_hashes = {},{},set()
    splits = cfg["surfaces_per_family"]
    for split,n_surfaces in splits.items():
        if split=="test_shape_ood":
            families = cfg["heldout_families"]
        elif split=="test_zero":
            families = cfg["train_families"]+cfg["heldout_families"]
        else:
            families = cfg["train_families"]
        records=[]
        for family in families:
            for j in range(n_surfaces):
                surface_id = f"{split}__{family}__{j:04d}"
                shape_seed = stable_seed(cfg["seed"],"surface",surface_id)
                clean,shape_info = make_surface(family,cfg,shape_seed)
                digest = hashlib.sha256(clean.tobytes()).hexdigest()
                if digest in surface_hashes:
                    raise RuntimeError(f"Duplicate clean surface: {surface_id}")
                surface_hashes.add(digest)
                surface_dir=out/"surfaces"/split/surface_id
                surface_dir.mkdir(parents=True)
                header = f"height_nm; shape={clean.shape}; x_pitch_nm={cfg['x_pitch_nm']}; y_pitch_nm={cfg['y_pitch_nm']}; no_row_flattening"
                write_csv(surface_dir/"clean.csv",clean,header)
                save_height(surface_dir/"clean.png",clean,float(clean.min()),float(clean.max()))
                (surface_dir/"metadata.json").write_text(json.dumps(shape_info,indent=2))
                variants = 1 if split=="test_zero" else cfg["drifts_per_surface"]
                for k in range(variants):
                    sample_id = f"{surface_id}__d{k:02d}"
                    sample_seed=stable_seed(cfg["seed"],"sample",sample_id)
                    arrays,info=make_sample(clean,cfg,sample_seed,
                         mode="ood" if split=="test_drift_ood" else "id",force_zero=split=="test_zero")
                    sample_dir=out/"samples"/split/sample_id
                    sample_dir.mkdir(parents=True)
                    np.savez_compressed(sample_dir/"sample.npz",**arrays)
                    write_csv(sample_dir/"raw.csv",arrays["raw"],header+"; raw=S(y,x-dx)+noise")
                    drift=np.column_stack([np.arange(cfg["rows"]),arrays["dx"],arrays["dy"],arrays["dz"],arrays["dx"]*cfg["x_pitch_nm"]])
                    write_csv(sample_dir/"drift.csv",drift,"row,dx_px,dy_px,dz_nm,dx_nm; correction samples raw(y,x+dx)")
                    lo,hi=float(min(clean.min(),arrays["raw"].min())),float(max(clean.max(),arrays["raw"].max()))
                    save_height(sample_dir/"raw.png",arrays["raw"],lo,hi)
                    # This clean rendering uses the EXACT same scale as raw.png.
                    save_height(sample_dir/"clean_same_scale.png",clean,lo,hi)
                    Image.fromarray(arrays["valid_mask"].astype(np.uint8)*255).save(sample_dir/"valid_mask.png")
                    comparison(sample_dir/"comparison.png",arrays,f"{split} / {family} / surface {j:04d} / drift {k}")
                    record={"id":sample_id,"split":split,"family":family,"surface_id":surface_id,
                            "surface_sha256":digest,"surface_seed":shape_seed,
                            "npz":(sample_dir/"sample.npz").relative_to(out).as_posix(),
                            "clean_csv":(surface_dir/"clean.csv").relative_to(out).as_posix(),
                            "sample_dir":sample_dir.relative_to(out).as_posix(),**info}
                    records.append(record)
                    (sample_dir/"metadata.json").write_text(json.dumps({**record,"shape":shape_info,"units":{"height":"nm","dx":"pixel"},
                        "dy_dz":"zero by design in experiment 1","preview_scale_nm":[lo,hi]},indent=2))
                    if family not in examples and not info["is_zero"]:
                        examples[family]=arrays
        (out/"manifests"/f"{split}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
        counts[split]=len(records)
        print(f"{split}: {len(records)} samples / {n_surfaces*len(families)} independent surfaces",flush=True)
    overview(out/"previews"/"morphology_overview.png",list(examples.items()))
    build_preview_gallery(out,cfg)
    summary={"counts":counts,"total_samples":sum(counts.values()),"independent_surfaces":len(surface_hashes),
             "phase":"dx only; dy=dz=0; additive height noise; no row flattening",
             "train_families":cfg["train_families"],"heldout_families":cfg["heldout_families"],
             "shape":[cfg["rows"],cfg["cols"]],"x_pitch_nm":cfg["x_pitch_nm"],"y_pitch_nm":cfg["y_pitch_nm"],
             "note":"PNG images are references. Train from float32 NPZ, not color images. Oracle panels use known GT drift, not a trained network."}
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
