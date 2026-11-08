"""Audit every fixed sample, its CSVs/previews, split isolation and forward model."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from afm_exp.synthesis import correction_mask,make_sample,make_surface,warp_numpy

ROOT=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=ROOT/"data")
    ap.add_argument("--output",type=Path,default=ROOT/"reports/data_validation.json")
    args=ap.parse_args()
    cfg=json.loads((args.data/"generation_config.json").read_text())
    summary=json.loads((args.data/"summary.json").read_text())
    surface_splits,surface_checksums,ids={},set(),set()
    checked_images=set()
    counts,statistics={},{}
    replayed=set()
    for split,expected in summary["counts"].items():
        records=[json.loads(l) for l in (args.data/"manifests"/f"{split}.jsonl").read_text().splitlines()]
        assert len(records)==expected,(split,"sample count")
        counts[split]=len(records)
        for record in records:
            assert record["id"] not in ids,"duplicate sample id"
            ids.add(record["id"])
            digest=record["surface_sha256"]
            assert surface_splits.get(digest,split)==split,"clean surface leaked across splits"
            surface_splits[digest]=split
            family=record["family"]
            if split in ("train","val","test_id","test_drift_ood"):
                assert family in cfg["train_families"]
            if split=="test_shape_ood":
                assert family in cfg["heldout_families"] and family not in cfg["train_families"]
            directory=args.data/record["sample_dir"]
            with np.load(args.data/record["npz"],allow_pickle=False) as z:
                a={k:z[k] for k in z.files}
            for key in ("clean","raw","geometry_raw","valid_mask"):
                assert a[key].shape==(cfg["rows"],cfg["cols"]),(record["id"],key)
                assert np.isfinite(a[key]).all()
            assert a["clean"].dtype==np.float32
            assert a["valid_mask"].dtype==bool
            for key in ("dx","dy","dz"):
                assert a[key].shape==(cfg["rows"],) and np.isfinite(a[key]).all()
            assert abs(a["dx"].mean())<1e-4
            assert np.abs(a["dx"]).max()<=cfg["drift_max_px"]+1e-4
            assert np.all(a["dy"]==0) and np.all(a["dz"]==0)
            assert np.array_equal(a["valid_mask"],correction_mask(a["dx"],cfg["cols"]))
            assert a["valid_mask"].mean()>.8
            assert np.array_equal(a["geometry_raw"],warp_numpy(a["clean"],-a["dx"]))
            assert hashlib.sha256(a["clean"].tobytes()).hexdigest()==digest
            observed_noise=a["raw"]-a["geometry_raw"]
            assert np.isclose(observed_noise.std(),record["noise_sigma_nm"],rtol=.03)
            assert np.allclose(np.loadtxt(directory/"raw.csv",delimiter=","),a["raw"],rtol=1e-6,atol=1e-5)
            drift=np.loadtxt(directory/"drift.csv",delimiter=",")
            assert np.array_equal(drift[:,0],np.arange(cfg["rows"]))
            assert np.allclose(drift[:,1],a["dx"],atol=1e-5)
            assert np.allclose(drift[:,4],a["dx"]*cfg["x_pitch_nm"],atol=1e-5)
            assert np.all(drift[:,2:4]==0)
            if digest not in surface_checksums:
                assert hashlib.sha256(a["clean"].tobytes()).hexdigest()==digest
                csv_surface=np.loadtxt(args.data/record["clean_csv"],delimiter=",")
                assert np.allclose(csv_surface,a["clean"],rtol=1e-6,atol=1e-5)
                surface_checksums.add(digest)
            # Re-generate one sample per family and split from declared seeds.
            replay_key=(family,split)
            if replay_key not in replayed:
                clean,_=make_surface(family,cfg,record["surface_seed"])
                replay,_=make_sample(clean,cfg,record["seed"],mode="ood" if split=="test_drift_ood" else "id",force_zero=split=="test_zero")
                assert all(np.array_equal(replay[k],a[k]) for k in replay),"seed replay mismatch"
                replayed.add(replay_key)
            if split=="test_zero":
                assert np.all(a["dx"]==0) and np.array_equal(a["clean"],a["geometry_raw"])
            elif split=="test_drift_ood":
                assert record["drift_kind"] in ("jump","chirp","piecewise")
            images=list(directory.glob("*.png"))+[args.data/record["clean_csv"].replace("clean.csv","clean.png")]
            for path in images:
                if path not in checked_images:
                    with Image.open(path) as im:
                        im.verify()
                    checked_images.add(path)
            key=f"{split}/{family}"
            statistics.setdefault(key,[]).append(record["oracle_geometry_rmse_nm"])
        print(f"validated {split}: {len(records)} samples",flush=True)
    assert len(surface_splits)==summary["independent_surfaces"]
    for path in (args.data/"previews").glob("*.png"):
        with Image.open(path) as im:
            im.verify()
        checked_images.add(path)
    report={"passed":True,"samples_checked":len(ids),"independent_surfaces_checked":len(surface_splits),
            "png_files_verified":len(checked_images),"seed_replays_checked":len(replayed),"counts":counts,
            "checks":["finite float32 heights","CSV/NPZ numerical agreement","forward sign convention",
                      "mean-centered dx","dy/dz exactly zero","valid masks","disjoint source surfaces",
                      "held-out shape families","held-out drift families","zero-drift cases","noise amplitude","PNG decoding","seed replay"],
            "oracle_geometry_rmse_nm_by_group":{k:float(np.mean(v)) for k,v in statistics.items()},
            "interpretation":"Data integrity only; this report does not establish network correction accuracy."}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="oracle_geometry_rmse_nm_by_group"},indent=2))


if __name__=="__main__":
    main()
