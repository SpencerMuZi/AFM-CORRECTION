import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .synthesis import make_surface,make_sample,stable_seed
from .augmentation import augment_surface,random_surface


def read_manifest(root,split):
    path=Path(root)/"manifests"/f"{split}.jsonl"
    records=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records:
        raise ValueError(f"Empty manifest: {path}")
    return records


def tensor_sample(arrays,family,sample_id):
    return {"clean":torch.from_numpy(arrays["clean"].copy()).float().unsqueeze(0),
            "raw":torch.from_numpy(arrays["raw"].copy()).float().unsqueeze(0),
            "geometry_raw":torch.from_numpy(arrays["geometry_raw"].copy()).float().unsqueeze(0),
            "dx":torch.from_numpy(arrays["dx"].copy()).float(),
            "valid_mask":torch.from_numpy(arrays["valid_mask"].copy()).bool().unsqueeze(0),
            "family":family,"sample_id":sample_id}


class FixedDataset(Dataset):
    def __init__(self,root,split,families=None):
        self.root=Path(root)
        self.records=read_manifest(root,split)
        if families is not None:
            self.records=[r for r in self.records if r["family"] in families]
        if not self.records:
            raise ValueError("No samples after family filtering")

    def __len__(self):
        return len(self.records)

    def __getitem__(self,index):
        r=self.records[index]
        with np.load(self.root/r["npz"],allow_pickle=False) as z:
            item=tensor_sample(z,r["family"],r["id"])
        if "drift_kind" in r:item["drift_kind"]=r["drift_kind"]
        return item


class TrainingDataset(Dataset):
    """Index-based randomness gives stable samples across worker counts/resume.

    Online surfaces use a separate seed namespace from all fixed splits.
    Disk mode repeatedly samples the fixed train split, without any eval data.
    """
    def __init__(self,cfg,train_cfg,root,start=0):
        self.cfg,self.train_cfg,self.start=cfg,train_cfg,start
        self.length=train_cfg["steps"]*train_cfg["batch_size"]-start
        self.fixed=FixedDataset(root,"train",cfg["train_families"]) if train_cfg["source"]=="disk" else None
        self.augmentation=train_cfg.get("augmentation",{})
        for key,default in (("zero_probability",.35),("small_drift_probability",.35),
                            ("random_surface_probability",0.)):
            value=self.augmentation.get(key,default)
            if not 0<=value<=1:
                raise ValueError(f"augmentation.{key} must be in [0, 1]")
        if self.fixed is not None and self.augmentation.get("enabled",False):
            raise ValueError("Surface augmentation requires source=online")
        if self.length<0:
            raise ValueError("Resume step exceeds requested training steps")

    def __len__(self):
        return self.length

    def __getitem__(self,index):
        index+=self.start
        seed=stable_seed(self.train_cfg["seed"],"online-train-v1",index)
        rng=np.random.default_rng(seed)
        if self.fixed is not None:
            return self.fixed[int(rng.integers(len(self.fixed)))]
        family=str(rng.choice(self.cfg["train_families"]))
        clean,_=make_surface(family,self.cfg,stable_seed(seed,"surface"))
        scan_cfg=self.cfg
        if self.augmentation.get("enabled",False):
            # Independent namespace leaves family selection/base surfaces paired across ablations.
            aug_rng=np.random.default_rng(stable_seed(seed,"augmentation-v1"))
            # Keep legacy augmentation RNG consumption unchanged when new options
            # are absent. Shape randomization uses its own independent namespace.
            shape_rng=np.random.default_rng(stable_seed(seed,"random-surface-v3"))
            if shape_rng.random()<self.augmentation.get("random_surface_probability",0.):
                clean=random_surface(self.cfg,shape_rng)
            if self.augmentation.get("surface_transforms",True):
                clean=augment_surface(clean,aug_rng)
            scan_cfg={**self.cfg,"zero_probability_train":self.augmentation.get("zero_probability",.35)}
        arrays,_=make_sample(clean,scan_cfg,stable_seed(seed,"scan"))
        if self.augmentation.get("enabled",False) and np.any(arrays["dx"]):
            # Fill the old amplitude gap (0, 3 px) without introducing held-out drift kinds.
            # A separate namespace pairs small-drift draws when surface transforms
            # are toggled, while absent options preserve the completed v2 runs.
            drift_rng=(np.random.default_rng(stable_seed(seed,"small-drift-v3"))
                       if "small_drift_probability" in self.augmentation else aug_rng)
            factor=(float(drift_rng.uniform(.05,1.))
                    if drift_rng.random()<self.augmentation.get("small_drift_probability",.35) else 1.)
            if factor!=1.:
                from .synthesis import warp_numpy,correction_mask
                noise=arrays["raw"]-arrays["geometry_raw"]
                arrays["dx"]=arrays["dx"]*factor
                arrays["geometry_raw"]=warp_numpy(clean,-arrays["dx"])
                arrays["raw"]=arrays["geometry_raw"]+noise
                arrays["valid_mask"]=correction_mask(arrays["dx"],clean.shape[1])
        return tensor_sample(arrays,family,f"online_{index:010d}")
