"""Geometry, checkpoint, validation-isolation checks; no optimizer updates."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from afm_exp.augmentation import random_surface
from afm_exp.dataset import TrainingDataset
from afm_exp.model import DriftCorrector,FeatureStyleMix
from afm_exp.objectives import training_loss
from afm_exp.selection import configure_holdout,validation_score
from afm_exp.synthesis import warp_numpy,correction_mask
from summarize_development import summarize

ROOT=Path(__file__).resolve().parents[1]


def numpy_raw_batch(items):
    # NumPy IPC exercises worker determinism even in sandboxes denying the Unix
    # sockets required by PyTorch shared-storage tensor IPC.
    return np.stack([item["raw"].numpy() for item in items])


class GeneralizationV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def dataset(self,name,start=0,augmentation=None):
        generation=json.loads((ROOT/"configs/experiment.json").read_text())
        generation.update(rows=80,cols=128,drift_max_px=12.)
        config=json.loads((ROOT/"configs/generalization_v3"/f"{name}.json").read_text())
        config.update(steps=3,batch_size=2)
        if augmentation is not None:
            config["augmentation"]=augmentation
        return TrainingDataset(generation,config,ROOT/"data",start=start)

    def test_controls_preserve_scan_labels_and_pair_small_drift(self):
        baseline=self.dataset("baseline")
        explicit=self.dataset("surface_only",augmentation={"enabled":True,"surface_transforms":False,
                                                            "zero_probability":.15,"small_drift_probability":0.})
        for i in range(6):
            for key in ("raw","clean","dx","valid_mask"):
                torch.testing.assert_close(baseline[i][key],explicit[i][key],rtol=0,atol=0)
            # The surface-only toggle must not change the known displacement.
            torch.testing.assert_close(self.dataset("small_only")[i]["dx"],
                                       self.dataset("balanced")[i]["dx"],rtol=0,atol=0)

    def test_random_shapes_have_consistent_geometry_resume_and_workers(self):
        ds=self.dataset("random50",augmentation={"enabled":True,"surface_transforms":True,
                                                "random_surface_probability":1.,"zero_probability":.15,
                                                "small_drift_probability":.35})
        a=ds[2]
        dx=a["dx"].numpy()
        np.testing.assert_allclose(a["geometry_raw"][0],warp_numpy(a["clean"][0].numpy(),-dx),atol=1e-5)
        np.testing.assert_array_equal(a["valid_mask"][0],correction_mask(dx,128))
        resumed=TrainingDataset(ds.cfg,ds.train_cfg,ROOT/"data",start=2)
        torch.testing.assert_close(a["raw"],resumed[0]["raw"],rtol=0,atol=0)
        for x,y in zip(DataLoader(ds,batch_size=2,num_workers=0,collate_fn=numpy_raw_batch),
                       DataLoader(ds,batch_size=2,num_workers=2,collate_fn=numpy_raw_batch,timeout=15)):
            np.testing.assert_array_equal(x,y)
        z=random_surface(ds.cfg,np.random.default_rng(10))
        self.assertEqual(z.dtype,np.float32)
        self.assertTrue(np.isfinite(z).all())
        self.assertGreater(z.std(),1.)

    def test_mixstyle_preserves_spatial_normalized_patterns_and_eval(self):
        torch.manual_seed(11)
        mix=FeatureStyleMix(p=1.)
        x=(torch.randn(4,8,20,30)*10+torch.arange(4)[:,None,None,None]*30).requires_grad_()
        y=mix(x)
        normalize=lambda t:(t-t.mean((2,3),keepdim=True))/(t.var((2,3),keepdim=True,unbiased=False)+1e-6).sqrt()
        torch.testing.assert_close(normalize(x),normalize(y),atol=3e-6,rtol=3e-6)
        self.assertGreater(float((x-y).abs().max().detach()),.01)
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        mix.eval()
        self.assertIs(mix(x),x)
        half=(torch.randn(4,8,20,30)*2000).half()
        mix.train()
        self.assertTrue(torch.isfinite(mix(half)).all())

    def test_all_configs_backward_and_model_config_roundtrip(self):
        batch=next(iter(DataLoader(self.dataset("balanced"),batch_size=2)))
        for path in sorted((ROOT/"configs/generalization_v3").glob("*.json")):
            with self.subTest(variant=path.stem):
                cfg=json.loads(path.read_text())
                cfg["model"].update(channels=8,head_channels=16,search_radius=4)
                net=DriftCorrector(**cfg["model"])
                with torch.no_grad():
                    for head in net.heads:
                        head.out.weight.normal_(0,.01)
                estimates=net(batch["raw"])
                loss,_=training_loss(estimates,batch,cfg["loss"])
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))
                self.assertGreater(float(net.encoder[0].weight.grad.abs().sum()),0.)
                clone=DriftCorrector(**net.config)
                clone.load_state_dict(net.state_dict(),strict=True)
                net.eval()
                clone.eval()
                torch.testing.assert_close(net(batch["raw"])[-1],clone(batch["raw"])[-1])

    def test_source_holdout_and_selection_use_only_validation_families(self):
        gen=json.loads((ROOT/"configs/experiment.json").read_text())
        selection={"holdout_families":["steps_mesa","curved_lines"],"holdout_weight":.5,"identity_weight":.5}
        filtered=configure_holdout(gen,selection)
        self.assertEqual(len(filtered["train_families"]),6)
        self.assertEqual(len(gen["train_families"]),8)
        self.assertFalse(set(selection["holdout_families"])&set(filtered["train_families"]))
        train=json.loads((ROOT/"configs/generalization_v3/balanced.json").read_text())
        train.update(steps=2,batch_size=2)
        filtered.update(rows=80,cols=128,drift_max_px=12.)
        ds=TrainingDataset(filtered,train,ROOT/"data")
        self.assertTrue(all(ds[i]["family"] in filtered["train_families"] for i in range(len(ds))))
        report={"macro_dx_mae_px":4.,"identity_macro_dx_mae_px":2.,"by_family":{
            f:{"dx_mae_px":10. if f in selection["holdout_families"] else 2.} for f in gen["train_families"]}}
        self.assertEqual(validation_score(report,selection),7.)
        self.assertEqual(validation_score(copy.deepcopy(report),{"identity_weight":.5}),5.)
        with self.assertRaises(ValueError):
            configure_holdout(gen,{"holdout_families":["polygon_mesa"]})

    def test_v3_dry_run_schedules_twelve_jobs_with_val_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/"absent"
            result=subprocess.run([sys.executable,str(ROOT/"run_ablations.py"),"--config-dir",
                str(ROOT/"configs/generalization_v3"),"--gpus","0","1","--jobs-per-gpu","3",
                "--holdout-families","steps_mesa","curved_lines","--evaluation-splits","val",
                "--dry-run","--output",str(output)],capture_output=True,text=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stderr)
            jobs=[json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(len(jobs),12)
            self.assertTrue(all(j["max_concurrent_jobs"]==6 and j["evaluation_splits"]==["val"] for j in jobs))
            self.assertFalse(output.exists())

    def test_development_summary_uses_one_score_selected_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            run=root/"candidate_seed1"
            run.mkdir()
            (run/"training_config.json").write_text(json.dumps({"steps":20000}))
            for step,score,mae in ((500,3.,1.),(1000,2.,1.5)):
                report={"selection_score":score,"macro_dx_mae_px":mae,
                        "identity_macro_dx_mae_px":.1,"by_family":{"example":{"dx_mae_px":mae}}}
                (run/f"validation_step_{step:06d}.json").write_text(json.dumps(report))
            # No evaluation or test files exist: summary needs validation only.
            row=summarize(root)[0]
            self.assertEqual(row["best_step"],1000)
            self.assertEqual(row["source_macro_dx_mae_px"],1.5)
            self.assertEqual(row["last_validation_step"],1000)
            self.assertEqual(row["target_steps"],20000)
            self.assertTrue((root/"development_comparison.csv").is_file())


if __name__=="__main__":
    unittest.main(verbosity=2)
