"""Meaningful geometry, label, isolation and network-contract checks."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from afm_exp.synthesis import (make_surface,make_sample,warp_numpy,correction_mask,stable_seed,
                               TRAIN_FAMILIES,HELDOUT_FAMILIES)

ROOT=Path(__file__).resolve().parents[1]


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((ROOT/"configs/experiment.json").read_text())

    def test_integer_forward_inverse_and_sign(self):
        clean=np.broadcast_to(np.arange(128,dtype=np.float32),(80,128)).copy()
        dx=np.linspace(-12,12,80).round().astype(np.float32)
        raw=warp_numpy(clean,-dx)
        mask=correction_mask(dx,128)
        np.testing.assert_array_equal(warp_numpy(raw,dx)[mask],clean[mask])
        self.assertGreater(np.mean(np.abs(raw[mask]-clean[mask])),1)

    def test_fractional_inverse_of_ramp(self):
        clean=np.broadcast_to(np.arange(128,dtype=np.float32),(80,128)).copy()
        dx=np.linspace(-11.3,11.3,80).astype(np.float32)
        mask=correction_mask(dx,128)
        np.testing.assert_allclose(warp_numpy(warp_numpy(clean,-dx),dx)[mask],clean[mask],atol=1e-5)

    def test_slow_axis_height_is_preserved(self):
        # A horizontal step must survive a zero-drift scan; no row flattening.
        clean=np.broadcast_to(np.where(np.arange(180)[:,None]<90,0.,20.),(180,384)).astype(np.float32)
        arrays,_=make_sample(clean,self.cfg,42,force_zero=True)
        np.testing.assert_array_equal(arrays["geometry_raw"],clean)
        self.assertEqual(float(np.ptp(arrays["clean"])),20.)

    def test_all_shapes_and_independent_seed_replay(self):
        self.assertFalse(set(TRAIN_FAMILIES)&set(HELDOUT_FAMILIES))
        for name in TRAIN_FAMILIES+HELDOUT_FAMILIES:
            with self.subTest(family=name):
                a,_=make_surface(name,self.cfg,stable_seed("test",name))
                b,_=make_surface(name,self.cfg,stable_seed("test",name))
                np.testing.assert_array_equal(a,b)
                self.assertTrue(np.isfinite(a).all())
                self.assertGreater(float(a.std()),.1)
                arrays,_=make_sample(a,self.cfg,123,mode="ood")
                self.assertLess(abs(arrays["dx"].mean()),1e-4)
                self.assertGreater(arrays["valid_mask"].mean(),.8)


try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"PyTorch is required for network checks")
class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_numpy_torch_coordinate_agreement(self):
        from afm_exp.model import warp_rows
        rng=np.random.default_rng(7)
        image=rng.normal(size=(80,128)).astype(np.float32)
        dx=rng.uniform(-10,10,80).astype(np.float32)
        output=warp_rows(torch.from_numpy(image)[None,None],torch.from_numpy(dx)[None])[0,0].numpy()
        np.testing.assert_allclose(output,warp_numpy(image,dx),atol=4e-5)

    def test_both_encoders_backward_and_checkpoint_roundtrip(self):
        from afm_exp.model import DriftCorrector
        from afm_exp.objectives import training_loss
        from afm_exp.dataset import tensor_sample
        cfg=json.loads((ROOT/"configs/experiment.json").read_text())
        cfg.update(rows=80,cols=128,drift_max_px=12)
        clean,_=make_surface("hole_array",cfg,42)
        arrays,_=make_sample(clean,cfg,84)
        item=tensor_sample(arrays,"hole_array","test")
        batch={k:v[None] if torch.is_tensor(v) else [v] for k,v in item.items()}
        for encoder in ("row","context"):
            with self.subTest(encoder=encoder):
                net=DriftCorrector(channels=8,head_channels=16,search_radius=4,encoder=encoder)
                before={k:v.clone() for k,v in net.state_dict().items()}
                stages=net(batch["raw"])
                self.assertEqual(len(stages),3)
                loss,_=training_loss(stages,batch,{"difference":.5,"image":.2,"gradient":.1})
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                grads=[p.grad for p in net.parameters() if p.grad is not None]
                self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertTrue(any(bool(g.abs().max()>0) for g in grads))
                self.assertTrue(all(torch.equal(before[k],v) for k,v in net.state_dict().items()))
                # Use a nonzero output bias/weight to make roundtrip more than a zero-output check.
                with torch.no_grad():
                    net.heads[-1].out.weight.normal_(0,.01)
                expected=net(batch["raw"])[-1].detach()
                with tempfile.TemporaryDirectory() as folder:
                    path=Path(folder)/"untrained_roundtrip.pt"
                    torch.save({"model":net.state_dict(),"cfg":net.config},path)
                    ck=torch.load(path,weights_only=True)
                    other=DriftCorrector(**ck["cfg"])
                    other.load_state_dict(ck["model"])
                    torch.testing.assert_close(other(batch["raw"])[-1],expected)

    def test_online_sampling_independent_of_worker_count(self):
        from afm_exp.dataset import TrainingDataset
        cfg=json.loads((ROOT/"configs/experiment.json").read_text())
        cfg.update(rows=80,cols=128,drift_max_px=12)
        training=json.loads((ROOT/"configs/train.json").read_text())
        training.update(steps=2,batch_size=2)
        ds=TrainingDataset(cfg,training,ROOT/"data")
        one=list(torch.utils.data.DataLoader(ds,batch_size=2,num_workers=0))
        two=list(torch.utils.data.DataLoader(ds,batch_size=2,num_workers=2))
        for a,b in zip(one,two):
            torch.testing.assert_close(a["raw"],b["raw"],rtol=0,atol=0)
            torch.testing.assert_close(a["dx"],b["dx"],rtol=0,atol=0)
        resumed=TrainingDataset(cfg,training,ROOT/"data",start=2)
        torch.testing.assert_close(resumed[0]["raw"],ds[2]["raw"],rtol=0,atol=0)

    def test_evaluation_and_csv_prediction_entrypoints(self):
        from afm_exp.model import DriftCorrector
        cfg=json.loads((ROOT/"configs/experiment.json").read_text())
        cfg.update(rows=80,cols=128,drift_max_px=12)
        clean,_=make_surface("curved_lines",cfg,99)
        arrays,_=make_sample(clean,cfg,100,force_zero=True)
        net=DriftCorrector(channels=8,head_channels=16,search_radius=4)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/"data/manifests").mkdir(parents=True)
            (root/"data/generation_config.json").write_text(json.dumps(cfg))
            np.savez_compressed(root/"data/sample.npz",**arrays)
            (root/"data/manifests/test_zero.jsonl").write_text(json.dumps(
                {"id":"zero_fixture","family":"curved_lines","npz":"sample.npz"})+"\n")
            checkpoint=root/"untrained.pt"
            torch.save({"model":net.state_dict(),"model_config":net.config,
                        "generation":cfg,"step":0},checkpoint)
            result=subprocess.run([sys.executable,str(ROOT/"evaluate.py"),"--checkpoint",str(checkpoint),
                    "--data",str(root/"data"),"--device","cpu","--splits","test_zero",
                    "--output",str(root/"eval")],capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stderr)
            report=json.loads((root/"eval/test_zero.json").read_text())
            self.assertEqual(report["macro_dx_mae_px"],0.)
            self.assertTrue((root/"eval/previews/zero_fixture.png").exists())
            np.savetxt(root/"raw.csv",arrays["raw"],delimiter=",")
            result=subprocess.run([sys.executable,str(ROOT/"predict_csv.py"),"--checkpoint",str(checkpoint),
                    "--csv",str(root/"raw.csv"),"--device","cpu","--input-unit","nm",
                    "--x-pitch-nm",str(cfg["x_pitch_nm"]),"--y-pitch-nm",str(cfg["y_pitch_nm"]),
                    "--output",str(root/"prediction")],capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stderr)
            corrected=np.loadtxt(root/"prediction/corrected_x_nm.csv",delimiter=",")
            np.testing.assert_allclose(corrected,arrays["raw"],rtol=1e-6,atol=1e-5)


if __name__=="__main__":
    unittest.main(verbosity=2)
