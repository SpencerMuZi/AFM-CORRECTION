"""Verify matching geometry, drift validation isolation and all v4 gradients."""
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

from afm_exp.dataset import TrainingDataset,FixedDataset
from afm_exp.model import DriftCorrector,overlap_cost_volume,AffineResidualHead
from afm_exp.objectives import training_loss
from afm_exp.selection import validation_score,configure_holdout
from afm_exp.synthesis import warp_numpy,correction_mask
from prepare_drift_probes import prepare,verify_probe,KINDS

ROOT=Path(__file__).resolve().parents[1]


class DriftV4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_overlap_ncc_matches_direct_overlap_and_shift_sign(self):
        torch.manual_seed(41)
        x=torch.randn(2,3,8,40,requires_grad=True)
        result=overlap_cost_volume(x,(2,),4)
        ref=[]
        for shift in range(-4,5):
            lo=max(0,-shift);hi=min(40,40-shift)
            a=x[:,:,:-2,lo:hi];b=x[:,:,2:,lo+shift:hi+shift]
            a=a-a.mean(3,keepdim=True);b=b-b.mean(3,keepdim=True)
            ref.append((a*b).sum((1,3))/(a.square().sum((1,3))*b.square().sum((1,3))).sqrt())
        torch.testing.assert_close(result[:,:,1:-1],torch.stack(ref,1),atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(result,overlap_cost_volume(-3*x+17,(2,),4),atol=3e-6,rtol=3e-6)
        result.square().mean().backward();self.assertTrue(torch.isfinite(x.grad).all())
        constant=overlap_cost_volume(torch.ones(1,3,8,40),(2,),4)
        self.assertEqual(float(constant.abs().max()),0.)
        peak=torch.zeros(1,1,4,64);peak[0,0,:2,25]=1;peak[0,0,2:,28]=1
        self.assertEqual(int(overlap_cost_volume(peak,(2,),6)[0,:,1].argmax())-6,3)

    def test_affine_residual_decomposition(self):
        head=AffineResidualHead(10,16)
        with torch.no_grad():
            head.local.out.weight.normal_(0,.05);head.affine[-1].bias.fill_(3.2)
        y=head(torch.randn(2,10,80))
        t=torch.linspace(-.5,.5,80)[None,:]
        torch.testing.assert_close(y.mean(1),torch.zeros(2),atol=1e-6,rtol=0)
        torch.testing.assert_close((y*t).sum(1)/t.square().sum(),torch.full((2,),3.2),atol=2e-6,rtol=0)
        y.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None))

    def test_pyramid_updates_remain_in_original_pixel_units(self):
        class LinearHead(torch.nn.Module):
            def __init__(self,enabled):super().__init__();self.enabled=enabled
            def forward(self,x):return self.enabled*torch.linspace(-.5,.5,x.shape[2])[None,:].expand(x.shape[0],-1)
        net=DriftCorrector(channels=8,head_channels=16,feature_scales=(4,2,1))
        net.heads=torch.nn.ModuleList([LinearHead(1),LinearHead(0),LinearHead(0)])
        result=net(torch.randn(2,1,80,128))
        expected=4*torch.linspace(-.5,.5,80)[None,:].expand(2,-1)
        for stage in result:torch.testing.assert_close(stage,expected,atol=1e-6,rtol=0)

    def test_all_twelve_configs_backward_and_roundtrip(self):
        generation=json.loads((ROOT/'configs/experiment.json').read_text());generation.update(rows=80,cols=128,drift_max_px=12)
        paths=sorted((ROOT/'configs/drift_v4').glob('*.json'));self.assertEqual(len(paths),12)
        cfg=json.loads(paths[0].read_text());cfg.update(steps=2,batch_size=2)
        batch=next(iter(DataLoader(TrainingDataset(generation,cfg,ROOT/'data'),batch_size=2)))
        for path in paths:
            with self.subTest(variant=path.stem):
                cfg=json.loads(path.read_text());cfg['model'].update(channels=8,head_channels=16)
                net=DriftCorrector(**cfg['model'])
                with torch.no_grad():
                    for head in net.heads:
                        if isinstance(head,AffineResidualHead):
                            head.local.out.weight.normal_(0,.01);head.affine[-1].weight.normal_(0,.01)
                        else:head.out.weight.normal_(0,.01)
                loss,_=training_loss(net(batch['raw']),batch,cfg['loss']);loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))
                self.assertGreater(float(net.encoder[0].weight.grad.abs().sum()),0.)
                if path.stem=='gated_hybrid':
                    self.assertTrue(all(g.grad is not None and torch.isfinite(g.grad).all() for g in net.fixed_gates))
                clone=DriftCorrector(**net.config);clone.load_state_dict(net.state_dict(),strict=True)
                net.eval();clone.eval();torch.testing.assert_close(net(batch['raw'])[-1],clone(batch['raw'])[-1])

    def test_probe_generation_uses_only_val_surfaces_and_detects_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';output=root/'probe';(data/'manifests').mkdir(parents=True)
            cfg=json.loads((ROOT/'configs/experiment.json').read_text());cfg.update(rows=80,cols=128,drift_max_px=12)
            (data/'generation_config.json').write_text(json.dumps(cfg))
            clean=np.random.default_rng(8).normal(size=(80,128)).astype(np.float32)
            np.savez(data/'surface.npz',clean=clean)
            records=[{'id':'val_fixture','surface_id':'val_surface_fixture','family':'fractal','npz':'surface.npz'}]
            (data/'manifests/val.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            spec=prepare(data,output);self.assertEqual(spec['samples'],3)
            self.assertEqual(spec['surfaces'],1);self.assertEqual(set(spec['kinds']),set(KINDS))
            _,first=verify_probe(output,data);self.assertEqual(prepare(data,output),spec)
            ds=FixedDataset(output,'val_drift_probe')
            for item in ds:
                dx=item['dx'].numpy();self.assertLessEqual(float(abs(dx).max()),12.0001)
                self.assertAlmostEqual(float(dx.mean()),0,places=5)
                np.testing.assert_allclose(item['geometry_raw'][0],warp_numpy(clean,-dx),atol=1e-6)
                np.testing.assert_array_equal(item['valid_mask'][0],correction_mask(dx,128))
            path=next((output/'samples').glob('*.npz'));path.write_bytes(b'corrupt fixture')
            with self.assertRaises(ValueError):verify_probe(output,data)

    def test_drift_selection_and_protocol_controls(self):
        report={'macro_dx_mae_px':2.,'identity_macro_dx_mae_px':1.,'drift_probe':{'macro_dx_mae_px':6.}}
        selection={'identity_weight':.1,'drift_probe':{'root':'fixture','weight':.5}}
        self.assertAlmostEqual(validation_score(report,selection),4.1)
        generation=json.loads((ROOT/'configs/experiment.json').read_text())
        self.assertEqual(configure_holdout(generation,selection)['train_families'],generation['train_families'])
        with self.assertRaises(ValueError):configure_holdout(generation,{**selection,'holdout_families':['fractal']})
        for path in (ROOT/'configs/drift_v4').glob('*.json'):
            cfg=json.loads(path.read_text())
            self.assertNotIn('augmentation',cfg);self.assertNotIn('regularization',cfg)
            self.assertEqual(cfg['source'],'online');self.assertEqual(cfg['steps'],20000)

    def test_shell_dry_run_has_twelve_six_slot_jobs_and_seen_shape_tests(self):
        result=subprocess.run(['bash',str(ROOT/'run_drift_v4.sh'),'dry-run'],capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stderr)
        jobs=[json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(jobs),12)
        for job in jobs:
            self.assertEqual(job['max_concurrent_jobs'],6)
            self.assertEqual(job['evaluation_splits'],['test_id','test_drift_ood','test_zero'])
            self.assertEqual(len(job['evaluation_families']),8)
            self.assertNotIn('holdout_families',job['selection'])


if __name__=='__main__':unittest.main(verbosity=2)
