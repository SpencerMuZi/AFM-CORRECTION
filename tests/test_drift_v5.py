"""Check new matching paths, legacy equivalence, guards, and the 36-job schedule."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch.utils.data import DataLoader

from afm_exp.factory import build_model,native_module
from afm_exp.model import DriftCorrector,overlap_cost_volume
from afm_exp.models_v5 import GatedV5,EvidenceGate
from afm_exp.dataset import TrainingDataset
from afm_exp.objectives import training_loss,regularization_loss
from afm_exp.selection import validation_score
from afm_exp.synthesis import make_surface,make_sample
from prepare_drift_probes import prepare
from prepare_drift_v5 import VARIANTS,SEEDS

ROOT=Path(__file__).resolve().parents[1]


class DriftV5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_static_and_fixed_gate_preserve_v4_computation(self):
        torch.manual_seed(9)
        old=DriftCorrector(channels=8,head_channels=16,matching='gated',correlation_normalization='row')
        with torch.no_grad():
            for head in old.heads:head.out.weight.normal_(0,.02)
        x=torch.randn(2,1,80,128)
        for mode in ('static','fixed','dynamic'):
            new=GatedV5(channels=8,head_channels=16,gate_mode=mode)
            missing=new.load_state_dict(old.state_dict(),strict=False)
            self.assertTrue(all(k.startswith('evidence_gates.') for k in missing.missing_keys))
            for a,b in zip(old(x),new(x)):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
            if mode=='fixed':self.assertTrue(all(not g.requires_grad for g in new.fixed_gates))

    def test_evidence_gate_changes_by_sample_and_row_and_has_gradients(self):
        gate=EvidenceGate(3,4)
        with torch.no_grad():gate.net[-1].weight.normal_(0,.05)
        left=torch.randn(2,27,80,requires_grad=True);right=torch.randn_like(left,requires_grad=True)
        result=gate(left,right,torch.full((3,),-2.1972246))
        self.assertEqual(result.shape,left.shape)
        self.assertTrue(bool(((result>0)&(result<1)).all()))
        self.assertGreater(float(result.detach().std(2).mean()),1e-4)
        self.assertGreater(float((result[0]-result[1]).detach().abs().mean()),1e-4)
        result.square().mean().backward()
        self.assertTrue(torch.isfinite(left.grad).all())
        self.assertGreater(float(gate.net[-1].weight.grad.abs().sum()),0)

    def test_overlap_is_used_in_both_learned_and_fixed_branches(self):
        net=GatedV5(channels=8,head_channels=16,correlation_normalization='overlap')
        with patch('afm_exp.models_v5.overlap_cost_volume',wraps=overlap_cost_volume) as matching:
            net(torch.randn(1,1,80,128))
            self.assertEqual(matching.call_count,6)

    def test_dual_scale_updates_are_original_pixels(self):
        class Head(torch.nn.Module):
            def __init__(self,enabled):super().__init__();self.enabled=enabled
            def forward(self,x):return self.enabled*torch.linspace(-.5,.5,x.shape[-1])[None].expand(len(x),-1)
        net=GatedV5(channels=8,head_channels=16,cost_scales=(1,2))
        net.heads=torch.nn.ModuleList([Head(1),Head(0),Head(0)])
        for out in net(torch.randn(2,1,80,128)):
            torch.testing.assert_close(out,torch.linspace(-.5,.5,80)[None].expand(2,-1),rtol=0,atol=1e-6)

    def test_native_checkpoint_adaptation_and_config_roundtrip(self):
        original=torch.load(ROOT/'DriftNet/out/driftnet_x.pt',map_location='cpu',weights_only=False)
        net=build_model({'architecture':'driftnet'})
        net.native.load_state_dict(original['model'],strict=True)
        x=torch.randn(1,1,80,128)
        torch.testing.assert_close(net(x)[-1],net.native(native_module().prep(x[:,0]))[0][-1])
        clone=build_model(net.config);clone.load_state_dict(net.state_dict(),strict=True)
        torch.testing.assert_close(clone(x)[-1],net(x)[-1])

    def test_twelve_paths_backward_and_serialization(self):
        generation=json.loads((ROOT/'configs/experiment.json').read_text());generation.update(rows=80,cols=128,drift_max_px=12)
        cfg=json.loads((ROOT/'configs/drift_v5/gated_control.json').read_text());cfg.update(steps=2,batch_size=2)
        batch=next(iter(DataLoader(TrainingDataset(generation,cfg,ROOT/'data'),batch_size=2)))
        for name in VARIANTS:
            with self.subTest(name=name):
                cfg=json.loads((ROOT/f'configs/drift_v5/{name}.json').read_text())
                model_cfg=dict(cfg['model'])
                if model_cfg.get('architecture')=='driftnet':model_cfg['ch']=8
                else:model_cfg.update(channels=8,head_channels=16)
                net=build_model(model_cfg)
                with torch.no_grad():
                    for key,p in net.named_parameters():
                        if key.endswith('out.weight'):p.normal_(0,.01)
                loss,_=training_loss(net(batch['raw']),batch,cfg['loss'])
                if cfg.get('regularization'):
                    auxiliary,_=regularization_loss(net,net(batch['raw']),batch,cfg['regularization']);loss+=auxiliary
                loss.backward();self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))
                clone=build_model(net.config);clone.load_state_dict(net.state_dict(),strict=True)
                net.eval();clone.eval();torch.testing.assert_close(net(batch['raw'])[-1],clone(batch['raw'])[-1])

    def test_guard_failures_cannot_be_offset_by_better_probe(self):
        selection={'identity_weight':.1,'drift_probe':{'weight':.5},'guards':{'id_mae_max':2.,'identity_mae_max':.5}}
        report=lambda id_error,probe:{'macro_dx_mae_px':id_error,'identity_macro_dx_mae_px':.3,
                                     'samples':[{'image_rmse_nm':1.}],
                                     'drift_probe':{'macro_dx_mae_px':probe,'samples':[{'image_rmse_nm':1.}]}}
        feasible=report(1.99,1000.);bad=report(2.01,.0001)
        self.assertLess(validation_score(feasible,selection),validation_score(bad,selection))
        self.assertTrue(feasible['guard_feasible']);self.assertFalse(bad['guard_feasible'])
        self.assertGreaterEqual(bad['selection_score'],1)
        with self.assertRaises(ValueError):validation_score(report(1.,1.),{**selection,'guards':{'unknown':1.}})

    def test_dry_run_has_36_unique_jobs_and_does_not_launch(self):
        result=subprocess.run(['bash',str(ROOT/'run_drift_v5.sh'),'dry-run'],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        jobs=[json.loads(r) for r in result.stdout.splitlines()]
        self.assertEqual(len(jobs),36);self.assertEqual(len({r['run'] for r in jobs}),36)
        for r in jobs:
            self.assertEqual(r['max_concurrent_jobs'],6);self.assertEqual(r['steps'],20000)
            self.assertEqual(len(r['evaluation_families']),8)
            self.assertEqual(r['evaluation_splits'],['test_id','test_drift_ood','test_zero'])
            self.assertEqual(len(r['selection']['guards']),5)

    def test_six_slot_smoke_refuses_busy_gpus_before_creating_output(self):
        import check_gpu_load
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'should_not_exist'
            argv=['check_gpu_load.py','--require-idle','--protocol','joint','--config-dir',str(ROOT/'configs/drift_v5'),
                  '--variants','driftnet_matched','--output',str(output)]
            busy=[{'gpu':str(i),'used_mib':7000,'utilization_pct':100} for i in (0,1)]
            with patch.object(sys,'argv',argv),patch.object(check_gpu_load,'gpu_snapshot',return_value=busy):
                with self.assertRaisesRegex(RuntimeError,'GPUs are busy'):check_gpu_load.main()
            self.assertFalse(output.exists())

    def test_shared_gpu_admission_uses_free_memory_instead_of_utilization(self):
        from check_gpu_load import check_gpu_admission
        busy=[{'gpu':str(i),'total_mib':24564,'used_mib':6000,'utilization_pct':100} for i in (0,1)]
        check_gpu_admission(busy,['0','1'],min_free_mib=16384)
        busy[0]['used_mib']=12000
        with self.assertRaisesRegex(RuntimeError,'Insufficient memory headroom'):
            check_gpu_admission(busy,['0','1'],min_free_mib=16384)
        with self.assertRaises(ValueError):check_gpu_admission(busy,['0','1'],min_free_mib=-1)

    def test_multi_seed_summary_uses_pairing_and_marks_incomplete(self):
        from summarize_drift_v5 import summarize
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,factor in [('driftnet_matched',2.),('gated_control',1.),('gated_joint',.8)]:
                for seed in SEEDS:
                    path=root/f'{name}_seed{seed}'/'evaluation';path.mkdir(parents=True)
                    report={'step':10,'guard_feasible':True,'splits':{s:{'macro_dx_mae_px':factor,
                        'samples':[{'image_rmse_nm':factor,'no_correction_image_rmse_nm':4.}]}
                        for s in ('test_id','test_drift_ood','test_zero')}}
                    (path/'all_metrics.json').write_text(json.dumps(report))
            with patch('summarize_drift_v5.summarize_runs'):
                r=summarize(root,SEEDS)
            candidate=next(v for v in r['comparisons'] if v['variant']=='gated_joint' and v['baseline']=='gated_control')
            self.assertTrue(candidate['meets_joint_target']);self.assertEqual(candidate['paired_seeds'],3)
            (root/f'gated_joint_seed{SEEDS[-1]}'/'evaluation/all_metrics.json').unlink()
            with patch('summarize_drift_v5.summarize_runs'):r=summarize(root,SEEDS)
            candidate=next(v for v in r['comparisons'] if v['variant']=='gated_joint' and v['baseline']=='gated_control')
            self.assertFalse(candidate['complete']);self.assertFalse(candidate['meets_joint_target'])


if __name__=='__main__':unittest.main(verbosity=2)
