"""No optimizer steps: verify new geometry, regularizers and checkpoint contracts."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch.utils.data import DataLoader

from afm_exp.dataset import TrainingDataset
from afm_exp.model import DriftCorrector,cost_volume
from afm_exp.objectives import identity_input,regularization_loss,evaluate_loader,training_loss
from afm_exp.synthesis import warp_numpy,correction_mask
from summarize_ablations import summarize
import run_ablations

ROOT=Path(__file__).resolve().parents[1]


class GeneralizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def dataset(self,variant="combined",start=0):
        cfg=json.loads((ROOT/"configs/experiment.json").read_text())
        cfg.update(rows=80,cols=128,drift_max_px=12)
        train=json.loads((ROOT/"configs/generalization"/f"{variant}.json").read_text())
        train.update(steps=2,batch_size=2)
        return TrainingDataset(cfg,train,ROOT/"data",start=start)

    def test_augmented_forward_labels_and_resume_are_consistent(self):
        ds=self.dataset()
        item=ds[2]
        clean=item["clean"][0].numpy()
        dx=item["dx"].numpy()
        np.testing.assert_allclose(item["geometry_raw"][0],warp_numpy(clean,-dx),atol=1e-5)
        np.testing.assert_array_equal(item["valid_mask"][0],correction_mask(dx,128))
        resumed=self.dataset(start=2)
        torch.testing.assert_close(item["raw"],resumed[0]["raw"],atol=0,rtol=0)
        self.assertNotIn(item["family"],("rings","polygon_mesa","mixed"))
        # Changing worker count must not change augmentation or its labels.
        a=list(DataLoader(ds,batch_size=2,num_workers=0))
        b=list(DataLoader(ds,batch_size=2,num_workers=2))
        for x,y in zip(a,b):
            torch.testing.assert_close(x["raw"],y["raw"],atol=0,rtol=0)

    def test_ncc_peak_sign_and_contrast_invariance(self):
        features=torch.zeros(1,1,4,64)
        features[0,0,:2,25]=1
        features[0,0,2:,28]=1
        volume=cost_volume(features,(2,),6,"row")
        self.assertEqual(int(volume[0,:,1].argmax())-6,3)
        transformed=-3.7*features+8.
        torch.testing.assert_close(volume,cost_volume(transformed,(2,),6,"row"),atol=2e-6,rtol=2e-6)

    def test_hybrid_backward_roundtrip_and_no_height_repainting(self):
        batch=next(iter(DataLoader(self.dataset(),batch_size=2)))
        net=DriftCorrector(channels=8,head_channels=16,search_radius=4,matching="hybrid")
        # Exercise gradients through the second/third-stage geometric matching branch.
        with torch.no_grad():
            for head in net.heads:
                head.out.weight.normal_(0,.01)
        stages=net(batch["raw"])
        primary,_=training_loss(stages,batch,{"difference":.5,"image":.2,"gradient":.1})
        auxiliary,parts=regularization_loss(net,stages,batch,{"identity":1.,"equivariance":.2})
        (primary+auxiliary).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))
        self.assertGreater(float(net.encoder[0].weight.grad.abs().sum()),0)
        self.assertEqual(stages[-1].shape,batch["dx"].shape)
        clone=DriftCorrector(**net.config)
        clone.load_state_dict(net.state_dict())
        torch.testing.assert_close(stages[-1],clone(batch["raw"])[-1])
        expected=batch["clean"]+batch["raw"]-batch["geometry_raw"]
        torch.testing.assert_close(identity_input(batch),expected)
        self.assertTrue(all(np.isfinite(v) for v in parts.values()))
        # A real slow-axis step remains present in the zero-drift identity view.
        step=torch.zeros(1,1,80,128)
        step[:,:,40:]=20.
        torch.testing.assert_close(identity_input({"clean":step,"raw":step,"geometry_raw":step}),step)

    def test_legacy_state_dict_and_config_remain_compatible(self):
        config={"channels":8,"head_channels":16,"search_radius":4,"encoder":"context"}
        net=DriftCorrector(**config)
        self.assertEqual(net.config,config)
        clone=DriftCorrector(**config)
        clone.load_state_dict(net.state_dict(),strict=True)
        raw=torch.randn(1,1,80,128)
        torch.testing.assert_close(net(raw)[-1],clone(raw)[-1])

    def test_identity_validation_uses_val_clean_not_test_data(self):
        batch=next(iter(DataLoader(self.dataset(),batch_size=2)))

        class ZeroModel(torch.nn.Module):
            def forward(self,x):
                return [torch.zeros(x.shape[0],x.shape[2],device=x.device)]*3

        report=evaluate_loader(ZeroModel(),[batch],"cpu",include_identity=True)
        self.assertEqual(report["identity_macro_dx_mae_px"],0.)
        self.assertEqual(len(report["samples"]),2)

    def test_all_ablation_configs_backward_without_optimizer_updates(self):
        batch=next(iter(DataLoader(self.dataset(),batch_size=2)))
        for variant in ("baseline","aug","matching","regularized","combined"):
            with self.subTest(variant=variant):
                cfg=json.loads((ROOT/"configs/generalization"/f"{variant}.json").read_text())
                cfg["model"].update(channels=8,head_channels=16,search_radius=4)
                model=DriftCorrector(**cfg["model"])
                before={k:v.clone() for k,v in model.state_dict().items()}
                stages=model(batch["raw"])
                loss,_=training_loss(stages,batch,cfg["loss"])
                extra,_=regularization_loss(model,stages,batch,cfg.get("regularization",{}))
                (loss+extra).backward()
                self.assertTrue(torch.isfinite(loss+extra))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                self.assertTrue(all(torch.equal(before[k],v) for k,v in model.state_dict().items()))

    def test_launcher_dry_run_has_no_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/"not_created"
            result=subprocess.run([sys.executable,str(ROOT/"run_ablations.py"),"--dry-run","--output",str(output)],
                                  capture_output=True,text=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(len(result.stdout.strip().splitlines()),5)
            self.assertFalse(output.exists())

    def fake_launcher(self,failed_run=None,jobs_per_gpu=1,seeds=None):
        """Simulate process exits to verify orchestration; no training command is executed."""
        calls=[]
        running_gpus={}
        running_positions=set()
        positions_by_run={}
        maximum=0
        testcase=self

        class FakeProcess:
            def __init__(self,command,env,stdout,start_new_session):
                nonlocal maximum
                self.gpu=env["CUDA_VISIBLE_DEVICES"]
                running_gpus[self.gpu]=running_gpus.get(self.gpu,0)+1
                testcase.assertLessEqual(running_gpus[self.gpu],jobs_per_gpu)
                maximum=max(maximum,sum(running_gpus.values()))
                self.stage="train" if command[2].endswith("train.py") else "evaluate"
                path=Path(command[command.index("--output")+1])
                self.name=path.name if self.stage=="train" else path.parent.name
                if self.stage=="train":
                    positions_by_run[self.name]=int(command[command.index("--progress-position")+1])
                self.position=positions_by_run[self.name]
                testcase.assertNotIn(self.position,running_positions)
                running_positions.add(self.position)
                calls.append((self.name,self.stage,self.gpu))
                self.completed=False
                self.code=3 if self.stage=="train" and self.name==failed_run else 0
                if self.stage=="evaluate":
                    path.mkdir(parents=True)
                    (path/"all_metrics.json").write_text(json.dumps({"step":20000,"splits":{}}))

            def poll(self):
                if not self.completed:
                    running_gpus[self.gpu]-=1
                    running_positions.remove(self.position)
                    self.completed=True
                return self.code

        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/"jobs"
            argv=["run_ablations.py","--output",str(output),"--gpus","0","1",
                  "--jobs-per-gpu",str(jobs_per_gpu)]
            if seeds:
                argv.extend(["--seeds",*[str(seed) for seed in seeds]])
            with mock.patch.object(sys,"argv",argv),mock.patch.object(run_ablations.subprocess,"Popen",FakeProcess), \
                 mock.patch.object(run_ablations.time,"sleep"),mock.patch("builtins.print"):
                if failed_run:
                    with self.assertRaises(SystemExit) as error:
                        run_ablations.main()
                    self.assertEqual(error.exception.code,1)
                else:
                    run_ablations.main()
            failures=json.loads((output/"failures.json").read_text())
        return calls,maximum,failures

    def test_parallel_launcher_queues_and_evaluates_on_same_gpu(self):
        calls,maximum,failures=self.fake_launcher()
        self.assertEqual(maximum,2)
        self.assertFalse(failures)
        for variant in run_ablations.VARIANTS:
            name=f"{variant}_seed20261104"
            stages=[(stage,gpu) for run,stage,gpu in calls if run==name]
            self.assertEqual([stage for stage,gpu in stages],["train","evaluate"])
            self.assertEqual(stages[0][1],stages[1][1])

    def test_failed_training_is_not_evaluated_and_other_jobs_continue(self):
        failed="aug_seed20261104"
        calls,maximum,failures=self.fake_launcher(failed)
        self.assertEqual(len([r for r,s,g in calls if s=="train"]),5)
        self.assertNotIn((failed,"evaluate"),[(r,s) for r,s,g in calls])
        self.assertEqual(failures,[{"run":failed,"stage":"train","exit_code":3}])

    def test_three_tasks_per_gpu_use_six_distinct_progress_slots_and_queue(self):
        calls,maximum,failures=self.fake_launcher(jobs_per_gpu=3,seeds=[20261104,20261105])
        self.assertEqual(maximum,6)
        self.assertFalse(failures)
        self.assertEqual(len([r for r,s,g in calls if s=="train"]),10)
        self.assertEqual(len([r for r,s,g in calls if s=="evaluate"]),10)
        for name in {r for r,s,g in calls}:
            stages=[(stage,gpu) for run,stage,gpu in calls if run==name]
            self.assertEqual([stage for stage,gpu in stages],["train","evaluate"])
            self.assertEqual(stages[0][1],stages[1][1])

    def test_invalid_gpu_concurrency_is_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/"not_created"
            result=subprocess.run([sys.executable,str(ROOT/"run_ablations.py"),"--jobs-per-gpu","0",
                                   "--output",str(output)],capture_output=True,text=True,timeout=20)
            self.assertNotEqual(result.returncode,0)
            self.assertIn("--jobs-per-gpu must be >= 1",result.stderr)
            self.assertFalse(output.exists())

    def resume_fixture(self,root):
        run=root/"matching_seed20261104"
        run.mkdir()
        config={"steps":20000,"seed":20261104}
        (run/"training_config.json").write_text(json.dumps(config))
        return {"name":run.name,"run":run,"evaluation":run/"evaluation","config":config}

    def test_checkpointless_resume_preserves_files_and_restarts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            job=self.resume_fixture(root)
            (job["run"]/"train_log.csv").write_text("step,loss\n250,1.0\n")
            plan=run_ablations.resume_plan(job,True)
            self.assertTrue(plan["restart"])
            with mock.patch("builtins.print"):
                run_ablations.prepare_resume(job,plan,root)
            self.assertFalse(job["run"].exists())
            self.assertIsNone(job["resume_checkpoint"])
            archive=list((root/"_interrupted").iterdir())
            self.assertEqual(len(archive),1)
            self.assertEqual((archive[0]/"train_log.csv").read_text(),"step,loss\n250,1.0\n")

    def test_resume_prefers_last_checkpoint_and_falls_back_to_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            job=self.resume_fixture(Path(tmp))
            # Sentinel bytes, not actual network weights.
            (job["run"]/"best.pt").write_bytes(b"best-fixture")
            plan=run_ablations.resume_plan(job,True)
            self.assertEqual(plan["checkpoint"].name,"best.pt")
            self.assertFalse(plan["restart"])
            (job["run"]/"last.pt").write_bytes(b"last-fixture")
            plan=run_ablations.resume_plan(job,True)
            self.assertEqual(plan["checkpoint"].name,"last.pt")

    def test_config_mismatch_remains_an_error_without_mutating_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            job=self.resume_fixture(root)
            job["config"]={**job["config"],"steps":10000}
            with self.assertRaisesRegex(ValueError,"Resume config differs"):
                run_ablations.resume_plan(job,True)
            self.assertTrue(job["run"].exists())
            self.assertFalse((root/"_interrupted").exists())

    def test_partial_evaluation_is_archived_without_moving_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            job=self.resume_fixture(root)
            (job["run"]/"last.pt").write_bytes(b"checkpoint-fixture")
            job["evaluation"].mkdir()
            (job["evaluation"]/"test_id.json").write_text("{}")
            plan=run_ablations.resume_plan(job,True)
            self.assertTrue(plan["archive_evaluation"])
            with mock.patch("builtins.print"):
                run_ablations.prepare_resume(job,plan,root)
            self.assertFalse(job["evaluation"].exists())
            self.assertEqual((job["run"]/"last.pt").read_bytes(),b"checkpoint-fixture")
            self.assertEqual(len(list((root/"_interrupted").glob("*/test_id.json"))),1)

    def test_completed_evaluation_does_not_restart_even_without_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            job=self.resume_fixture(root)
            job["evaluation"].mkdir()
            (job["evaluation"]/"all_metrics.json").write_text("{}")
            plan=run_ablations.resume_plan(job,True)
            self.assertFalse(plan["restart"])
            run_ablations.prepare_resume(job,plan,root)
            self.assertTrue((job["evaluation"]/"all_metrics.json").exists())
            self.assertFalse((root/"_interrupted").exists())

    def test_result_comparison_reports_zero_drift_harm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            target=root/"fixture/evaluation"
            target.mkdir(parents=True)
            # Copy existing metrics only; no model inference or training.
            baseline=ROOT/"runs/eval_context_multishape/all_metrics.json"
            if not baseline.exists():
                self.skipTest("Original run metrics absent")
            (target/"all_metrics.json").write_bytes(baseline.read_bytes())
            rows=summarize(root)
            zero=next(r for r in rows if r["split"]=="test_zero")
            self.assertLess(zero["image_rmse_improvement_pct"],0.)
            self.assertTrue((root/"comparison_by_family.csv").is_file())


if __name__=="__main__":
    unittest.main(verbosity=2)
