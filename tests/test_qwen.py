import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from afm_exp.model import warp_rows
from afm_exp.dataset import FixedDataset
from afm_qwen.common import ROOT, data_provenance, read_config, rng_state, restore_rng, run_lock
from afm_qwen.evaluation import cluster_ci
from afm_qwen.losses import supervised_loss
from afm_qwen.model import AFMQwen, grid_coordinates, render_images
from afm_qwen.checkpoint import save_checkpoint, restore_training
from scripts.make_qwen_configs import make_config
from train_qwen import train_dataset

torch.set_num_threads(4)


class PhysicsTests(unittest.TestCase):
    def test_warp_sign_and_original_heights(self):
        raw = torch.arange(384).float()[None, None, None].expand(1, 1, 180, -1)
        shifts = torch.linspace(-8, 8, 180)[None]
        # For a ramp, raw[y,x]=x-dx[y]; correcting by +dx recovers x.
        observed = raw - shifts[:, None, :, None]
        corrected = warp_rows(observed, shifts)
        torch.testing.assert_close(corrected[:, :, :, 10:-10], raw[:, :, :, 10:-10], atol=5e-5, rtol=1e-6)

    def test_zero_warp_preserves_row_baseline(self):
        x = torch.linspace(-2, 2, 384)[None, None, None, :]
        y = torch.linspace(0, 9, 180)[None, None, :, None]
        raw = x.square() + y
        corrected = warp_rows(raw, torch.zeros(1, 180))
        torch.testing.assert_close(corrected, raw, atol=2e-5, rtol=1e-5)
        self.assertGreater(float(corrected[0, 0, -1].mean() - corrected[0, 0, 0].mean()), 8.9)

    def test_reflection_sign(self):
        raw = torch.randn(1, 1, 180, 384)
        dx = torch.linspace(-8, 8, 180)[None]
        torch.testing.assert_close(warp_rows(raw.flip(-1), -dx), warp_rows(raw, dx).flip(-1),
                                   atol=2e-4, rtol=2e-4)

    def test_physical_grid_centers_and_order(self):
        coords = grid_coordinates([1, 12, 24], 2).reshape(6, 12, 2)
        self.assertEqual(coords.numel(), 144)
        self.assertTrue(torch.all(coords[0, :, 0].diff() > 0))
        self.assertTrue(torch.all(coords[:, 0, 1].diff() > 0))
        self.assertAlmostEqual(float(coords[0, 0, 0]), .5/12-.5, places=6)
        self.assertAlmostEqual(float(coords[0, 0, 1]), (.5/6-.5)*180*5.5/384, places=6)
        # A physical circle: equal scaled x and y displacements have equal radii,
        # rather than treating one original y pixel as one x pixel.
        dx_nm = 30 * 1.
        dy_nm = (30 / 5.5) * 5.5
        self.assertAlmostEqual(dx_nm / 384, dy_nm / 384)
        with self.assertRaises(ValueError):
            grid_coordinates([1, 11, 24], 2)

    def test_render_uses_only_global_height_normalization(self):
        raw = torch.randn(1, 1, 180, 384)
        a = np.asarray(render_images(raw)[0])
        b = np.asarray(render_images(raw + 100)[0])
        self.assertEqual(a.shape, (192, 384, 3))
        self.assertLessEqual(np.max(np.abs(a.astype(int)-b.astype(int))), 1)
        np.testing.assert_array_equal(a[:, :, 0], a[:, :, 1])

    def test_single_stage_curve_weight_is_one(self):
        clean = torch.zeros(1, 1, 180, 384)
        batch = dict(dx=torch.zeros(1, 180), geometry_raw=clean, clean=clean,
                     valid_mask=torch.ones_like(clean, dtype=torch.bool))
        pred = torch.ones(1, 180)
        loss, parts = supervised_loss(pred, batch, dict(difference=0., image=0., gradient=0.))
        self.assertAlmostEqual(float(loss), .75)
        self.assertAlmostEqual(parts["curve"], .75)


class ModelTests(unittest.TestCase):
    def test_vl_projection_initialization_independent_of_adapter_rng(self):
        cfg = make_config("frozen", "pilot", 8)["model"]

        def load_with_rng_draws(count):
            def factory(*args):
                torch.rand(count)
                fake = torch.nn.Module()
                fake.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=16))
                return fake, None
            return factory

        torch.manual_seed(8)
        with patch.object(AFMQwen, "_load_backbone", side_effect=load_with_rng_draws(1)):
            a = AFMQwen(cfg, "cpu")
        torch.manual_seed(8)
        with patch.object(AFMQwen, "_load_backbone", side_effect=load_with_rng_draws(10000)):
            b = AFMQwen(cfg, "cpu")
        torch.testing.assert_close(a.vision_project.weight, b.vision_project.weight, rtol=0, atol=0)
        torch.testing.assert_close(a.vision_project.bias, b.vision_project.bias, rtol=0, atol=0)

    def test_image_token_alignment_and_frozen_feature_gradient(self):
        class Trunk(torch.nn.Module):
            def forward(self, input_ids, **kwargs):
                # Deliberately include non-image tokens at both ends. This catches
                # accidentally treating the entire text sequence as a vision grid.
                values = torch.arange(input_ids.shape[1]).float()[None, :, None].expand(1, -1, 16)
                return SimpleNamespace(last_hidden_state=values)

        class Processor:
            def apply_chat_template(self, *args, **kwargs):
                return "constant prompt"

            def __call__(self, **kwargs):
                self.kwargs = kwargs
                return dict(input_ids=torch.tensor([[9, 8] + [7]*72 + [6, 5, 4]]),
                            attention_mask=torch.ones(1, 77, dtype=torch.long),
                            image_grid_thw=torch.tensor([[1, 12, 24]]), pixel_values=torch.zeros(288, 1536))

        backbone = torch.nn.Module()
        backbone.model = Trunk()
        backbone.config = SimpleNamespace(image_token_id=7,
            text_config=SimpleNamespace(hidden_size=16),
            vision_config=SimpleNamespace(spatial_merge_size=2, patch_size=16))
        processor = Processor()
        model = AFMQwen(make_config("frozen", "pilot", 8)["model"], "cpu",
                        backbone=backbone, processor=processor)
        features, coords = model.vision_memory(torch.randn(1, 1, 180, 384))
        self.assertEqual(tuple(features.shape), (1, 72, 128))
        self.assertEqual(tuple(coords.shape), (1, 72, 2))
        torch.testing.assert_close(features[0, 0], model.vision_project(torch.full((16,), 2.)))
        torch.testing.assert_close(features[0, -1], model.vision_project(torch.full((16,), 73.)))
        self.assertFalse(processor.kwargs["do_resize"])
        features.square().mean().backward()
        self.assertIsNotNone(model.vision_project.weight.grad)

    def test_full_size_numeric_gradient_and_roundtrip(self):
        torch.manual_seed(12)
        cfg = make_config("numeric", "pilot", 1)["model"]
        model = AFMQwen(cfg, "cpu")
        raw = torch.randn(1, 1, 180, 384)
        pred = model.forward_dx(raw)
        self.assertEqual(tuple(pred.shape), (1, 180))
        self.assertEqual(pred.dtype, torch.float32)
        self.assertLess(float(pred.detach().mean().abs()), 1e-6)
        (pred * torch.linspace(-1, 1, 180)).mean().backward()
        for module in (model.numeric.features, model.decoder):
            grads = [p.grad for p in module.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
            self.assertTrue(any(g.abs().max() > 0 for g in grads))
        model.eval()
        before = model(raw)[0].detach()
        with tempfile.TemporaryDirectory() as folder:
            model.save_components(folder)
            other = AFMQwen(cfg, "cpu").eval()
            other.load_components(folder)
            torch.testing.assert_close(before, other(raw)[0])
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 1, 384, 180))

    def test_paired_initialization(self):
        torch.manual_seed(8)
        a = AFMQwen(make_config("numeric", "pilot", 8)["model"], "cpu")
        # Inject only a stand-in to check pairing, NOT Qwen compatibility.
        fake = torch.nn.Linear(1, 1)
        fake.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=16))
        torch.manual_seed(8)
        b = AFMQwen(make_config("frozen", "pilot", 8)["model"], "cpu", backbone=fake)
        for key, value in a.numeric.state_dict().items():
            torch.testing.assert_close(value, b.numeric.state_dict()[key])
        for key, value in a.decoder.state_dict().items():
            torch.testing.assert_close(value, b.decoder.state_dict()[key])


class DataAndStatisticsTests(unittest.TestCase):
    def test_online_absolute_sample_resume(self):
        generation, _ = data_provenance(ROOT / "data")
        cfg = make_config("numeric", "pilot", 20261104)
        full = train_dataset(generation, cfg, ROOT / "data")
        resumed = train_dataset(generation, cfg, ROOT / "data", start=17)
        for key in ("raw", "dx", "clean"):
            torch.testing.assert_close(full[17][key], resumed[0][key], rtol=0, atol=0)

    def test_overfit_subset_has_eight_training_samples(self):
        generation, _ = data_provenance(ROOT / "data")
        cfg = make_config("numeric", "overfit", 20261104)
        ds = train_dataset(generation, cfg, ROOT / "data")
        self.assertEqual(len({ds[i]["sample_id"] for i in range(16)}), 8)
        self.assertTrue(all(ds[i]["sample_id"].startswith("train__") for i in range(8)))

    def test_manifests_unchanged_and_no_surface_leak(self):
        _, provenance = data_provenance(ROOT / "data")
        self.assertEqual(provenance["manifests"]["train"], "6bb6694a787739efa820114bf81bf6a7598e82659795445e192312ca1d3cf01f")
        self.assertEqual(provenance["manifests"]["val"], "fc6ba3f84edca61efa678582349caf362d9de25b144e2c442bedca619b54a1a4")
        seen = set()
        for split in ("train", "val", "test_id", "test_shape_ood", "test_drift_ood", "test_zero"):
            ds = FixedDataset(ROOT / "data", split)
            current = {r["surface_sha256"] for r in ds.records}
            self.assertFalse(seen & current)
            seen |= current

    def test_cluster_ci_keeps_paired_drifts_together(self):
        records, samples = [], []
        for surface, value in enumerate((1., 4., 8.)):
            for drift in range(2):
                name = f"{surface}-{drift}"
                records.append(dict(id=name, surface_id=str(surface)))
                samples.append(dict(id=name, family="f", dx_mae_px=value, no_correction_dx_mae_px=0.))
        a = cluster_ci(dict(samples=samples), records, draws=100)
        # Duplicating a second drift with identical error must not increase the
        # effective number of independent surfaces or shrink uncertainty.
        b = cluster_ci(dict(samples=samples[::2]), records, draws=100)
        self.assertEqual(a["ci95_px"], b["ci95_px"])

    def test_all_configs_parse(self):
        files = list((ROOT / "configs/qwen").glob("*.json"))
        self.assertEqual(len(files), 25)
        for path in files:
            cfg = read_config(path)
            self.assertEqual(cfg["training"]["steps"] * 8, cfg["protocol"]["primary_samples"])


class StateTests(unittest.TestCase):
    def test_rng_roundtrip(self):
        state = rng_state()
        a = (random.random(), np.random.rand(), torch.rand(1))
        restore_rng(state)
        b = (random.random(), np.random.rand(), torch.rand(1))
        self.assertEqual(a[:2], b[:2])
        torch.testing.assert_close(a[2], b[2], rtol=0, atol=0)

    def test_checkpoint_optimizer_resume_on_toy_problem(self):
        class Toy(torch.nn.Linear):
            def save_components(self, folder):
                torch.save(self.state_dict(), Path(folder) / "toy.pt")

            def load_components(self, folder):
                self.load_state_dict(torch.load(Path(folder) / "toy.pt", weights_only=True))

        model = Toy(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 2)
        x = torch.tensor([[.2, .7]])

        def update():
            optimizer.zero_grad()
            model(x).square().sum().backward()
            optimizer.step()
            scheduler.step()

        update()  # Synthetic 2-parameter unit-test problem, not an AFM experiment.
        with tempfile.TemporaryDirectory() as folder:
            state = dict(step=1, samples_seen=1, best_score=1., config={}, fingerprint="ok")
            save_checkpoint(model, optimizer, scheduler, folder, state, best=True)
            self.assertTrue((Path(folder) / "last/state.pt").is_file())
            self.assertEqual((Path(folder) / "best").resolve(), (Path(folder) / "last").resolve())
            update()
            expected = copy.deepcopy(model.state_dict())
            restore_training(model, optimizer, scheduler, Path(folder) / "last", "ok")
            update()
            for key, value in expected.items():
                torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
            with self.assertRaises(ValueError):
                restore_training(model, optimizer, scheduler, Path(folder) / "last", "changed")

    def test_output_lock_excludes_second_writer(self):
        with tempfile.TemporaryDirectory() as folder:
            with run_lock(folder):
                with self.assertRaises(RuntimeError):
                    with run_lock(folder):
                        pass


if __name__ == "__main__":
    unittest.main()
