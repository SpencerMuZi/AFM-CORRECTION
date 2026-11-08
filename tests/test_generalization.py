import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from afm_exp.dataset import FixedDataset
from afm_exp.model import cost_volume, warp_rows
from afm_qwen.common import ROOT, data_provenance
from afm_generalization.data import GeneralizationDataset, random_texture
from afm_generalization.model import GeometryQwen
from afm_generalization.losses import auxiliary_losses, supervised
from afm_generalization.evaluation import evaluate_loader
from scripts.make_generalization_configs import make_config
from train_generalization import train_dataset

torch.set_num_threads(4)


class GeneralizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generation, _ = data_provenance(ROOT / "data")

    def test_matching_peak_sign(self):
        features = torch.zeros(1, 1, 4, 64)
        for row in range(4):
            features[0, 0, row, 20 + 3*row] = 1
        volume = cost_volume(features, (1,), 8, "row")
        shifts = volume[0, :, :3].argmax(0) - 8
        torch.testing.assert_close(shifts, torch.full_like(shifts, 3))

    def test_numeric_stages_gradients_and_reload(self):
        cfg = make_config("robust", "pilot", 7)
        model = GeometryQwen(cfg["model"], "cpu")
        data = GeneralizationDataset(self.generation, cfg["training"])
        batch = next(iter(DataLoader(data, batch_size=1)))
        estimates = model(batch["raw"])
        self.assertEqual(len(estimates), 3)
        self.assertLess(float(estimates[-1].mean().abs().detach()), 1e-5)
        loss, _ = supervised(estimates, batch, cfg["loss"])
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters() if p.requires_grad))
        with tempfile.TemporaryDirectory() as folder:
            model.save_components(folder)
            other = GeometryQwen(cfg["model"], "cpu")
            other.load_components(folder)
            torch.testing.assert_close(other(batch["raw"])[-1], estimates[-1], rtol=0, atol=0)

    def test_counterfactual_sign_with_independent_ramp_oracle(self):
        class RampOracle(torch.nn.Module):
            def forward(self, raw):
                dx = 192 - raw[:, 0, :, 192]
                return [dx - dx.mean(1, keepdim=True)]

        clean = torch.arange(384).float()[None, None, None].expand(2, 1, 180, -1)
        dx = torch.linspace(-8, 8, 180)[None].repeat(2, 1)
        raw = warp_rows(clean, -dx)
        batch = dict(clean=clean, raw=raw, geometry_raw=raw, dx=dx)
        weights = dict(identity=0., equivariance=0., counterfactual=1.)
        oracle = RampOracle()
        _, loss, _ = next(auxiliary_losses(oracle, oracle(raw)[-1], batch, weights))
        self.assertLess(float(loss), 1e-7)

    def test_frozen_qwen_residual_keeps_geometry_and_has_gradients(self):
        cfg = make_config("frozen", "pilot", 7)["model"]
        backbone = torch.nn.Module()
        backbone.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=16))
        with patch.object(GeometryQwen, "_load_backbone", return_value=(backbone, None)):
            model = GeometryQwen(cfg, "cpu")

        def memory(raw):
            values = torch.arange(16).float().reshape(1, 1, 16).expand(len(raw), 2, 16)
            return model.vision_project(values), torch.zeros(1, 2, 2)

        raw = torch.randn(1, 1, 180, 384)
        geometry = model.numeric(raw)[0][-1]
        with patch.object(model, "vision_memory", side_effect=memory):
            prediction = model(raw)[-1]
            self.assertLessEqual(float((prediction-geometry).abs().max().detach()), 4.00001)
            (prediction * torch.linspace(-1, 1, 180)).mean().backward()
        self.assertTrue(all(p.grad is None for p in model.numeric.parameters()))
        self.assertTrue(all(p.grad is not None for p in model.decoder.parameters()))
        self.assertIsNotNone(model.vision_project.weight.grad)

    def test_counterfactual_penalizes_zero_collapse(self):
        class Zero(torch.nn.Module):
            def forward(self, raw):
                return [raw.new_zeros((len(raw), 180))]

        raw = torch.arange(384).float()[None, None, None].expand(1, 1, 180, -1)
        batch = dict(clean=raw, raw=raw, geometry_raw=raw, dx=torch.zeros(1, 180))
        _, loss, _ = next(auxiliary_losses(Zero(), batch["dx"], batch,
                                           dict(identity=0., equivariance=0., counterfactual=1.)))
        self.assertGreater(float(loss), .05)

    def test_counterfactual_does_not_force_unobservable_flat_rows(self):
        class Zero(torch.nn.Module):
            def forward(self, raw):
                return [raw.new_zeros((len(raw), 180))]

        raw = torch.zeros(1, 1, 180, 384)
        batch = dict(clean=raw, raw=raw, geometry_raw=raw, dx=torch.zeros(1, 180))
        _, loss, _ = next(auxiliary_losses(Zero(), batch["dx"], batch,
                                           dict(identity=0., equivariance=0., counterfactual=1.)))
        self.assertEqual(float(loss), 0.)

    def test_index_seeded_resume(self):
        cfg = make_config("robust", "pilot", 5)
        full = GeneralizationDataset(self.generation, cfg["training"])
        resumed = GeneralizationDataset(self.generation, cfg["training"], start=7)
        for key in ("raw", "clean", "dx", "geometry_raw", "valid_mask"):
            torch.testing.assert_close(full[7][key], resumed[0][key], rtol=0, atol=0)

    def test_inner_holdouts_never_generated(self):
        cfg = make_config("robust", "lomo", 9)
        dataset = train_dataset(self.generation, cfg, ROOT / "data")
        self.assertFalse(set(dataset.generation["train_families"]) &
                         set(cfg["protocol"]["heldout_train_families"]))
        self.assertFalse(set(dataset.generation["train_families"]) &
                         set(self.generation["heldout_families"]))

    def test_continuous_random_texture_finite_and_anisotropic_shape(self):
        z = random_texture(self.generation, np.random.default_rng(0))
        self.assertEqual(z.shape, (180, 384))
        self.assertEqual(z.dtype, np.float32)
        self.assertTrue(np.isfinite(z).all())
        self.assertGreater(z.std(), 1.)

    def test_evaluation_prediction_order_with_identity_and_partial_batch(self):
        class MeanModel(torch.nn.Module):
            def forward(self, raw):
                dx = raw[:, 0].mean(-1)
                return [dx - dx.mean(1, keepdim=True)]

        dataset = [FixedDataset(ROOT / "data", "val")[i] for i in range(3)]
        model = MeanModel()
        predictions = []
        report = evaluate_loader(model, DataLoader(dataset, batch_size=2), torch.device("cpu"),
                                 include_identity=True, predictions=predictions)
        self.assertEqual(len(predictions), 3)
        for item, prediction, sample in zip(dataset, predictions, report["samples"]):
            expected = model(item["raw"][None])[-1][0].numpy()
            np.testing.assert_array_equal(prediction, expected)
            self.assertAlmostEqual(sample["predicted_mean_abs_dx_px"], float(np.abs(expected).mean()), places=4)


if __name__ == "__main__":
    unittest.main()
