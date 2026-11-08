import copy
from pathlib import Path
import tempfile
import unittest

import torch

from afm_qwen.common import ROOT
from afm_dino.model import DinoCorrector, pixels_from_height, patch_coordinates
from scripts.make_dino_configs import make_config, VARIANTS

torch.set_num_threads(4)


class DinoInputTests(unittest.TestCase):
    def test_float_padding_and_global_offset_invariance(self):
        raw = torch.randn(2, 1, 180, 384)*20
        pixels = pixels_from_height(raw)
        self.assertEqual(pixels.shape, (2, 3, 182, 392))
        self.assertEqual(pixels.dtype, torch.float32)
        torch.testing.assert_close(pixels, pixels_from_height(raw+100), rtol=1e-4, atol=2e-5)
        self.assertGreater(pixels[0, 0].unique().numel(), 256)

    def test_physical_patch_coordinates_include_padding(self):
        coords = patch_coordinates("cpu")
        self.assertEqual(coords.shape, (1, 364, 2))
        self.assertAlmostEqual(float(coords[0, 0, 0]*384+191.5), 2.5, places=4)
        self.assertAlmostEqual(float(coords[0, 0, 1]*384/5.5+89.5), 5.5, places=4)
        self.assertTrue(torch.all(coords[0, :28, 0].diff() > 0))
        self.assertEqual(float(coords[0, 0, 1]), float(coords[0, 27, 1]))

    def test_effective_budget_and_loss_controls_match(self):
        for variant in VARIANTS:
            cfg = make_config(variant, "formal", 7)
            t = cfg["training"]
            self.assertEqual(t["steps"]*t["micro_batch"]*t["accumulation"], 160000)
            self.assertEqual(cfg["loss"], make_config("numeric", "formal", 7)["loss"])
            self.assertEqual(cfg["regularization"], make_config("numeric", "formal", 7)["regularization"])


@unittest.skipUnless((ROOT/"assets/dinov2_small/manifest.json").is_file(), "Run scripts/prepare_dino.py for actual backbone tests")
class ActualDinoTests(unittest.TestCase):
    def test_shared_initialization_and_counterfactual_rng(self):
        torch.manual_seed(17)
        reference = DinoCorrector(make_config("numeric", "pilot", 17)["model"], "cpu")
        expected_rng = torch.get_rng_state()
        numeric = reference.numeric.state_dict()
        decoder = projection = None
        for variant in VARIANTS[1:]:
            torch.manual_seed(17)
            model = DinoCorrector(make_config(variant, "pilot", 17)["model"], "cpu")
            torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
            for key, value in numeric.items():
                torch.testing.assert_close(model.numeric.state_dict()[key], value, rtol=0, atol=0)
            if decoder is None:
                decoder = {k:v.clone() for k,v in model.decoder.state_dict().items()}
                projection = {k:v.clone() for k,v in model.vision_project.state_dict().items()}
            for key, value in decoder.items():
                torch.testing.assert_close(model.decoder.state_dict()[key], value, rtol=0, atol=0)
            for key, value in projection.items():
                torch.testing.assert_close(model.vision_project.state_dict()[key], value, rtol=0, atol=0)

    def test_frozen_features_and_partial_tuning_gradients(self):
        raw = torch.randn(1, 1, 180, 384)
        for variant in ("frozen", "finetune"):
            model = DinoCorrector(make_config(variant, "pilot", 4)["model"], "cpu")
            model.train()
            prediction = model(raw)[-1]
            self.assertEqual(prediction.shape, (1, 180))
            self.assertLess(float(prediction.mean().abs().detach()), 1e-5)
            self.assertEqual(model.last_token_info["patch_tokens"], 364)
            (prediction*torch.linspace(-1, 1, 180)).mean().backward()
            for name, param in model.backbone.named_parameters():
                expected = variant == "finetune" and (name.startswith("encoder.layer.10.") or
                            name.startswith("encoder.layer.11.") or name.startswith("layernorm."))
                self.assertEqual(param.requires_grad, expected, name)
                if expected:
                    self.assertIsNotNone(param.grad, name)
                    self.assertTrue(torch.isfinite(param.grad).all(), name)
                else:
                    self.assertIsNone(param.grad, name)
            self.assertFalse(model.backbone.training)
            self.assertTrue(all(p.grad is not None for p in model.vision_project.parameters()))

    def test_random_backbone_fresh_model_component_reload(self):
        cfg = make_config("random_finetune", "pilot", 13)["model"]
        torch.manual_seed(13)
        model = DinoCorrector(cfg, "cpu")
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(.001)
        raw = torch.randn(1, 1, 180, 384)
        with torch.no_grad():
            before = model(raw)[-1]
        with tempfile.TemporaryDirectory() as folder:
            model.save_components(folder)
            torch.manual_seed(99)
            other = DinoCorrector(cfg, "cpu")
            other.load_components(folder)
            with torch.no_grad():
                after = other(raw)[-1]
            torch.testing.assert_close(before, after, rtol=0, atol=0)
            update = torch.load(Path(folder)/"dino_trainable.pt", weights_only=True)
            self.assertTrue(update)
            self.assertFalse(any(k.startswith("encoder.layer.0.") for k in update))

    def test_same_weight_origin_in_frozen_and_finetune_pairs(self):
        for frozen, tuned in (("frozen", "finetune"), ("random_frozen", "random_finetune")):
            a = DinoCorrector(make_config(frozen, "pilot", 9)["model"], "cpu")
            b = DinoCorrector(make_config(tuned, "pilot", 9)["model"], "cpu")
            for name, param in a.backbone.state_dict().items():
                torch.testing.assert_close(param, b.backbone.state_dict()[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
