"""Training-only surface randomization, before scan simulation, with new seeds."""
import numpy as np
from torch.utils.data import Dataset

from afm_exp.augmentation import augment_surface
from afm_exp.dataset import tensor_sample
from afm_exp.synthesis import make_surface, make_sample, stable_seed, warp_numpy, correction_mask


def random_texture(cfg, rng):
    """Continuous anisotropic random fields in physical nm, not held-out templates."""
    shape = (cfg["rows"], cfg["cols"])
    fx = np.fft.rfftfreq(shape[1], d=cfg["x_pitch_nm"])[None, :]
    fy = np.fft.fftfreq(shape[0], d=cfg["y_pitch_nm"])[:, None]
    theta = rng.uniform(-np.pi, np.pi)
    u = fx * np.cos(theta) + fy * np.sin(theta)
    v = -fx * np.sin(theta) + fy * np.cos(theta)
    spectrum = np.exp(-.5 * ((u * rng.uniform(3, 28))**2 + (v * rng.uniform(5, 65))**2))
    field = np.fft.irfft2(np.fft.rfft2(rng.normal(size=shape)) * spectrum, s=shape)
    field = (field - field.mean()) / max(field.std(), 1e-6)
    if rng.random() < .5:
        field = np.tanh(rng.uniform(.5, 2.) * field)
    return np.asarray(field * rng.uniform(4, 25), dtype=np.float32)


class GeneralizationDataset(Dataset):
    def __init__(self, generation, training, start=0):
        self.generation, self.training, self.start = generation, training, start
        self.length = training["steps"] * training["micro_batch"] * training["accumulation"] - start
        if self.length < 0:
            raise ValueError("Resume past training budget")

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        index += self.start
        seed = stable_seed(self.training["seed"], "geometry-generalization-v1", index)
        rng = np.random.default_rng(seed)
        family = str(rng.choice(self.generation["train_families"]))
        clean, _ = make_surface(family, self.generation, stable_seed(seed, "surface"))
        cfg = self.generation.copy()
        aug = self.training["augmentation"]
        aug_rng = np.random.default_rng(stable_seed(seed, "augmentation"))
        if aug["enabled"]:
            clean = augment_surface(clean, aug_rng)
            if aug_rng.random() < aug["texture_probability"]:
                clean = clean + aug_rng.uniform(.15, .7) * random_texture(cfg, aug_rng)
            # Natural smooth x bending belongs to CLEAN, not the drift label.
            # This explicitly counters the shortcut "curved feature means drift".
            if aug_rng.random() < aug["natural_bend_probability"]:
                t = np.linspace(-1, 1, len(clean))
                bend = aug_rng.uniform(-10, 10) * np.sin(aug_rng.uniform(.3, 1.2) * np.pi * t
                                                        + aug_rng.uniform(0, 2*np.pi))
                clean = warp_numpy(clean, bend)
        # Keep the same zero-drift rate as controls; do not win by adding zeros.
        arrays, _ = make_sample(clean, cfg, stable_seed(seed, "scan"))
        if aug["enabled"] and np.any(arrays["dx"]) and aug_rng.random() < .35:
            noise = arrays["raw"] - arrays["geometry_raw"]
            arrays["dx"] = arrays["dx"] * aug_rng.uniform(.05, 1.)
            arrays["geometry_raw"] = warp_numpy(clean, -arrays["dx"])
            arrays["raw"] = arrays["geometry_raw"] + noise
            arrays["valid_mask"] = correction_mask(arrays["dx"], clean.shape[1])
        return tensor_sample(arrays, family, f"generalization_{index:010d}")
