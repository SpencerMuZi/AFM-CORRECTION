"""Training-only randomization; simulate drift AFTER changing the clean surface."""
import numpy as np


def augment_surface(clean, rng):
    # Reflections preserve the anisotropic pixel pitches; do not rotate/rescale pixels.
    z = clean.copy()
    if rng.random() < .5:
        z = z[:, ::-1]
    if rng.random() < .5:
        z = z[::-1]
    scale = max(float(z.std()), 1.)
    u = (z - np.median(z)) / scale
    # Monotonic contrast changes retain feature locations and topology.
    if rng.random() < .5:
        strength = rng.uniform(.2, 1.5)
        u = np.tanh(strength * u) / strength
    z = u * scale * rng.uniform(.4, 2.0) * rng.choice([-1., 1.])
    # Smooth real slow-axis height variation, retained in GT and corrected outputs.
    t = np.linspace(-1, 1, len(z))[:, None]
    z = z + scale * rng.uniform(-.3, .3) * t + rng.uniform(-30, 30)
    return np.ascontiguousarray(z, dtype=np.float32)
