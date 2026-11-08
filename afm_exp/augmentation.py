"""Training-only randomization; simulate drift AFTER changing the clean surface."""
import numpy as np


def random_surface(cfg, rng):
    """Random fields/soft level sets in physical coordinates, before scan simulation.

    Inspired by SynthMorph's random-shape training, not an implementation of
    SynthMorph. No named held-out shape generator or fixed surface is accessed.
    """
    shape = (cfg["rows"], cfg["cols"])
    fy = np.fft.fftfreq(shape[0], d=cfg["y_pitch_nm"])[:, None]
    fx = np.fft.rfftfreq(shape[1], d=cfg["x_pitch_nm"])[None, :]
    z = np.zeros(shape)
    for _ in range(int(rng.integers(2, 5))):
        length = np.exp(rng.uniform(np.log(8.), np.log(100.)))
        angle = rng.uniform(-np.pi, np.pi)
        anisotropy = np.exp(rng.uniform(np.log(.4), np.log(2.5)))
        u = fx*np.cos(angle) + fy*np.sin(angle)
        v = -fx*np.sin(angle) + fy*np.cos(angle)
        filt = np.exp(-2*np.pi**2*length**2*(u*u + (anisotropy*v)**2))
        spectrum = np.fft.rfft2(rng.normal(size=shape))*filt
        spectrum[0, 0] = 0
        field = np.fft.irfft2(spectrum, s=shape)
        field /= max(float(field.std()), 1e-8)
        if rng.random() < .7:
            # Soft plateaus add edges/topology beyond a Gaussian rough surface.
            threshold = rng.uniform(-1., 1.)
            field = np.tanh((field-threshold)/rng.uniform(.08, .8))
        z += rng.uniform(.3, 1.)*field
    z -= z.mean()
    z *= rng.uniform(4., 25.)/max(float(z.std()), 1e-8)
    return np.ascontiguousarray(z, dtype=np.float32)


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
