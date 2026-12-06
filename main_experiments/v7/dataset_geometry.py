"""Physical-coordinate surface and scan simulation for the v7 dataset."""

import numpy as np
from scipy.ndimage import map_coordinates

from dataset.generate_dataset import coverage, smooth_wander


def surface_parameters(kind, ranges, rng):
    values = {
        key: float(rng.uniform(*bounds))
        for key, bounds in ranges.items()
        if key not in {"name", "reference"}
    }
    if kind in {"A", "B"}:
        pitch = values["fov_nm"] / values["periods_across"]
        values["column_pitch_nm"] = pitch
        values["row_pitch_nm"] = pitch
    values["phase_nm"] = (
        rng.random(2) * [values["column_pitch_nm"], values["row_pitch_nm"]]
    ).tolist()
    values["variation_phase"] = rng.uniform(0, 2 * np.pi, 4).tolist()
    return values


def feature_variation(column, row, phase):
    return (
        0.6 * np.sin(1.67 * column + 2.21 * row + phase[0])
        + 0.4 * np.sin(2.63 * column - 0.81 * row + phase[1])
    )


def render_surface(kind, p, x, y):
    """Evaluate the same continuous surface at any world coordinates."""
    px, py = p["column_pitch_nm"], p["row_pitch_nm"]
    u, v = x + p["phase_nm"][0], y + p["phase_nm"][1]
    phase = p["variation_phase"]
    edge = p["edge_nm"]
    column = np.floor(u / px + 0.5)

    if kind == "A":
        row = np.floor(v / py + 0.5)
        variation = feature_variation(column, row, phase)
        cx = column * px + 0.025 * px * variation
        cy = row * py + 0.025 * py * feature_variation(row, column, phase)
        radius = 0.5 * px * p["diameter_fraction"] * (1 + 0.07 * variation)
        radius_mask = coverage(np.hypot(u - cx, v - cy) - radius, edge)
        height = p["height_nm"] * (1 + 0.12 * variation) * radius_mask
    elif kind == "B":
        variation = feature_variation(column, 0, phase)
        bend = p["line_roughness_nm"] * (
            0.65 * np.sin(v / (0.60 * py) + 0.64 * column + phase[0])
            + 0.35 * np.sin(v / (0.19 * py) + 1.31 * column + phase[1])
        )
        center = column * px + bend + 0.020 * px * variation
        half_width = 0.5 * px * p["width_fraction"] * (1 + 0.08 * variation)
        depth = p["height_nm"] * (1 + 0.08 * variation)
        depth = depth * (1 + 0.035 * np.sin(v / (1.8 * py) + phase[2]))
        height = -depth * coverage(np.abs(u - center) - half_width, edge)
    else:
        depression = np.zeros_like(u)
        for neighbor in (-1, 0, 1):
            col = column + neighbor
            stagger = np.remainder(col, 2) * 0.5
            row = np.floor(v / py - stagger + 0.5)
            variation = feature_variation(col, row, phase)
            cx = col * px + 0.025 * px * variation
            cy = (row + stagger) * py + 0.025 * py * feature_variation(row, col, phase)
            radius = 0.5 * p["diameter_nm"] * (1 + 0.055 * variation)
            hole = coverage(np.hypot(u - cx, v - cy) - radius, edge)
            depression = np.maximum(depression, (1 + 0.07 * variation) * hole)
        height = -p["depth_nm"] * depression

    amplitude = p["texture_amplitude_nm"]
    roughness = amplitude * (
        0.55 * np.sin((2.2 * x + 1.35 * y) / px + phase[0])
        + 0.28 * np.sin((6.9 * x - 4.3 * y) / px + phase[2])
        + 0.17 * np.sin((-12.2 * x + 8.6 * y) / px + phase[3])
    )
    return np.asarray(height + roughness, dtype=np.float32)


def local_to_world(angle):
    if angle == 0:
        return np.eye(2, dtype=np.float32)
    if angle == 90:
        return np.array([[0, -1], [1, 0]], dtype=np.float32)
    theta = np.deg2rad(angle)
    cosine, sine = np.cos(theta), np.sin(theta)
    return np.array([[cosine, -sine], [sine, cosine]], dtype=np.float32)


def sample_surface(kind, params, axes, x, y):
    return render_surface(
        kind, params, axes[0, 0] * x + axes[0, 1] * y,
        axes[1, 0] * x + axes[1, 1] * y,
    )


def smooth_drift(rng, rows, amplitude_nm):
    time = np.linspace(0, 1, rows)
    settling = -np.expm1(-time / rng.uniform(0.04, 0.23))
    curve = (
        rng.uniform(-1, 1) * (time - 0.5)
        + rng.uniform(-0.55, 0.55) * settling
        + rng.uniform(0.2, 0.65) * smooth_wander(rng, rows)
    )
    curve -= curve.mean()
    return np.asarray(curve * (amplitude_nm / np.max(np.abs(curve))), dtype=np.float32)


def drift_labels(cfg, rng_x, rng_y, rows, y_pitch):
    band = rng_x.choice(len(cfg["x_amplitude_bands_nm"]), p=cfg["x_band_probabilities"])
    dx = smooth_drift(rng_x, rows, rng_x.uniform(*cfg["x_amplitude_bands_nm"][band]))
    dy = smooth_drift(rng_y, rows, rng_y.uniform(*cfg["y_amplitude_nm"]))
    max_gradient = float(np.max(np.abs(np.diff(dy))) / y_pitch)
    if max_gradient > cfg["max_y_gradient"]:
        dy *= cfg["max_y_gradient"] / max_gradient
    return dx, dy


def inverse_scan(dx, dy, shape, pitch):
    """Return raw (row, column) coordinates for each clean pixel."""
    rows, cols = shape
    px, py = pitch
    row_index = np.arange(rows, dtype=np.float64)
    observed_y = row_index - np.asarray(dy, dtype=np.float64) / py
    if np.any(np.diff(observed_y) <= 0):
        raise ValueError("Slow-axis observation coordinates must be increasing")
    source_row = np.interp(row_index, observed_y, row_index)
    source_dx = np.interp(source_row, row_index, dx) / px
    source_col = np.arange(cols, dtype=np.float64)[None, :] + source_dx[:, None]
    row_valid = (row_index >= observed_y[0]) & (row_index <= observed_y[-1])
    mask = row_valid[:, None] & (source_col >= 0) & (source_col <= cols - 1)
    coords = np.stack((np.broadcast_to(source_row[:, None], shape), source_col))
    return coords, mask


def oracle_error(raw_geometry, clean, coords, mask):
    corrected = map_coordinates(raw_geometry, coords, order=1, mode="nearest")
    difference = corrected[mask] - clean[mask]
    return float(np.sqrt(np.mean(difference ** 2)))


def check_coordinate_contract():
    """An affine physical surface must recover exactly with known X and XY labels."""
    shape = (23, 37)
    pitch = (2.0, 5.0)
    x = np.arange(shape[1])[None, :] * pitch[0]
    y = np.arange(shape[0])[:, None] * pitch[1]
    t = np.linspace(-1.0, 1.0, shape[0])
    dx = 3.4 * t + 0.7 * np.cos(6 * t)
    dy = 5.6 * t - 0.9 * np.sin(8 * t)
    for angle, world_height in ((0, 0.4 * x - 0.9 * y), (90, -0.9 * x - 0.4 * y)):
        matrix = local_to_world(angle)
        projected = np.array([0.4, -0.9]) @ matrix
        for slow_drift in (np.zeros_like(dy), dy):
            raw = projected[0] * (x - dx[:, None]) + projected[1] * (y - slow_drift[:, None])
            coords, mask = inverse_scan(dx, slow_drift, shape, pitch)
            if oracle_error(raw, world_height, coords, mask) > 1e-10:
                raise ValueError(f"Physical-coordinate regression failed for angle {angle}")
