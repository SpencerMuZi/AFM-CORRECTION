"""Reader for NFI AFM csv exports.

Format: a block of `# Key,Value` metadata lines, then rows of floats
(Z height in metres), one image row per line.
"""
from __future__ import annotations

import numpy as np


def read_csv(path):
    """Return (data, meta) where data is float64 (rows, cols) in metres."""
    meta = {}
    rows = []
    with open(path, "r") as fh:
        for line in fh:
            if line.startswith("#"):
                body = line[1:].strip()
                if not body:
                    continue
                key, _, val = body.partition(",")
                meta[key.strip()] = val.strip()
            elif line.strip():
                rows.append(np.fromstring(line, sep=","))
    widths = {len(r) for r in rows}
    if len(widths) != 1:
        raise ValueError(f"{path}: ragged rows, widths={sorted(widths)}")
    return np.asarray(rows, dtype=np.float64), meta


def scan_meta(meta):
    """Pull the fields we actually care about out of the header."""
    def num(key):
        try:
            return float(meta[key])
        except (KeyError, ValueError):
            return float("nan")

    return dict(
        date=meta.get("Date", ""),
        time=meta.get("Time", ""),
        recipe=meta.get("RecipeName", ""),
        reconstruction=meta.get("ImageReconstructionProfile", ""),
        signal=meta.get("ImageSignalId", ""),
        unit=meta.get("ImageDataUnit", ""),
        fast_axis=meta.get("FastScanDirection", ""),
        width_m=num("ImageWidth"),
        height_m=num("ImageHeight"),
        width_px=num("ImageWidthPixel"),
        height_px=num("ImageHeightPixel"),
        probe=meta.get("ProbeId", ""),
        wafer=meta.get("WaferId", ""),
    )
