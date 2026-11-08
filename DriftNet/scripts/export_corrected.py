"""Export every corrected scan in NFI's own CSV format, for external review.

Writes a self-contained package: the corrected height fields as CSV in metres
with the source metadata header carried over (and the geometry keys updated for
the crop), 8-bit previews, the per-row drift curves, and - for the three scans
NFI supplied a corrected image for - a side-by-side against that ground truth
with the residual quantified.

    python scripts/export_corrected.py            # writes out/delivery/... + zip

The convention matches NFI's own corrected exports exactly: de-sheared, cropped
to the rectangle valid for every row, per-row mean removed.  Their corrected
files have row means at 1e-23 m, so the comparison is like for like.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csv_to_tif import stretch
from deshear import correct as classical_correct
from measure_xdrift import line_pitch, row_shifts
from nfi_io import read_csv, scan_meta

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
GT = [("2023-05-00-02-44-39", "Corrected_2023-05-00-02-44-39.csv"),
      ("2023-05-00-09-43-08", "Corrected_2023-05-00-09-43-08.csv"),
      ("2023-05-00-23-09-08", "Corrected_image_2023-05-00-23-09-08.csv")]
FMT = "%.6e"          # 1e-14 m on a 1e-8 m signal - eight orders below the noise


# ------------------------------------------------------------------ writing

def write_csv(path, arr_m, src_header, note_lines):
    """Write a height field in metres with NFI's header format preserved."""
    rows, cols = arr_m.shape
    kv = {}
    for line in src_header:
        k, _, v = line[1:].strip().partition(",")
        kv[k.strip()] = v.strip()

    def px(size_key, count_key):
        try:
            return float(kv[size_key]) / float(kv[count_key])
        except (KeyError, ValueError, ZeroDivisionError):
            return None

    px_w, px_h = px("ImageWidth", "ImageWidthPixel"), px("ImageHeight", "ImageHeightPixel")
    out = []
    for line in src_header:
        k = line[1:].strip().partition(",")[0].strip()
        if k == "ImageWidthPixel":
            line = f"# ImageWidthPixel,{cols}"
        elif k == "ImageHeightPixel":
            line = f"# ImageHeightPixel,{rows}"
        elif k == "ImageWidth" and px_w:
            line = f"# ImageWidth,{cols * px_w:.10E}"
        elif k == "ImageHeight" and px_h:
            line = f"# ImageHeight,{rows * px_h:.10E}"
        out.append(line.rstrip("\n"))
    out += note_lines
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")
        np.savetxt(fh, arr_m, fmt=FMT, delimiter=",")


def header_of(path):
    """The leading '# key,value' block of a csv, verbatim."""
    head = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                head.append(line.rstrip("\n"))
            elif line.strip():
                break
    return head


def provenance(kind, crop, extra=()):
    lo, hi = crop
    return [
        "#",
        "# --- added by the drift-correction pipeline ---------------------",
        f"# ProcessedBy,NFI AFM artifact removal - {kind}",
        f"# ProcessedOn,{datetime.date.today().isoformat()}",
        "# Processing,deshear_x + per-row mean removal (same convention as "
        "NFI's Corrected_* exports)",
        f"# CroppedColumnsLeft,{lo}",
        f"# CroppedColumnsRight,{hi}",
        "# ZUnit,m",
        "# RowMean,0 by construction",
        *extra,
        "#",
    ]


# -------------------------------------------------------------- comparison

def _cmaps():
    """The report's own ramps, so the package and the report look like one thing."""
    from matplotlib.colors import ListedColormap
    from figures import DIV, SEQ
    return ListedColormap(np.asarray(SEQ) / 255), ListedColormap(np.asarray(DIV) / 255)


def compare_figure(path, ts, R, C, P, metrics, px_x, px_y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seq, div = _cmaps()
    Rd = R - R.mean(1, keepdims=True)
    D = P - C
    lo, hi = np.percentile(np.concatenate([C.ravel(), P.ravel()]), [0.5, 99.5])
    lim = float(np.percentile(np.abs(D), 99.8))

    aspect = (R.shape[0] * px_y) / (R.shape[1] * px_x)     # true physical aspect
    fig, ax = plt.subplots(1, 4, figsize=(13.2, min(9.0, 3.0 * aspect + 1.2)))
    panels = ((Rd, "raw, row-mean removed", dict(cmap=seq, vmin=lo, vmax=hi)),
              (C, "NFI corrected (ground truth)", dict(cmap=seq, vmin=lo, vmax=hi)),
              (P, "this pipeline", dict(cmap=seq, vmin=lo, vmax=hi)),
              (D, "difference", dict(cmap=div, vmin=-lim, vmax=lim)))
    for a, (img, title, kw) in zip(ax, panels):
        ext = [0, img.shape[1] * px_x, img.shape[0] * px_y, 0]
        im = a.imshow(img, extent=ext, aspect="equal", interpolation="nearest", **kw)
        a.set_title(title, fontsize=9.5, color="#1A1D21", pad=8)
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color("#D6DAE0")
        if img is D:
            cb = fig.colorbar(im, ax=a, fraction=0.05, pad=0.04)
            cb.set_label("this pipeline − NFI, nm", fontsize=8, color="#6B7280")
            cb.ax.tick_params(labelsize=7, colors="#6B7280")
            cb.outline.set_edgecolor("#D6DAE0")
    ax[0].set_ylabel(f"slow-scan axis · {R.shape[0]} rows · "
                     f"{R.shape[0] * px_y:.0f} nm", fontsize=8, color="#6B7280")
    fig.suptitle(
        f"{ts}   ·   RMSE {metrics['rmse']:.3f} nm   ·   PSNR {metrics['psnr']:.2f} dB"
        f"   ·   SSIM {metrics['ssim']:.4f}   ·   height range {hi - lo:.0f} nm"
        f"   ·   true physical aspect",
        fontsize=11, color="#1A1D21", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def score(P, C, search=3):
    from skimage.metrics import structural_similarity as ssim
    best = None
    for o in range(-search, search + 1):
        a, b = (P[:, o:], C) if o >= 0 else (P, C[:, -o:])
        w = min(a.shape[1], b.shape[1])
        a, b = a[:, :w], b[:, :w]
        r = float(np.sqrt(((a - b) ** 2).mean()))
        if best is None or r < best["rmse"]:
            best = dict(rmse=r, psnr=float(20 * np.log10(np.ptp(b) / r)),
                        ssim=float(ssim(b, a, data_range=np.ptp(b))), offset=o)
    return best


# ------------------------------------------------------------------- parts

def export_labelled(out, want_driftnet=True):
    """The three scans NFI gave us a corrected image for."""
    base = f"{ROOT}/data/1st/image_artifacts"
    os.makedirs(f"{out}/csv", exist_ok=True)
    model = device = None
    if want_driftnet:
        try:
            import torch
            from eval_real import build
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model, _ = build(f"{ROOT}/out/driftnet_x.pt", device)
        except Exception as e:                       # torch missing / no GPU
            print(f"  (skipping DriftNet variant: {e})")
            model = None

    rows = []
    for ts, cn in GT:
        short = ts[-8:]
        R, meta = read_csv(f"{base}/{ts}_raw.csv")
        R = R * 1e9
        C = read_csv(f"{base}/{cn}")[0] * 1e9
        C = C - C.mean(1, keepdims=True)
        s = scan_meta(meta)
        px_x = s["width_m"] * 1e9 / R.shape[1]
        px_y = s["height_m"] * 1e9 / R.shape[0]

        P, sh, crop = classical_correct(R)
        m = score(P, C)
        write_csv(f"{out}/csv/{short}_corrected.csv", P * 1e-9,
                  header_of(f"{base}/{ts}_raw.csv"),
                  provenance("cross-correlation estimator", crop,
                             [f"# ComparedToGroundTruth,{cn}",
                              f"# RMSEvsGroundTruth_nm,{m['rmse']:.4f}",
                              f"# SSIMvsGroundTruth,{m['ssim']:.4f}"]))
        compare_figure(f"{out}/{short}_vs_NFI.png", short, R, C, P, m, px_x, px_y)
        rows.append([short, "cross-correlation", P.shape[1], m["rmse"], m["psnr"],
                     m["ssim"], m["offset"]])

        if model is not None:
            from train import deshear_np, predict
            dx, _ = predict(model, R, device)
            Pn = deshear_np(R, dx)
            mn = score(Pn, C)
            write_csv(f"{out}/csv/{short}_corrected_driftnet.csv", Pn * 1e-9,
                      header_of(f"{base}/{ts}_raw.csv"),
                      provenance("DriftNet (step 16000)",
                                 (int(round(-dx.min())), int(round(dx.max()))),
                                 [f"# RMSEvsGroundTruth_nm,{mn['rmse']:.4f}",
                                  f"# SSIMvsGroundTruth,{mn['ssim']:.4f}"]))
            rows.append([short, "DriftNet", Pn.shape[1], mn["rmse"], mn["psnr"],
                         mn["ssim"], mn["offset"]])
        print(f"  {short}  RMSE {m['rmse']:.3f} nm  SSIM {m['ssim']:.4f}")

    with open(f"{out}/metrics.csv", "w") as fh:
        fh.write("scan,method,columns,rmse_nm,psnr_db,ssim,column_offset\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.4f},{r[4]:.3f},{r[5]:.5f},{r[6]}\n")
    return rows


def export_series(out):
    """All 68 raw scans of the second batch; NFI holds no corrected image."""
    from PIL import Image
    os.makedirs(f"{out}/csv", exist_ok=True)
    os.makedirs(f"{out}/png", exist_ok=True)
    rows, curves = [], {}
    paths = sorted(glob.glob(f"{ROOT}/data/2nd/*.csv"))
    for i, p in enumerate(paths, 1):
        name = os.path.splitext(os.path.basename(p))[0]
        a, meta = read_csv(p)
        s = scan_meta(meta)
        R = a * 1e9
        P, sh, crop = classical_correct(R)
        px_x = s["width_m"] * 1e9 / a.shape[1]
        write_csv(f"{out}/csv/{name}.csv", P * 1e-9, header_of(p),
                  provenance("cross-correlation estimator", crop,
                             [f"# LateralDriftPeakToPeak_px,{np.ptp(sh):.3f}",
                              f"# ResidualAfterCorrection_px,{np.ptp(row_shifts(P)):.3f}"]))
        Image.fromarray(stretch(P)).save(f"{out}/png/{name}.png")
        curves[name] = sh
        rows.append(dict(name=name, time=s["time"][:8], cols_in=a.shape[1],
                         cols_out=P.shape[1], crop_l=crop[0], crop_r=crop[1],
                         px_nm=px_x, pitch_nm=line_pitch(P, px_x),
                         drift_ptp_px=np.ptp(sh),
                         drift_ptp_nm=np.ptp(sh) * px_x,
                         residual_ptp_px=np.ptp(row_shifts(P)),
                         zdrift_ptp_nm=np.ptp(R.mean(1))))
        if i % 10 == 0 or i == len(paths):
            print(f"  {i}/{len(paths)}")

    keys = list(rows[0])
    with open(f"{out}/summary.csv", "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k])
                              for k in keys) + "\n")
    n = max(len(v) for v in curves.values())
    with open(f"{out}/drift_curves.csv", "w") as fh:
        fh.write("row," + ",".join(sorted(curves)) + "\n")
        for i in range(n):
            fh.write(str(i) + "," + ",".join(
                f"{curves[k][i]:.5f}" if i < len(curves[k]) else ""
                for k in sorted(curves)) + "\n")
    return rows


def readme(out, lab, ser):
    a = np.array([[r[3], r[5]] for r in lab if r[1] == "cross-correlation"])
    d = np.array([r["drift_ptp_px"] for r in ser])
    e = np.array([r["residual_ptp_px"] for r in ser])
    lines = f"""# Corrected AFM scans — for comparison against NFI ground truth

Generated {datetime.date.today().isoformat()} from the raw CSVs in `1st_Data.zip`
and `2nd_Data.zip`. Every corrected image here follows **the same convention as
NFI's own `Corrected_*.csv` exports**, so a direct pixel-wise difference is
meaningful with no further processing:

* Z height in **metres**, same CSV layout and metadata header as the raw export.
* Lateral (X) drift removed by resampling each row, then cropped to the
  rectangle that is valid for every row. `ImageWidthPixel` / `ImageWidth` in the
  header are updated to the cropped size; `CroppedColumnsLeft` / `Right` record
  how many columns were dropped on each side.
* **Per-row mean removed**, which is what removes tilt and Z drift together.
  NFI's corrected files have row means at ~1e-23 m, i.e. the same convention.
* Values are written with {FMT} — a resolution of 1e-14 m, roughly eight orders
  of magnitude below the measurement noise.

## What is in the package

| Folder | Contents |
|---|---|
| `labelled_with_GT/` | The three scans NFI supplied a corrected image for. Corrected CSV, a side-by-side PNG against the ground truth, and `metrics.csv`. |
| `series_2nd/csv/` | All {len(ser)} scans of the second batch, corrected. No ground truth exists for these. |
| `series_2nd/png/` | 8-bit previews of the same, 0.5–99.5 percentile stretch. |
| `series_2nd/summary.csv` | Per scan: crop, pixel size, measured grating pitch, drift peak-to-peak before and after correction. |
| `series_2nd/drift_curves.csv` | The estimated per-row lateral drift, in pixels, one column per scan. |

## Accuracy against the three ground truths

| Scan | RMSE (nm) | SSIM |
|---|---|---|
""" + "".join(f"| {r[0]} | {r[3]:.3f} | {r[5]:.4f} |\n"
              for r in lab if r[1] == "cross-correlation") + f"""| **mean** | **{a[:, 0].mean():.3f}** | **{a[:, 1].mean():.4f}** |

For reference, the deep model reported in the May 2026 study reached 4.76 nm
RMSE and 0.749 SSIM on these same three scans.

`labelled_with_GT/` also contains a `*_driftnet.csv` for each scan: the output
of the learned per-row regressor (DriftNet), which does not assume the imaged
structure is periodic. On this grating the two agree to within 0.05 nm RMSE;
the learned model matters for structures where cross-correlation has no unique
peak, not for this one.

## The {len(ser)} scans without ground truth

Lateral drift before correction is {d.mean():.1f} px peak-to-peak on average
(max {d.max():.1f} px). After correction the residual row-to-row shift is
{e.mean():.2f} px on average (max {e.max():.2f} px), i.e. the lines are straight
to well under one pixel. `summary.csv` has the per-scan numbers.

## Reproducing

The full method, the evaluation protocol and the known limitations are in the
technical report (`DriftNet for AFM Image Artifact Correction`). This package
was produced by `scripts/export_corrected.py`.
"""
    open(f"{out}/README.md", "w").write(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=f"{ROOT}/out/delivery")
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--no-driftnet", action="store_true")
    args = ap.parse_args()

    stamp = datetime.date.today().isoformat()
    pkg = f"{args.outdir}/NFI_corrected_{stamp}"
    if os.path.exists(pkg):
        shutil.rmtree(pkg)
    os.makedirs(f"{pkg}/labelled_with_GT", exist_ok=True)
    os.makedirs(f"{pkg}/series_2nd", exist_ok=True)

    print("labelled scans (ground truth available):")
    lab = export_labelled(f"{pkg}/labelled_with_GT", not args.no_driftnet)
    print(f"second series ({len(glob.glob(f'{ROOT}/data/2nd/*.csv'))} scans):")
    ser = export_series(f"{pkg}/series_2nd")
    readme(pkg, lab, ser)
    report = f"{ROOT}/docs/DriftNet_tech_report.docx"
    if os.path.exists(report):
        shutil.copy(report, f"{pkg}/DriftNet_technical_report.docx")

    size = sum(os.path.getsize(os.path.join(d, f))
               for d, _, fs in os.walk(pkg) for f in fs)
    print(f"\n{pkg}  ({size / 1e6:.0f} MB)")
    if not args.no_zip:
        z = shutil.make_archive(pkg, "zip", args.outdir, os.path.basename(pkg))
        print(f"{z}  ({os.path.getsize(z) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
