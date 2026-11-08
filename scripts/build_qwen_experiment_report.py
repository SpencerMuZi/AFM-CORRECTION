"""Generate a reproducible pilot report and quantitative before/after figures."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from safetensors.torch import load_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from afm_exp.dataset import FixedDataset
from afm_exp.model import warp_rows
from afm_qwen.checkpoint import read_state
from afm_qwen.common import ROOT, atomic_json
from afm_qwen.evaluation import cluster_ci

MODES = ("numeric", "frozen", "lora")
SPLITS = ("test_id", "test_shape_ood", "test_drift_ood", "test_zero")
LABELS = {"numeric": "Numeric", "frozen": "Frozen Qwen", "lora": "Qwen LoRA", "raw": "No correction"}
SPLIT_LABELS = {"test_id": "ID", "test_shape_ood": "Shape OOD", "test_drift_ood": "Drift OOD", "test_zero": "Zero drift"}
COLORS = {"numeric": "#6678BD", "frozen": "#249A9A", "lora": "#DE8042", "raw": "#8A929C", "gt": "#20262E"}


def macro(report, key):
    return float(np.mean([family[key] for family in report["by_family"].values()]))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, folder, name, vector=True):
    fig.savefig(folder / f"{name}.png", dpi=180, facecolor="white")
    if vector:
        fig.savefig(folder / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def smooth(y, width=10):
    return np.array([np.mean(y[max(0, i-width+1):i+1]) for i in range(len(y))])


def load_training(run):
    config = json.loads((run / "training_config.json").read_text())
    last = read_state(run / "last")
    best = read_state(run / "best")
    # Only committed steps are plotted; later lines left by interrupted sessions
    # cannot silently become part of this checkpoint's training history.
    log = {}
    for path in sorted(run.glob("train_*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["optimizer_step"] <= last["step"]:
                log[row["optimizer_step"]] = row
    validation = {}
    for path in sorted(run.glob("validation_*.json")):
        row = json.loads(path.read_text())
        if row["optimizer_step"] <= last["step"]:
            validation[row["optimizer_step"]] = row
    selected = validation[best["step"]]
    env = json.loads((run / "environment.json").read_text())
    return dict(config=config, last={k: last.get(k) for k in
               ("step", "samples_seen", "micro_steps", "auxiliary_samples", "skipped_updates", "elapsed_s", "peak_allocated_gib")},
                best_step=best["step"], best_samples=best["samples_seen"],
                best_score=best["best_score"], selected_validation=selected,
                log=[log[k] for k in sorted(log)],
                validation=[{field:value for field,value in validation[k].items() if field!="samples"}
                            for k in sorted(validation)],
                trainable_parameters=env["parameters"]["trainable"],
                checkpoint=str((run / "best").resolve()))


def training_figure(training, figures):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")
    for mode in MODES:
        t = training[mode]
        x = [r["optimizer_step"] for r in t["log"]]
        y = [r["loss"] for r in t["log"]]
        axes[0].plot(x, y, color=COLORS[mode], alpha=.12, lw=.8)
        axes[0].plot(x, smooth(y), color=COLORS[mode], label=LABELS[mode], lw=1.8)
        steps = [v["optimizer_step"] for v in t["validation"]]
        for ax, field in zip(axes[1:], ("selection_score", "identity_macro_dx_mae_px")):
            ax.plot(steps, [r[field] for r in t["validation"]], "o-", color=COLORS[mode], label=LABELS[mode], ms=4)
        axes[1].scatter(t["best_step"], t["best_score"], marker="*", color=COLORS[mode], s=115, zorder=5)
    for ax, title, ylabel in zip(axes,
                ("Training loss (10 logged-point moving mean)", "Validation selection (star = selected)", "Validation identity error"),
                ("Loss", "Macro dx MAE + 0.5 identity MAE (px)", "Macro identity dx MAE (px)")):
        ax.set(title=title, xlabel="Optimizer step", ylabel=ylabel)
        ax.grid(alpha=.2)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].legend(frameon=False)
    fig.suptitle("Pilot: one seed, 1,000 optimizer steps per model", fontsize=14, fontweight="bold")
    save_figure(fig, figures, "01_training_validation")


def metric_figure(results, figures):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    x = np.arange(4)
    width = .19
    for i, mode in enumerate(("raw",) + MODES):
        values = []
        images = []
        for split in SPLITS:
            report = results["numeric"]["splits"][split] if mode == "raw" else results[mode]["splits"][split]
            values.append(macro(report, "no_correction_dx_mae_px") if mode == "raw" else report["macro_dx_mae_px"])
            images.append(macro(report, "no_correction_image_rmse_nm" if mode == "raw" else "image_rmse_nm"))
        axes[0].bar(x + (i-1.5)*width, values, width, label=LABELS[mode], color=COLORS[mode])
        axes[1].bar(x + (i-1.5)*width, images, width, color=COLORS[mode])
    for i, mode in enumerate(MODES):
        relative = []
        for split in SPLITS[:3]:
            raw = macro(results[mode]["splits"][split], "no_correction_dx_mae_px")
            relative.append(100 * (raw-results[mode]["splits"][split]["macro_dx_mae_px"])/raw)
        axes[2].bar(np.arange(3)+(i-1)*.24, relative, .24, color=COLORS[mode], label=LABELS[mode])
    for ax in axes[:2]:
        ax.set_xticks(x, [SPLIT_LABELS[s] for s in SPLITS])
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set(title="Displacement error (family macro)", ylabel="dx MAE (original x pixels)")
    axes[1].set(title="Height preservation (original GT mask)", ylabel="Image RMSE (nm)")
    axes[2].set_xticks(np.arange(3), [SPLIT_LABELS[s] for s in SPLITS[:3]])
    axes[2].set(title="Gain relative to no correction", ylabel="dx MAE reduction (%)")
    axes[2].axhline(0, color="#30363D", lw=.8)
    axes[2].grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Fixed best checkpoints: post-training pilot diagnostics, one seed", fontsize=14, fontweight="bold")
    save_figure(fig, figures, "02_test_metrics")


def cost_figure(training, results, figures):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    x = np.arange(3)
    wall = [training[m]["last"]["elapsed_s"] for m in MODES]
    memory = [training[m]["last"]["peak_allocated_gib"] for m in MODES]
    latency = [results[m]["inference"]["median_single_image_ms"] for m in MODES]
    for ax, values, title, label in zip(axes, (wall, memory, latency),
                  ("Recorded training wall time", "Peak training allocated memory", "Warmed single-image latency"),
                  ("Seconds (log scale)", "GiB", "Milliseconds (log scale)")):
        ax.bar(x, values, color=[COLORS[m] for m in MODES], width=.6)
        if ax is not axes[1]:
            ax.set_yscale("log")
        ax.set_xticks(x, [LABELS[m] for m in MODES])
        ax.set(title=title, ylabel=label)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        for i, value in enumerate(values):
            ax.annotate(f"{value:,.2f}", (i, value), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
        ax.margins(y=.22)
    fig.suptitle("Observed costs; training includes validation and was not an isolated hardware benchmark", fontsize=12)
    save_figure(fig, figures, "03_compute_cost")


def family_figure(results, figures):
    fig, axes = plt.subplots(1, 4, figsize=(18, 6.5), layout="constrained")
    vmax = max(max(v["dx_mae_px"],v["no_correction_dx_mae_px"])
               for m in MODES for s in SPLITS for v in results[m]["splits"][s]["by_family"].values())
    for ax, split in zip(axes, SPLITS):
        families = sorted(results["numeric"]["splits"][split]["by_family"])
        values = []
        for family in families:
            values.append([results["numeric"]["splits"][split]["by_family"][family]["no_correction_dx_mae_px"]] +
                          [results[m]["splits"][split]["by_family"][family]["dx_mae_px"] for m in MODES])
        data = np.array(values)
        im = ax.imshow(data, cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(4), ["Raw", "Numeric", "Frozen", "LoRA"], rotation=30, ha="right")
        ax.set_yticks(range(len(families)), families, fontsize=8)
        ax.set_title(SPLIT_LABELS[split])
        for y, row in enumerate(data):
            for x, value in enumerate(row):
                ax.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if value > .62*vmax else "#222222")
    fig.colorbar(im, ax=axes, label="dx MAE (px); lower is better", shrink=.75)
    fig.suptitle("Per-family displacement error (same color scale across all splits)", fontsize=14)
    save_figure(fig, figures, "04_family_errors")


def paired_figure(results, figures):
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), layout="constrained")
    for ax, split in zip(axes, SPLITS):
        num = {r["id"]: r for r in results["numeric"]["splits"][split]["samples"]}
        rows = results["lora"]["splits"][split]["samples"]
        x = [num[r["id"]]["dx_mae_px"] for r in rows]
        y = [r["dx_mae_px"] for r in rows]
        limit = max(x+y)*1.04
        ax.scatter(x, y, s=20, c=COLORS["lora"], alpha=.65, edgecolors="none")
        ax.plot([0, limit], [0, limit], "--", color="#7D8590", lw=1)
        ax.set(xlim=(0, limit), ylim=(0, limit), title=SPLIT_LABELS[split],
               xlabel="Numeric dx MAE (px)", ylabel="LoRA dx MAE (px)")
        ax.set_aspect("equal")
        ax.grid(alpha=.15)
    fig.suptitle("Paired per-image errors: below dashed line favors LoRA; drift variants share clean surfaces", fontsize=12)
    save_figure(fig, figures, "05_paired_errors")


def prediction_amplitude_figure(results, figures):
    fig, ax = plt.subplots(figsize=(10,4.5),layout="constrained")
    x=np.arange(4);width=.19
    for i,mode in enumerate(("gt",)+MODES):
        values=[]
        for split in SPLITS:
            rows=results["numeric" if mode=="gt" else mode]["splits"][split]["samples"]
            groups=defaultdict(list)
            for row in rows:
                groups[row["family"]].append(row["no_correction_dx_mae_px"] if mode=="gt" else row["predicted_abs_dx_mean_px"])
            values.append(float(np.mean([np.mean(v) for v in groups.values()])))
        ax.bar(x+(i-1.5)*width,values,width,color=COLORS[mode],label="Known GT drift" if mode=="gt" else LABELS[mode])
    ax.set_xticks(x,[SPLIT_LABELS[s] for s in SPLITS])
    ax.set(ylabel="Mean absolute dx (px), family macro",title="Predicted correction magnitude vs known drift magnitude")
    ax.legend(frameon=False,ncol=4,fontsize=9)
    ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    save_figure(fig,figures,"06_predicted_motion")


def select_examples(results):
    cases = []
    used = set()

    def add(candidates, reason, kind="median", key="dx_mae_px"):
        candidates = [r for r in candidates if r["id"] not in used]
        if not candidates:
            return
        if kind == "median":
            target = np.median([r[key] for r in candidates])
            sample = min(candidates, key=lambda r:(abs(r[key]-target),r["id"]))
        else:
            sample = (max if kind == "max" else min)(candidates, key=lambda r:(r[key],r["id"]))
        used.add(sample["id"])
        cases.append(dict(split=sample["split"], id=sample["id"], family=sample["family"],
                          reason=reason, lora_gain_px=sample["gain_px"], lora_dx_mae_px=sample["dx_mae_px"]))

    groups = {}
    for split in SPLITS:
        groups[split] = [dict(r, split=split, gain_px=r["no_correction_dx_mae_px"]-r["dx_mae_px"])
                         for r in results["lora"]["splits"][split]["samples"]]
    for split in SPLITS[:3]:
        add(groups[split], f"Typical {SPLIT_LABELS[split]}: closest to median per-image LoRA MAE")
    drifted = [r for split in SPLITS[:3] for r in groups[split] if r["no_correction_dx_mae_px"] > 0]
    add(drifted, "Largest observed LoRA improvement vs raw (exploratory selection)", "max", "gain_px")
    add(drifted, "Largest observed LoRA degradation vs raw (exploratory selection)", "min", "gain_px")
    add([r for r in groups["test_zero"] if r["family"] in ("rings", "polygon_mesa", "mixed")],
        "Largest zero-drift false correction among held-out shape families", "max")
    add(groups["test_zero"], "Typical zero-drift case: median false-correction MAE")
    add([r for r in groups["test_drift_ood"] if r["drift_kind"] == "jump"],
        "Held-out jump drift: closest to median LoRA MAE")
    add([r for r in groups["test_shape_ood"] if r["family"] == "rings"],
        "Held-out rings: median LoRA MAE; physical aspect shown")
    for i, case in enumerate(cases):
        case["figure"] = f"example_{i+1:02d}_{case['split']}_{case['family']}.png"
    return cases


def case_arrays(case, root, data_root):
    record = next(r for r in FixedDataset(data_root, case["split"]).records if r["id"] == case["id"])
    with np.load(data_root / record["npz"], allow_pickle=False) as data:
        arrays = {k:data[k].copy() for k in ("clean", "raw", "dx", "valid_mask")}
    predictions = {}
    for mode in MODES:
        with np.load(root / "evaluations" / mode / case["split"] / (case["id"] + ".npz")) as pred:
            predictions[mode] = {k:pred[k].copy() for k in ("dx", "corrected")}
    return arrays, predictions


def example_figure(case, results, root, data_root, figures):
    arrays, pred = case_arrays(case, root, data_root)
    rows = {m:next(r for r in results[m]["splits"][case["split"]]["samples"] if r["id"] == case["id"]) for m in MODES}
    images = [arrays["clean"], arrays["raw"]] + [pred[m]["corrected"] for m in MODES]
    lo, hi = min(float(a.min()) for a in images), max(float(a.max()) for a in images)
    fig = plt.figure(figsize=(15.8, 10.2), layout="constrained")
    grid = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 1, .07], height_ratios=[3.2, 1])
    titles = ["Clean GT\nReference only", f"Observed raw\ndx MAE {rows['lora']['no_correction_dx_mae_px']:.4f} px\nRMSE {rows['lora']['no_correction_image_rmse_nm']:.3f} nm"]
    titles += [f"{LABELS[m]} correction\ndx MAE {rows[m]['dx_mae_px']:.4f} px\nRMSE {rows[m]['image_rmse_nm']:.3f} nm" for m in MODES]
    for i, (image, title) in enumerate(zip(images, titles)):
        ax = fig.add_subplot(grid[0, i])
        # Pixel centers: x=0..383 nm; y=0..984.5 nm. Equal physical units,
        # no flattening, smoothing, rescaling of individual panels or row means.
        im = ax.imshow(image, origin="upper", extent=(-.5, 383.5, 987.25, -2.75),
                       aspect="equal", cmap="afmhot", vmin=lo, vmax=hi, interpolation="nearest")
        ax.set(title=title, xlabel="x (nm)")
        if i == 0:
            ax.set_ylabel("Slow axis y (nm)")
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(10)
    fig.colorbar(im, cax=fig.add_subplot(grid[0, 5]), label="Height z (nm), shared scale")
    curve = fig.add_subplot(grid[1, :5])
    curve.plot(arrays["dx"], color=COLORS["gt"], lw=2, label="Known GT dx")
    curve.axhline(0, ls="--", lw=.8, color=COLORS["raw"], label="No correction")
    for mode in MODES:
        curve.plot(pred[mode]["dx"], color=COLORS[mode], lw=1.5, label=LABELS[mode])
    curve.set(xlabel="Original scan row", ylabel="dx (original x pixels)", xlim=(0, 179))
    curve.grid(alpha=.2)
    curve.legend(ncol=5, frameon=False, fontsize=9, loc="best")
    curve.set_title("Network outputs warp the original observed heights; GT is a reference, not model output", fontsize=10)
    fig.suptitle(f"{case['id']}\n{case['reason']}", fontsize=12, fontweight="bold")
    save_figure(fig, figures, Path(case["figure"]).stem, vector=False)


def overview_figure(cases, results, root, data_root, figures):
    fig, axes = plt.subplots(len(cases), 4, figsize=(15.5, 2.1*len(cases)), layout="constrained")
    for i, case in enumerate(cases):
        arrays, predictions = case_arrays(case, root, data_root)
        images = [arrays["clean"], arrays["raw"], predictions["numeric"]["corrected"], predictions["lora"]["corrected"]]
        lo, hi = min(float(a.min()) for a in images), max(float(a.max()) for a in images)
        for j, (image, label) in enumerate(zip(images, ("Clean GT", "Observed raw", "Numeric correction", "LoRA correction"))):
            ax = axes[i, j]
            im = ax.imshow(image, cmap="afmhot", vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_xticks([]);ax.set_yticks([])
            ax.set_title(label, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{i+1:02d} {SPLIT_LABELS[case['split']]}\n{case['family']}", fontsize=9)
        fig.colorbar(im, ax=axes[i, :], label="Height (nm)", shrink=.82, pad=.01)
    fig.suptitle("Before/after overview: shared height scale within each row\nArray pixel aspect here; detailed figures use true physical aspect (x=1 nm, y=5.5 nm)", fontsize=13)
    save_figure(fig, figures, "07_before_after_overview", vector=False)


def update_diagnostics(run_root):
    fixture = ROOT / "reports/qwen/fresh_process_check/zero_update_fixture"
    result = {}
    if not (fixture / "new_modules.pt").exists():
        return result
    initial = torch.load(fixture / "new_modules.pt", map_location="cpu", weights_only=True)
    for mode in MODES:
        state = torch.load(run_root/f"{mode}_seed20261104"/"best/new_modules.pt", map_location="cpu", weights_only=True)
        selected = [key for key in state if key in initial]
        squared = sum(float((state[key].float()-initial[key].float()).square().sum()) for key in selected)
        result[mode] = dict(new_module_l2_change_vs_zero_update_fixture=float(np.sqrt(squared)))
    files = list((run_root/"lora_seed20261104/best/adapter").glob("*.safetensors"))
    adapter = load_file(str(files[0]))
    b = [value for key, value in adapter.items() if "lora_B" in key]
    result["lora"].update(adapter_b_tensors=len(b), adapter_b_nonzero_tensors=sum(bool(x.abs().max()>0) for x in b),
                           adapter_b_l2_norm=float(np.sqrt(sum(float(x.float().square().sum()) for x in b))))
    return result


def validate_artifacts(root, results, data_root):
    """Independently check saved predictions against source data and metrics."""
    torch.set_num_threads(4)
    checked=0;max_mae_delta=0.;max_rmse_delta=0.;max_warp_delta=0.
    for split in SPLITS:
        lookup={m:{r['id']:r for r in results[m]['splits'][split]['samples']} for m in MODES}
        for record in FixedDataset(data_root,split).records:
            with np.load(data_root/record['npz'],allow_pickle=False) as source:
                raw=source['raw'].copy();gt=source['dx'].copy();clean=source['clean'].copy();mask=source['valid_mask'].astype(bool)
            for mode in MODES:
                path=root/'evaluations'/mode/split/(record['id']+'.npz')
                with np.load(path,allow_pickle=False) as pred:
                    dx=pred['dx'].copy();corrected=pred['corrected'].copy()
                assert dx.shape==(180,) and corrected.shape==(180,384)
                assert dx.dtype==np.float32 and corrected.dtype==np.float32
                assert np.isfinite(dx).all() and np.isfinite(corrected).all()
                assert abs(float(dx.mean()))<1e-4
                mae=float(np.abs(dx-gt).mean());rmse=float(np.sqrt(np.mean((corrected[mask]-clean[mask])**2)))
                expected=lookup[mode][record['id']]
                max_mae_delta=max(max_mae_delta,abs(mae-expected['dx_mae_px']))
                max_rmse_delta=max(max_rmse_delta,abs(rmse-expected['image_rmse_nm']))
                assert np.isclose(mae,expected['dx_mae_px'],rtol=1e-5,atol=1e-5)
                assert np.isclose(rmse,expected['image_rmse_nm'],rtol=1e-5,atol=1e-4)
                reference=warp_rows(torch.from_numpy(raw)[None,None],torch.from_numpy(dx)[None])[0,0].numpy()
                max_warp_delta=max(max_warp_delta,float(np.max(np.abs(corrected-reference))))
                np.testing.assert_allclose(corrected,reference,rtol=3e-5,atol=3e-3)
                checked+=1
    report=dict(passed=True,predictions_checked=checked,optimizer_updates_during_reporting=0,
                max_saved_vs_report_dx_mae_delta_px=max_mae_delta,max_saved_vs_report_image_rmse_delta_nm=max_rmse_delta,
                max_gpu_saved_vs_independent_cpu_warp_delta_nm=max_warp_delta,
                checks=['finite float32 arrays','expected dimensions','global dx mean fixed',
                        'same original GT mask','saved prediction metrics match canonical evaluator',
                        'corrected is original raw resampled using saved dx'])
    atomic_json(report,root/'artifact_validation.json')
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT/"reports/qwen/pilot_results_20261106")
    ap.add_argument("--run-root", type=Path, default=ROOT/"runs/qwen/pilot")
    ap.add_argument("--data", type=Path, default=ROOT/"data")
    args = ap.parse_args()
    plt.rcParams.update({"font.family":"DejaVu Sans", "axes.spines.top":False, "axes.spines.right":False,
                         "font.size":10, "axes.titlepad":10, "pdf.fonttype":42, "savefig.bbox":"tight"})
    figures = args.root/"figures"
    figures.mkdir(exist_ok=True)
    results = {m:json.loads((args.root/"evaluations"/m/"all_metrics.json").read_text()) for m in MODES}
    if any("inference" not in r or set(r["splits"]) != set(SPLITS) for r in results.values()):
        raise ValueError("All three evaluations must finish before report generation")
    validation=validate_artifacts(args.root,results,args.data)
    training = {m:load_training(args.run_root/f"{m}_seed20261104") for m in MODES}
    paired = {}
    metric_rows = []
    for split in SPLITS:
        records = FixedDataset(args.data, split).records
        paired[split] = {"lora_minus_numeric":cluster_ci(results["lora"]["splits"][split],records,results["numeric"]["splits"][split]),
                         "lora_minus_frozen":cluster_ci(results["lora"]["splits"][split],records,results["frozen"]["splits"][split])}
        for mode in MODES:
            report = results[mode]["splits"][split]
            raw = macro(report,"no_correction_dx_mae_px")
            metric_rows.append(dict(model=mode,split=split,n=len(report["samples"]),dx_mae_px=report["macro_dx_mae_px"],
                raw_dx_mae_px=raw,dx_mae_reduction_percent=None if raw==0 else 100*(raw-report["macro_dx_mae_px"])/raw,
                image_rmse_nm=macro(report,"image_rmse_nm"),raw_image_rmse_nm=macro(report,"no_correction_image_rmse_nm"),
                geometry_rmse_nm=macro(report,"geometry_rmse_nm"),oracle_geometry_rmse_nm=macro(report,"oracle_geometry_rmse_nm"),
                nonaffine_dx_mae_px=macro(report,"dx_nonaffine_mae_px"),shear_error_px=macro(report,"dx_shear_error_across_scan_px"),
                rq_absolute_error_nm=macro(report,"rq_absolute_error_nm"),failure_rate_over_2px=macro(report,"failure_rate_over_2px"),
                per_image_mae_median_px=float(np.median([r['dx_mae_px'] for r in report['samples']])),
                per_image_mae_p90_px=float(np.percentile([r['dx_mae_px'] for r in report['samples']],90))))
    write_csv(args.root/"metrics_summary.csv",metric_rows)
    cases = select_examples(results)
    atomic_json(cases,args.root/"selected_examples.json")
    diagnostic = update_diagnostics(args.run_root)
    analysis = dict(stage="pilot",seed=20261104,completed_optimizer_steps=1000,main_samples_per_model=8000,
                    training=training,metrics=metric_rows,paired_surface_bootstrap=paired,
                    parameter_update_diagnostics=diagnostic,selected_examples=cases,artifact_validation=validation)
    # Avoid duplicating the large per-image validation tables in the summary JSON.
    for t in analysis["training"].values():
        t["selected_validation"]={k:v for k,v in t["selected_validation"].items() if k!="samples"}
    atomic_json(analysis,args.root/"analysis.json")
    training_figure(training,figures)
    metric_figure(results,figures)
    cost_figure(training,results,figures)
    family_figure(results,figures)
    paired_figure(results,figures)
    prediction_amplitude_figure(results,figures)
    for case in cases:
        example_figure(case,results,args.root,args.data,figures)
    overview_figure(cases,results,args.root,args.data,figures)
    build_markdown(args.root,training,results,paired,metric_rows,cases,diagnostic)
    print(args.root/"实验总结.md")


def build_markdown(root,training,results,paired,metric_rows,cases,diagnostic):
    split_cn={"test_id":"同分布 ID","test_shape_ood":"形貌 OOD","test_drift_ood":"漂移 OOD","test_zero":"零漂移"}
    num_score=training['numeric']['best_score'];lora_score=training['lora']['best_score']
    rel=100*(num_score-lora_score)/num_score
    text=["# AFM 横向漂移纠偏：Qwen 微调预实验总结", "", "日期：2026-11-06。工程：`AFM_DriftCorrection_Exp2`。", "",
      "## 结论", "",
      f"本轮完成了 numeric、冻结 Qwen、LoRA 三组**单种子、各 1,000 optimizer steps 的预实验**，并非三种子、20,000 步正式实验。三组均训练到 8,000 主样本，验证集均选择第 750 步（6,000 主样本）。LoRA 的最佳验证选择分数仅比 numeric 低 **{rel:.3f}%**，尚未形成明确的实际收益。", "",
      "测试评测是在训练结束、checkpoint 已由 val 固定后补做的预实验诊断；本次没有继续训练、调整阈值、重选 checkpoint 或改变损失。以下置信区间只描述固定模型在这些合成表面上的抽样不确定性，不包含训练种子差异。", "",
      "## 1. 实验设置与实际预算", "",
      "模型固定为 `Qwen/Qwen3-VL-4B-Instruct`，revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`。数值分支保持原始浮点高度，VL 分支仅使用 raw 派生的固定视觉表示；180 个行查询读取 72 个图像位置特征，输出逐行 dx。校正图像来自原始 raw 重采样，不生成高度像素、不逐行减均值、不去线性漂移项。", "",
      "主三组使用同一在线样本序列、seed=20261104、micro batch=1、累积=8、相同单阶段损失和验证规则。新增模块学习率 1e-4，LoRA 学习率 2e-5，r=8、alpha=16、dropout=0.05；BF16。未启用新增形貌增强、identity 训练损失或等变正则。identity 只用于验证选权重。", "",
      "`selection_score = val_macro_dx_mae_px + 0.5 × val_identity_macro_dx_mae_px`。", "",
      "| 组别 | 完成更新步 / 主样本 | 选中步 | 可训练参数 | val dx MAE | val identity MAE | 选择分数 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m in MODES:
        t=training[m];v=t['selected_validation']
        text.append(f"| {LABELS[m]} | {t['last']['step']:,} / {t['last']['samples_seen']:,} | {t['best_step']} | {t['trainable_parameters']:,} | {v['macro_dx_mae_px']:.6f} | {v['identity_macro_dx_mae_px']:.6f} | {t['best_score']:.6f} |")
    text += ["", "三组额外视图数均为 0，跳过 optimizer 更新数均为 0。新增投影初始化与 adapter RNG 隔离；本次评测与汇总没有改写训练数据、val/test 清单或已训练 checkpoint。", "",
             "![训练与验证曲线](figures/01_training_validation.png)", "", "## 2. 四个固定测试划分", "",
             "下表 dx MAE 对形貌族等权宏平均，单位为原始快轴 px；越低越好。零漂移的真实 dx 为 0，因此其误差就是错误施加的位移。", "",
             "| 划分 | 图像 / 独立表面 | 不纠偏 | Numeric | Frozen Qwen | Qwen LoRA | LoRA 对 Numeric 的变化 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for s in SPLITS:
        records=FixedDataset(ROOT/'data',s).records;n=len(records);surfaces=len({r['surface_id'] for r in records})
        raw=macro(results['numeric']['splits'][s],'no_correction_dx_mae_px')
        nval=results['numeric']['splits'][s]['macro_dx_mae_px'];fval=results['frozen']['splits'][s]['macro_dx_mae_px'];lval=results['lora']['splits'][s]['macro_dx_mae_px']
        text.append(f"| {split_cn[s]} | {n} / {surfaces} | {raw:.6f} | {nval:.6f} | {fval:.6f} | {lval:.6f} | {lval-nval:+.6f} px |")
    gain={s:100*(macro(results['lora']['splits'][s],'no_correction_dx_mae_px')-results['lora']['splits'][s]['macro_dx_mae_px'])/macro(results['lora']['splits'][s],'no_correction_dx_mae_px') for s in SPLITS[:3]}
    text += ["",f"LoRA 相对不纠偏的 dx MAE 降幅：ID **{gain['test_id']:+.3f}%**、形貌 OOD **{gain['test_shape_ood']:+.3f}%**、漂移 OOD **{gain['test_drift_ood']:+.3f}%**；负值表示误差反而增大。零漂移被施加的平均错误位移为 **{results['lora']['splits']['test_zero']['macro_dx_mae_px']:.6f} px**。"]
    text += ["", "![测试误差与不纠偏对比](figures/02_test_metrics.png)", "",
             "图中第三个面板放大了对不纠偏的百分比变化，应与绝对 MAE 一起阅读，不能把很小的相对差异描述为显著纠偏。", "",
             "### 图像与几何指标", "", "下表为相同形貌宏平均。图像 RMSE 使用原始带噪 raw 纠偏；几何 RMSE 使用无噪 geometry_raw 纠偏，仅用于评估。Oracle 是已知 GT 位移的插值参考，不是模型预测。所有组沿用原 GT valid_mask。", "",
             "| 划分 | 不纠偏图像 RMSE nm | Numeric 图像 RMSE | Frozen 图像 RMSE | LoRA 图像 RMSE | LoRA 几何 RMSE | Oracle 几何 RMSE | LoRA Rq 绝对偏差 nm |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in SPLITS:
        reports={m:results[m]['splits'][s] for m in MODES}
        text.append(f"| {split_cn[s]} | {macro(reports['numeric'],'no_correction_image_rmse_nm'):.4f} | {macro(reports['numeric'],'image_rmse_nm'):.4f} | {macro(reports['frozen'],'image_rmse_nm'):.4f} | {macro(reports['lora'],'image_rmse_nm'):.4f} | {macro(reports['lora'],'geometry_rmse_nm'):.4f} | {macro(reports['lora'],'oracle_geometry_rmse_nm'):.4f} | {macro(reports['lora'],'rq_absolute_error_nm'):.4f} |")
    zero=results['lora']['splits']['test_zero']
    zero_rmse_increase=100*(macro(zero,'image_rmse_nm')/macro(zero,'no_correction_image_rmse_nm')-1)
    text += ["",f"特别需要注意：零漂移图像的 RMSE 从 {macro(zero,'no_correction_image_rmse_nm'):.4f} nm 增至 {macro(zero,'image_rmse_nm'):.4f} nm，约增加 **{zero_rmse_increase:.1f}%**。其他划分的图像 RMSE 略降，也必须结合完整 dx MAE 判断；RMSE 受重采样与噪声共同影响，不能单独解释为几何纠偏成功。"]
    text += ["", "完整的非线性误差、线性剪切误差、>2px 失败比例、逐图指标及各形貌中位数/P90 见 [metrics_summary.csv](metrics_summary.csv) 和各组评测 JSON。", "",
             "![各形貌误差](figures/04_family_errors.png)", "", "### 成对不确定性", "",
             "按 family 分层，在独立 clean surface 上 bootstrap 2,000 次；同一 clean 的两条漂移作为同一簇抽样。下列差值为 LoRA−对照，负值有利于 LoRA。区间不包含训练随机性；即使排除 0，仍需结合绝对效应和成本判断实际价值。", "",
             "| 划分 | LoRA−Numeric px [95% CI] | LoRA−Frozen px [95% CI] |", "|---|---:|---:|"]
    for s in SPLITS:
        vals=[]
        for key in ['lora_minus_numeric','lora_minus_frozen']:
            d=paired[s][key];vals.append(f"{d['estimate_px']:+.6f} [{d['ci95_px'][0]:+.6f}, {d['ci95_px'][1]:+.6f}]")
        text.append(f"| {split_cn[s]} | {vals[0]} | {vals[1]} |")
    text += ["", "![逐图配对误差](figures/05_paired_errors.png)", "", "## 3. 实际计算成本", "",
             "墙钟来自已完成 1,000 步的 last checkpoint，包含训练及验证；不是从第 750 步 best 截断计算。该机器同时存在其他 GPU 任务，未进行独占硬件基准，不能把全部耗时差归为模型本身。延迟为本次评测时 3 次预热、10 次同步计时的中位数，包含 raw 渲染/processor，排除磁盘保存及指标计算。", "",
             "| 组别 | 总训练墙钟 | 对 Numeric 的墙钟倍数 | 峰值训练 allocated 显存 GiB | 实测单图推理 ms |", "|---|---:|---:|---:|---:|"]
    numtime=training['numeric']['last']['elapsed_s']
    for m in MODES:
        t=training[m]['last'];text.append(f"| {LABELS[m]} | {t['elapsed_s']/3600:.3f} h（{t['elapsed_s']:.1f} s） | {t['elapsed_s']/numtime:.1f}× | {t['peak_allocated_gib']:.3f} | {results[m]['inference']['median_single_image_ms']:.2f} |")
    text += ["", "![计算成本](figures/03_compute_cost.png)", "", "## 4. 纠偏前后可视化", "",
             "每幅详细图同时展示干净 GT、带噪 raw、Numeric、Frozen 和 LoRA 的实际校正结果，以及 GT/预测 dx 曲线。**GT 仅作参考，模型校正结果均由原始 raw 重采样得到。** 同一图内共享高度色标，不使用独立色标夸大变化，不逐行平坦化。详细图采用真实物理纵横比 x=1 nm、y=5.5 nm；总览为标注清楚的数组像素比例。", "",
             "样本选择规则写入 [selected_examples.json](selected_examples.json)：各 split 的中位难度样本、观察到的最好/最坏变化、零漂移误改以及 jump/rings 诊断案例。选择仅用于解释图像，不参与训练或选 checkpoint；不是随机无偏的性能估计。", "",
             "![纠偏前后总览](figures/07_before_after_overview.png)", ""]
    for i,case in enumerate(cases):
        text += [f"### 案例 {i+1:02d}：{case['id']}", "", f"选择依据：{case['reason']}。LoRA dx MAE={case['lora_dx_mae_px']:.6f} px；相对不纠偏的 MAE 改善={case['lora_gain_px']:+.6f} px（负数表示退步）。", "",f"![实际纠偏对比](figures/{case['figure']})", ""]
    text += ["## 5. 与上一轮小模型的历史参考", "",
             "以下小模型训练预算为 20,000 步，结构、阶段损失和部分数据增强不同，不能视为与本轮 1,000 步完全公平的模型规模消融。它们用于说明已有任务能力与差距。", "",
             "| 历史组 | 所选步 | ID MAE | 形貌 OOD MAE | 漂移 OOD MAE | 零漂移 MAE |", "|---|---:|---:|---:|---:|---:|"]
    old=json.loads((ROOT/'reports/qwen/latest_small_models.json').read_text())
    for r in old:
        vals=[r['metrics'][s] for s in SPLITS];text.append(f"| {r['variant']} | {r['checkpoint_step']} | "+" | ".join(f"{v:.4f}" for v in vals)+" |")
    text += ["", "历史文件来源与哈希见 [latest_small_models.json](../latest_small_models.json)。", "", "## 6. 诊断、限制与下一步", "",
             f"1. **预实验的验证收益未达到原方案的约 5% 资源分配参考线。** LoRA 相对 Numeric 仅改善 {rel:.3f}%，不支持仅因使用了大模型就扩大到九次正式训练。", "",
             "2. **先看位移是否学到，而非图像是否显得平滑。** 下图直接比较 GT 与预测位移幅值。若预测 dx 远小于 GT、纠偏后与 raw 基本一致，应解释为保守或不足纠偏；零漂移误改较小也可能来自这一行为，不能单独作为泛化成功的证据。详细图和逐图预测保留了这一点。", "",
             "![预测位移幅值](figures/06_predicted_motion.png)", "",
             "3. **微调确实发生并不等于有效泛化。** 日志记录 1,000 个有效更新、无跳过；下面同时核对新增参数相对安装阶段同种子零更新 fixture 的变化，并检查初始为 0 的 LoRA B 是否变为非零。该检查只能排除完全未更新，不能证明使用了正确几何信息。", ""]
    insertion=text.index("3. **微调确实发生并不等于有效泛化。** 日志记录 1,000 个有效更新、无跳过；下面同时核对新增参数相对安装阶段同种子零更新 fixture 的变化，并检查初始为 0 的 LoRA B 是否变为非零。该检查只能排除完全未更新，不能证明使用了正确几何信息。")
    motion_text=["LoRA 的平均绝对位移幅值如下。非零漂移划分的预测幅值约为 GT 的 3%–10%，说明不足纠偏十分明显；这是当前模型行为的描述，不足以单独确定是优化、表示还是可辨识性导致。", "", "| 划分 | GT 平均绝对 dx px | 预测平均绝对 dx px | 预测 / GT |", "|---|---:|---:|---:|"]
    for s in SPLITS:
        groups=defaultdict(list)
        for r in results['lora']['splits'][s]['samples']:groups[r['family']].append(r['predicted_abs_dx_mean_px'])
        predicted=float(np.mean([np.mean(v) for v in groups.values()]));truth=macro(results['lora']['splits'][s],'no_correction_dx_mae_px')
        ratio=f"{100*predicted/truth:.2f}%" if truth else '—'
        motion_text.append(f"| {split_cn[s]} | {truth:.6f} | {predicted:.6f} | {ratio} |")
    motion_text.append("")
    text[insertion:insertion]=motion_text
    if diagnostic:
        text += ["| 组别 | 新增模块参数 L2 变化 | 非零 LoRA B 张量 |", "|---|---:|---:|"]
        for m in MODES:
            d=diagnostic[m];text.append(f"| {LABELS[m]} | {d['new_module_l2_change_vs_zero_update_fixture']:.6f} | "+(f"{d['adapter_b_nonzero_tensors']}/{d['adapter_b_tensors']}" if m=='lora' else '—')+" |")
        text += [""]
    text += ["4. **建议先诊断数值分支、损失尺度与可辨识性，再决定是否投入完整预算。** 训练 loss 的下降与 OOD 位移误差改善需同时成立。可在训练集固定小样本上另行排错，或对冻结特征做独立消融；这些后续实验本次均未执行。", "",
             "5. **结论范围限于当前数据、预算与种子。** 没有正式多种子结果、真实 AFM 迁移结果或新的冻结审计集。测试集已用于历史诊断，本次也应保留为诊断结果，不称盲测。不能据此断言所有大模型或更长训练均无效。", "",
             "## 7. 复现与文件索引", "",
             "- [机器可读分析与参数核对](analysis.json)", "- [汇总指标 CSV](metrics_summary.csv)",
             "- [逐图数值校验](artifact_validation.json)：核对保存的 dx/高度与原始 raw 重采样、原 GT mask 指标一致。",
             "- [Numeric 逐图指标与原始预测](evaluations/numeric/all_metrics.json)",
             "- [Frozen 逐图指标与原始预测](evaluations/frozen/all_metrics.json)",
             "- [LoRA 逐图指标与原始预测](evaluations/lora/all_metrics.json)",
             "- `evaluations/<model>/<split>/<id>.npz`：实际预测 dx 与校正高度，均为 float32。",
             "- `figures/`：PNG；六张统计图另附 PDF，可用于导出。", "",
             "重新生成本报告与图表（不训练、不重新选权重）：", "", "```bash", "cd /home/lichongkai/AFM_DriftCorrection_Exp2", "source scripts/activate_qwen.sh", "python scripts/build_qwen_experiment_report.py", "```", "",
             "评测脚本为 `scripts/evaluate_qwen_for_report.py`：每张图仅做一次模型前向，沿用 `evaluate_loader` 的统一指标与 GT mask，同时保存实际预测，避免为了作图再运行一遍大模型。", ""]
    (root/'实验总结.md').write_text('\n'.join(text))


if __name__ == "__main__":
    main()
