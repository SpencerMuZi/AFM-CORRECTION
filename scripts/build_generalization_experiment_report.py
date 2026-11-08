"""Summarize fixed formal checkpoints; no training, inference or model selection."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afm_exp.dataset import FixedDataset
from afm_exp.model import warp_rows
from afm_qwen.checkpoint import read_state
from afm_qwen.common import atomic_json, data_provenance, sha256
from afm_generalization.common import fingerprint
from scripts.build_qwen_experiment_report import load_training

VARIANTS = ("baseline", "geometry", "robust")
SEEDS = (20261104, 20261105, 20261106)
SPLITS = ("test_id", "test_shape_ood", "test_drift_ood", "test_zero")
SPLIT_CN = {"test_id": "同分布 ID", "test_shape_ood": "形貌 OOD", "test_drift_ood": "漂移 OOD", "test_zero": "零漂移"}
SPLIT_EN = dict(zip(SPLITS, ("ID", "Shape OOD", "Drift OOD", "Zero drift")))
COLORS = dict(baseline="#5874B4", geometry="#D79737", robust="#218C7A", raw="#969BA2")


def macro(report, key):
    return float(np.mean([g[key] for g in report["by_family"].values()]))


def stats(values):
    a = np.asarray(values, dtype=float)
    return dict(mean=float(a.mean()), seed_std=float(a.std(ddof=1)), per_seed=a.tolist())


def pm(value, digits=4):
    return f"{value['mean']:.{digits}f} ± {value['seed_std']:.{digits}f}"


def csv_write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure_save(fig, folder, name, pdf=True):
    fig.savefig(folder / f"{name}.png", dpi=170, facecolor="white", bbox_inches="tight")
    if pdf:
        fig.savefig(folder / f"{name}.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def paired_bootstrap(results, records, split, model, comparator, draws=5000):
    """Pair models by seed; resample seeds jointly and surfaces within family."""
    rng = np.random.default_rng(20261107)
    seed_indices = rng.integers(0, len(SEEDS), (draws, len(SEEDS)))
    metadata = {r["id"]: r for r in records}
    groups = {}
    for i, seed in enumerate(SEEDS):
        ours = results[model][seed]["splits"][split]["samples"]
        other = ({r["id"]: r for r in results[comparator][seed]["splits"][split]["samples"]}
                 if comparator != "raw" else None)
        for row in ours:
            record = metadata[row["id"]]
            value = row["dx_mae_px"] - (other[row["id"]]["dx_mae_px"] if other else row["no_correction_dx_mae_px"])
            groups.setdefault(row["family"], {}).setdefault(record["surface_id"], {}).setdefault(i, []).append(value)
    family_boot, fixed_seed_boot, per_seed = [], [], []
    for family in sorted(groups):
        surfaces = groups[family]
        a = np.array([[np.mean(surfaces[s][i]) for s in sorted(surfaces)] for i in range(len(SEEDS))])
        indexes = rng.integers(0, a.shape[1], (draws, a.shape[1]))
        family_boot.append(a[seed_indices[:, :, None], indexes[:, None, :]].mean((1, 2)))
        fixed_seed_boot.append(a.mean(0)[indexes].mean(1))
        per_seed.append(a.mean(1))
    estimates = np.mean(per_seed, axis=0)
    return dict(model=model, comparator=comparator, mean_delta_px=float(estimates.mean()),
                per_seed_delta_px=estimates.tolist(), seed_std_delta_px=float(estimates.std(ddof=1)),
                joint_seed_surface_ci95_px=np.quantile(np.mean(family_boot, axis=0), [.025, .975]).tolist(),
                fixed_three_models_surface_ci95_px=np.quantile(np.mean(fixed_seed_boot, axis=0), [.025, .975]).tolist(),
                draws=draws,
                method="Paired seed resampling; independent surface clusters WITHIN family; drift variants stay together; families equally weighted",
                limitation="Only three training seeds: joint interval is exploratory; fixed-model interval excludes training-seed uncertainty")


def validate_artifacts(run_root, results, datasets):
    checked = 0
    maxima = dict(dx_mae_px=0., image_rmse_nm=0., cpu_warp_nm=0.)
    for split in SPLITS:
        lookups = {(v, seed): {r["id"]: r for r in results[v][seed]["splits"][split]["samples"]}
                   for v in VARIANTS for seed in SEEDS}
        for record in datasets[split].records:
            with np.load(datasets[split].root / record["npz"], allow_pickle=False) as src:
                raw, target, clean, mask = (src[k].copy() for k in ("raw", "dx", "clean", "valid_mask"))
            for variant in VARIANTS:
                for seed in SEEDS:
                    path = run_root / f"{variant}_seed{seed}" / "evaluation" / split / f"{record['id']}.npz"
                    with np.load(path, allow_pickle=False) as z:
                        dx, corrected = z["dx"].copy(), z["corrected"].copy()
                    assert dx.shape == (180,) and corrected.shape == (180, 384)
                    assert dx.dtype == np.float32 and corrected.dtype == np.float32
                    assert np.isfinite(dx).all() and np.isfinite(corrected).all() and abs(dx.mean()) < 1e-4
                    row = lookups[variant, seed][record["id"]]
                    mae = float(np.abs(dx-target).mean())
                    rmse = float(np.sqrt(np.mean((corrected[mask]-clean[mask])**2)))
                    np.testing.assert_allclose(mae, row["dx_mae_px"], rtol=1e-5, atol=1e-5)
                    np.testing.assert_allclose(rmse, row["image_rmse_nm"], rtol=1e-5, atol=1e-4)
                    warped = warp_rows(torch.from_numpy(raw)[None, None], torch.from_numpy(dx)[None])[0, 0].numpy()
                    np.testing.assert_allclose(corrected, warped, rtol=3e-5, atol=3e-3)
                    maxima["dx_mae_px"] = max(maxima["dx_mae_px"], abs(mae-row["dx_mae_px"]))
                    maxima["image_rmse_nm"] = max(maxima["image_rmse_nm"], abs(rmse-row["image_rmse_nm"]))
                    maxima["cpu_warp_nm"] = max(maxima["cpu_warp_nm"], float(np.max(np.abs(corrected-warped))))
                    checked += 1
    return dict(passed=True, predictions_checked=checked, maxima=maxima,
                optimizer_updates_during_reporting=0, mask="original GT valid_mask",
                checks=["float32/shape/finite/global translation gauge", "metrics match saved predictions", "corrected height is original raw resampled using saved dx"])


def select_examples(results, datasets):
    cases = []
    seed = SEEDS[0]  # Prespecified first seed; do not choose the best-performing seed.
    shape = results["robust"][seed]["splits"]["test_shape_ood"]["samples"]
    median = np.median([r["dx_mae_px"] for r in shape])
    choices = [("test_shape_ood", min(shape, key=lambda r: abs(r["dx_mae_px"]-median)), "Median Shape OOD error"),
               ("test_shape_ood", min(shape, key=lambda r: r["dx_mae_px"]-r["no_correction_dx_mae_px"]), "Largest observed Shape OOD gain vs raw"),
               ("test_shape_ood", max(shape, key=lambda r: r["dx_mae_px"]-r["no_correction_dx_mae_px"]), "Largest observed Shape OOD degradation vs raw")]
    zero = [r for r in results["robust"][seed]["splits"]["test_zero"]["samples"]
            if r["family"] in ("rings", "polygon_mesa", "mixed")]
    choices.append(("test_zero", max(zero, key=lambda r: r["dx_mae_px"]), "Largest zero-drift false correction in held-out shapes"))
    drift = results["robust"][seed]["splits"]["test_drift_ood"]["samples"]
    median = np.median([r["dx_mae_px"] for r in drift])
    choices.append(("test_drift_ood", min(drift, key=lambda r: abs(r["dx_mae_px"]-median)), "Median Drift OOD error"))
    for split, row, reason in choices:
        if any(c["id"] == row["id"] for c in cases):
            continue
        cases.append(dict(split=split, id=row["id"], family=row["family"], seed=seed, reason=reason,
                          figure=f"figures/example_{len(cases)+1:02d}.png"))
    return cases


def figures(training, results, aggregate, datasets, cases, run_root, folder):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
    for variant in VARIANTS:
        for ax, field in zip(axes, ("macro_dx_mae_px", "identity_macro_dx_mae_px", "selection_score")):
            values = []
            for seed in SEEDS:
                vals = {r["optimizer_step"]: r for r in training[variant][seed]["validation"]}
                x = sorted(vals)
                y = [vals[s][field] for s in x]
                ax.plot(x, y, color=COLORS[variant], lw=.7, alpha=.25)
                values.append(y)
            a = np.asarray(values)
            mean, sd = a.mean(0), a.std(0, ddof=1)
            ax.plot(x, mean, color=COLORS[variant], label=variant, lw=2)
            ax.fill_between(x, mean-sd, mean+sd, color=COLORS[variant], alpha=.1)
    for ax, title in zip(axes, ("Validation displacement MAE", "Validation identity MAE", "Checkpoint selection score")):
        ax.set(title=title, xlabel="Optimizer step", ylabel="Pixels")
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle("Formal runs: three seeds; line = mean, shade = sample standard deviation")
    figure_save(fig, folder, "01_validation")

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.4), layout="constrained")
    for ax, split in zip(axes, SPLITS):
        for i, v in enumerate(VARIANTS):
            s = aggregate[v][split]["dx_mae_px"]
            ax.bar(i, s["mean"], yerr=s["seed_std"], color=COLORS[v], capsize=4, width=.65)
        ax.axhline(aggregate["raw"][split]["dx_mae_px"], color=COLORS["raw"], ls="--", label="No correction")
        ax.set_xticks(range(3), VARIANTS, rotation=25)
        ax.set(title=SPLIT_EN[split], ylabel="Family-macro dx MAE (px)")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle("Fixed validation-selected checkpoints; error bars = training-seed SD, not confidence intervals")
    figure_save(fig, folder, "02_test_displacement")

    fig, axes = plt.subplots(1, 4, figsize=(18, 6), layout="constrained")
    rows_all = []
    for ax, split in zip(axes, SPLITS):
        families = sorted(results["baseline"][SEEDS[0]]["splits"][split]["by_family"])
        a = []
        for family in families:
            raw = results["baseline"][SEEDS[0]]["splits"][split]["by_family"][family]["no_correction_dx_mae_px"]
            a.append([raw]+[np.mean([results[v][s]["splits"][split]["by_family"][family]["dx_mae_px"] for s in SEEDS]) for v in VARIANTS])
        rows_all.append((ax, split, families, np.array(a)))
    vmax = max(a.max() for _, _, _, a in rows_all)
    for ax, split, families, a in rows_all:
        im = ax.imshow(a, vmin=0, vmax=vmax, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(4), ["Raw"]+list(VARIANTS), rotation=35, ha="right")
        ax.set_yticks(range(len(families)), families, fontsize=8)
        ax.set_title(SPLIT_EN[split])
        for y in range(a.shape[0]):
            for x in range(4):
                ax.text(x, y, f"{a[y,x]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if a[y,x] > .65*vmax else "#222")
    fig.colorbar(im, ax=axes, label="Mean across three seeds: dx MAE (px)", shrink=.8)
    figure_save(fig, folder, "03_family_errors")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    for i, v in enumerate(VARIANTS):
        for ax, split in zip(axes[:2], ("test_id", "test_shape_ood")):
            s = aggregate[v][split]["predicted_mean_abs_dx_px"]
            ax.bar(i, s["mean"], yerr=s["seed_std"], color=COLORS[v], capsize=4)
            ax.axhline(aggregate["raw"][split]["dx_mae_px"], ls="--", color=COLORS["raw"])
        vals = [training[v][s]["last"]["elapsed_s"]/3600 for s in SEEDS]
        axes[2].bar(i, np.mean(vals), yerr=np.std(vals, ddof=1), color=COLORS[v], capsize=4)
    for ax, title in zip(axes, ("ID motion magnitude (dashed = GT)", "Shape OOD motion magnitude", "Observed training time including validation")):
        ax.set_xticks(range(3), VARIANTS, rotation=20)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Mean absolute predicted dx (px)")
    axes[1].set_ylabel("Mean absolute predicted dx (px)")
    axes[2].set_ylabel("Hours per run")
    figure_save(fig, folder, "04_motion_and_cost")

    for case in cases:
        record = next(r for r in datasets[case["split"]].records if r["id"] == case["id"])
        with np.load(datasets[case["split"]].root/record["npz"], allow_pickle=False) as z:
            clean, raw, target = (z[k].copy() for k in ("clean", "raw", "dx"))
        predictions, metrics = {}, {}
        for v in VARIANTS:
            p = run_root/f"{v}_seed{case['seed']}"/"evaluation"/case["split"]/f"{case['id']}.npz"
            with np.load(p, allow_pickle=False) as z:
                predictions[v] = {k: z[k].copy() for k in ("dx", "corrected")}
            metrics[v] = next(r for r in results[v][case["seed"]]["splits"][case["split"]]["samples"] if r["id"] == case["id"])
        images = [clean, raw]+[predictions[v]["corrected"] for v in VARIANTS]
        lo, hi = min(float(a.min()) for a in images), max(float(a.max()) for a in images)
        fig = plt.figure(figsize=(15.8, 10.2), layout="constrained")
        grid = fig.add_gridspec(2, 6, width_ratios=[1]*5+[.07], height_ratios=[3.2, 1])
        titles = ["Clean GT\nReference only", f"Observed raw\ndx MAE {metrics['robust']['no_correction_dx_mae_px']:.3f} px"]
        titles += [f"{v}\ndx MAE {metrics[v]['dx_mae_px']:.3f} px\nRMSE {metrics[v]['image_rmse_nm']:.3f} nm" for v in VARIANTS]
        for i, (a, title) in enumerate(zip(images, titles)):
            ax = fig.add_subplot(grid[0, i])
            im = ax.imshow(a, origin="upper", extent=(-.5, 383.5, 987.25, -2.75), aspect="equal",
                           cmap="afmhot", vmin=lo, vmax=hi, interpolation="nearest")
            ax.set(title=title, xlabel="x (nm)")
            ax.title.set_fontsize(10)
            if i == 0:
                ax.set_ylabel("y (nm)")
            else:
                ax.tick_params(labelleft=False)
        fig.colorbar(im, cax=fig.add_subplot(grid[0, 5]), label="Height (nm), shared scale")
        ax = fig.add_subplot(grid[1, :5])
        ax.plot(target, color="#222", lw=2, label="GT dx")
        ax.axhline(0, color=COLORS["raw"], ls="--", lw=.8, label="No correction")
        for v in VARIANTS:
            ax.plot(predictions[v]["dx"], color=COLORS[v], label=v)
        ax.set(xlabel="Original scan row", ylabel="dx (original x pixels)")
        ax.legend(ncol=5, frameon=False)
        ax.grid(alpha=.2)
        fig.suptitle(f"Seed {case['seed']} | {case['id']}\n{case['reason']}", fontsize=12)
        figure_save(fig, folder, Path(case["figure"]).stem, pdf=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", type=Path, default=ROOT/"runs/generalization_v3/formal")
    ap.add_argument("--data", type=Path, default=ROOT/"data")
    ap.add_argument("--output", type=Path, default=ROOT/"reports/qwen/formal_results_20261107")
    args = ap.parse_args()
    torch.set_num_threads(4)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                         "axes.spines.right":False, "pdf.fonttype":42})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"figures").mkdir(exist_ok=True)
    training, results = {}, {}
    _, provenance = data_provenance(args.data)
    sources = {}
    for v in VARIANTS:
        training[v], results[v] = {}, {}
        for seed in SEEDS:
            run = args.run_root/f"{v}_seed{seed}"
            state = read_state(run/"last")
            assert state["step"] == 20000 and state["samples_seen"] == 160000 and state["skipped_updates"] == 0
            assert fingerprint(state["config"], provenance)[0] == state["fingerprint"]
            t = load_training(run)
            assert t["best_score"] == min(r["selection_score"] for r in t["validation"])
            r = json.loads((run/"evaluation/all_metrics.json").read_text())
            assert set(r["splits"]) == set(SPLITS) and "inference" in r and r["step"] == t["best_step"]
            assert Path(r["checkpoint"]).resolve() == (run/"best").resolve()
            for split in SPLITS:
                assert r["splits"][split]["manifest_sha256"] == sha256(args.data/"manifests"/f"{split}.jsonl")
            training[v][seed], results[v][seed] = t, r
            sources[f"{v}_seed{seed}"] = dict(evaluation_sha256=sha256(run/"evaluation/all_metrics.json"),
                training_fingerprint=state["fingerprint"], best_checkpoint=str((run/"best").resolve()),
                best_weights_sha256=sha256(run/"best/new_modules.pt"))
    datasets = {split: FixedDataset(args.data, split) for split in SPLITS}
    aggregate = {v: {} for v in VARIANTS}
    aggregate["raw"] = {}
    metric_rows, family_rows = [], []
    fields = dict(dx_mae_px="macro_dx_mae_px", image_rmse_nm="image_rmse_nm", geometry_rmse_nm="geometry_rmse_nm",
                  oracle_geometry_rmse_nm="oracle_geometry_rmse_nm", rq_absolute_error_nm="rq_absolute_error_nm",
                  dx_nonaffine_mae_px="dx_nonaffine_mae_px", dx_shear_error_across_scan_px="dx_shear_error_across_scan_px",
                  failure_rate_over_2px="failure_rate_over_2px", predicted_mean_abs_dx_px="macro_predicted_mean_abs_dx_px")
    for split in SPLITS:
        reference = results["baseline"][SEEDS[0]]["splits"][split]
        expected_ids = {r["id"] for r in datasets[split].records}
        aggregate["raw"][split] = dict(dx_mae_px=macro(reference, "no_correction_dx_mae_px"),
                                       image_rmse_nm=macro(reference, "no_correction_image_rmse_nm"))
        for v in VARIANTS:
            group = {}
            for output, key in fields.items():
                values = []
                for seed in SEEDS:
                    report = results[v][seed]["splits"][split]
                    assert {r["id"] for r in report["samples"]} == expected_ids
                    values.append(float(report[key]) if key in report else macro(report, key))
                group[output] = stats(values)
            raw = aggregate["raw"][split]["dx_mae_px"]
            group["improvement_vs_raw_pct"] = 100*(1-group["dx_mae_px"]["mean"]/raw) if raw else None
            aggregate[v][split] = group
            for seed in SEEDS:
                row = dict(model=v, seed=seed, split=split, best_step=training[v][seed]["best_step"])
                for output, key in fields.items():
                    r = results[v][seed]["splits"][split]
                    row[output] = float(r[key]) if key in r else macro(r, key)
                metric_rows.append(row)
            for family in sorted(reference["by_family"]):
                s = stats([results[v][seed]["splits"][split]["by_family"][family]["dx_mae_px"] for seed in SEEDS])
                family_rows.append(dict(split=split, family=family, model=v, mean_dx_mae_px=s["mean"],
                    seed_std_dx_mae_px=s["seed_std"], raw_dx_mae_px=reference["by_family"][family]["no_correction_dx_mae_px"]))
    print(f"Checking {sum(len(ds) for ds in datasets.values())*len(VARIANTS)*len(SEEDS):,} saved predictions against original heights and masks...", flush=True)
    artifact = validate_artifacts(args.run_root, results, datasets)
    paired = {split: {f"{v}_minus_{other}": paired_bootstrap(results, datasets[split].records, split, v, other)
                     for v, other in (("robust", "geometry"), ("robust", "baseline"), ("robust", "raw"), ("geometry", "baseline"))}
              for split in SPLITS}
    cases = select_examples(results, datasets)
    acceptance = dict(
        shape_ood_raw_improvement_at_least_10pct=aggregate["robust"]["test_shape_ood"]["improvement_vs_raw_pct"] >= 10,
        shape_ood_better_than_geometry=aggregate["robust"]["test_shape_ood"]["dx_mae_px"]["mean"] < aggregate["geometry"]["test_shape_ood"]["dx_mae_px"]["mean"],
        zero_mae_at_most_0p2px=aggregate["robust"]["test_zero"]["dx_mae_px"]["mean"] <= .2,
        id_no_more_than_10pct_regression_vs_geometry=aggregate["robust"]["test_id"]["dx_mae_px"]["mean"] <= 1.1*aggregate["geometry"]["test_id"]["dx_mae_px"]["mean"],
        drift_ood_no_more_than_10pct_regression_vs_geometry=aggregate["robust"]["test_drift_ood"]["dx_mae_px"]["mean"] <= 1.1*aggregate["geometry"]["test_drift_ood"]["dx_mae_px"]["mean"])
    acceptance["all_passed"] = all(acceptance.values())
    analysis = dict(stage="formal", seeds=list(SEEDS), models=list(VARIANTS), aggregate=aggregate, paired=paired,
                    acceptance=acceptance, sources=sources, artifact_validation=artifact, selected_examples=cases,
                    training=training, evaluation_date="2026-11-07", no_training_or_checkpoint_reselection=True)
    atomic_json(analysis, args.output/"analysis.json")
    atomic_json(artifact, args.output/"artifact_validation.json")
    atomic_json(cases, args.output/"selected_examples.json")
    csv_write(args.output/"metrics_by_seed.csv", metric_rows)
    csv_write(args.output/"family_metrics.csv", family_rows)
    print("Building report figures...", flush=True)
    figures(training, results, aggregate, datasets, cases, args.run_root, args.output/"figures")
    write_markdown(args.output, args.run_root, training, results, aggregate, family_rows, paired, cases, acceptance, artifact, args.data)
    print(args.output/"实验总结.md", flush=True)


def write_markdown(folder, run_root, training, results, a, family_rows, paired, cases, acceptance, artifact, data_root=ROOT/"data"):
    # Report exact observations; do not infer unseen-morphology success from val.
    robust = a["robust"]
    raw_shape = a["raw"]["test_shape_ood"]["dx_mae_px"]
    shape = robust["test_shape_ood"]["dx_mae_px"]["mean"]
    shape_vs_geometry = 100*(1-shape/a["geometry"]["test_shape_ood"]["dx_mae_px"]["mean"])
    id_gain = robust["test_id"]["improvement_vs_raw_pct"]
    drift_gain = robust["test_drift_ood"]["improvement_vs_raw_pct"]
    shape_conclusion = ("在原固定形貌 OOD 集上优于不纠偏" if shape < raw_shape else "在原固定形貌 OOD 集上仍未优于不纠偏")
    lines = ["# AFM 横向漂移纠偏：第三轮正式实验总结", "", "总结日期：2026-11-07。工程：`AFM_DriftCorrection_Exp2`。", "",
        "## 结论", "",
        f"九次正式训练全部完成：baseline、geometry、robust 各三个种子，均为 20,000 次有效更新、160,000 个主样本。**robust {shape_conclusion}；不能仅凭验证集改善宣称未知形貌泛化成功。**", "",
        f"robust 的形貌 OOD dx MAE 为 **{pm(robust['test_shape_ood']['dx_mae_px'])} px**，不纠偏为 **{raw_shape:.4f} px**；相对 geometry 的误差降幅为 **{shape_vs_geometry:+.2f}%**。ID 与漂移 OOD 相对不纠偏的误差降幅分别为 **{id_gain:+.2f}%、{drift_gain:+.2f}%**。零漂移误改为 **{pm(robust['test_zero']['dx_mae_px'])} px**。", "",
        "这里的 ± 是三个训练种子的样本标准差，不是置信区间。本轮三组都是数值小网络；没有正式训练 Qwen Frozen/LoRA，因此不能把结果写成大模型微调带来的收益。", "",
        "## 1. 完成情况与方法", "",
        "本次按已有 val 规则固定 best checkpoint 后补做四个测试划分评测，没有继续训练、改损失、改评分 mask 或重选权重。训练源码/配置/数据指纹和测试清单哈希已核对。", "",
        "| 组别 | 主干 | 增强和约束 | 可训练参数 |", "|---|---|---|---:|",
        f"| baseline | context encoder、learned matching、半径8、三阶段 | 无新增增强/正则 | {training['baseline'][SEEDS[0]]['trainable_parameters']:,} |",
        f"| geometry | row encoder、学习+固定导数匹配、半径24、三阶段 | 无新增增强/正则 | {training['geometry'][SEEDS[0]]['trainable_parameters']:,} |",
        f"| robust | 与 geometry 相同 | 形貌随机化、多间距差分、identity、反射等变、成对漂移监督 | {training['robust'][SEEDS[0]]['trainable_parameters']:,} |", "",
        "统一使用 BF16、AdamW、新模块学习率3e-4、warmup 200步、cosine、micro batch 4/累积2，有效 batch=8；每500步验证。选权重分数固定为 `val_macro_dx_mae_px + 0.5 × val_identity_macro_dx_mae_px`。", "",
        "输入为180×384、x=1 nm/y=5.5 nm 的浮点高度。输出完整逐行 dx，只固定整体平移，不去线性剪切；校正图来自原始带噪 raw 的重采样，不生成高度或逐行平坦化。", "",
        "robust 每次训练另有117,000个额外视图，总计277,000个主/额外视图；其余组为160,000。主样本与更新预算相同，计算量不相同。增强与多项约束是组合实验，缺少 aug-only/regularized-only 正式组，不能将效果归因于某一项。", "",
        "| 组别 | 种子 | 完成步 | best步 | val dx MAE | val identity | 选择分数 | 总训练h | 峰值GiB |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in VARIANTS:
        for seed in SEEDS:
            t = training[v][seed]; val = t["selected_validation"]; last = t["last"]
            lines.append(f"| {v} | {seed} | {last['step']:,} | {t['best_step']:,} | {val['macro_dx_mae_px']:.4f} | {val['identity_macro_dx_mae_px']:.4f} | {t['best_score']:.4f} | {last['elapsed_s']/3600:.3f} | {last['peak_allocated_gib']:.3f} |")
    lines += ["", "全部训练的 skipped_updates=0。墙钟取完整20,000步 last，包含验证；不以 best 的较早步数截断。baseline 的不同种子验证表现差异明显，应保留全部种子。", "",
        "| 组别 | 单次训练h（均值±种子SD） | 单图推理ms（均值±跨模型SD） |", "|---|---:|---:|"]
    for v in VARIANTS:
        hours = stats([training[v][s]["last"]["elapsed_s"]/3600 for s in SEEDS])
        latency = stats([results[v][s]["inference"]["median_single_image_ms"] for s in SEEDS])
        lines.append(f"| {v} | {pm(hours,3)} | {pm(latency,2)} |")
    total_hours = sum(training[v][s]["last"]["elapsed_s"]/3600 for v in VARIANTS for s in SEEDS)
    cost_ratio = np.mean([training["robust"][s]["last"]["elapsed_s"] for s in SEEDS])/np.mean([training["geometry"][s]["last"]["elapsed_s"] for s in SEEDS])
    lines += ["", f"九次模型训练墙钟累计 **{total_hours:.3f} h**，是各任务用时之和，不等于多卡并行时的实际等待时长。robust 相对 geometry 的平均训练用时约 **{cost_ratio:.2f}倍**。推理每个模型预热3次、计时10次同步前向，表中先取单模型中位数，再汇总三个模型；GPU非独占，不能把差异全部归因于架构。", "",
        "![验证曲线](figures/01_validation.png)", "", "## 2. 四个测试划分", "",
        "所有 dx 指标均为按形貌族等权的宏平均，单位原始快轴 px，越低越好。每个种子在同一测试集上评测；不能把三个种子的重复图像当作三倍独立测试表面。", "",
        "| 划分 | 图像/独立表面 | 不纠偏 | baseline | geometry | robust | robust对不纠偏改善 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for split in SPLITS:
        r = results["baseline"][SEEDS[0]]["splits"][split]
        n = len(r["samples"])
        # Counts follow the frozen manifests, not a guessed image/cluster ratio.
        ds = FixedDataset(data_root, split)
        surfaces = len({record["surface_id"] for record in ds.records})
        gain = robust[split]["improvement_vs_raw_pct"]
        lines.append(f"| {SPLIT_CN[split]} | {n}/{surfaces} | {a['raw'][split]['dx_mae_px']:.4f} | {pm(a['baseline'][split]['dx_mae_px'])} | {pm(a['geometry'][split]['dx_mae_px'])} | {pm(robust[split]['dx_mae_px'])} | {gain:+.2f}% |" if gain is not None else
                     f"| {SPLIT_CN[split]} | {n}/{surfaces} | 0.0000 | {pm(a['baseline'][split]['dx_mae_px'])} | {pm(a['geometry'][split]['dx_mae_px'])} | {pm(robust[split]['dx_mae_px'])} | — |")
    lines += ["", "正的改善百分比表示误差下降，负值表示退步；零漂移的0基线不能计算相对改善。", "",
        "![测试位移误差](figures/02_test_displacement.png)", "", "### 每个种子的位移误差", "",
        "| 组别/种子 | ID | 形貌 OOD | 漂移 OOD | 零漂移 |", "|---|---:|---:|---:|---:|"]
    for v in VARIANTS:
        for seed in SEEDS:
            lines.append(f"| {v}/{seed} | "+" | ".join(f"{results[v][seed]['splits'][s]['macro_dx_mae_px']:.4f}" for s in SPLITS)+" |")
    lines += ["", "### 形貌族留出的具体表现", "",
        "训练未调用 rings/polygon_mesa/mixed 生成器，未加入 jump/chirp/piecewise 漂移标签。但连续随机纹理可能产生相似局部轮廓，因此这里是生成器族留出，不是保证完全无几何重叠。", "",
        "| 形貌 OOD族 | 不纠偏 | baseline | geometry | robust |", "|---|---:|---:|---:|---:|"]
    families = sorted(results["baseline"][SEEDS[0]]["splits"]["test_shape_ood"]["by_family"])
    for family in families:
        raw = results["baseline"][SEEDS[0]]["splits"]["test_shape_ood"]["by_family"][family]["no_correction_dx_mae_px"]
        cells = [pm(stats([results[v][s]["splits"]["test_shape_ood"]["by_family"][family]["dx_mae_px"] for s in SEEDS])) for v in VARIANTS]
        lines.append(f"| {family} | {raw:.4f} | "+" | ".join(cells)+" |")
    shape_gains = {}
    for family in families:
        observed = np.mean([results["robust"][s]["splits"]["test_shape_ood"]["by_family"][family]["dx_mae_px"] for s in SEEDS])
        raw = results["robust"][SEEDS[0]]["splits"]["test_shape_ood"]["by_family"][family]["no_correction_dx_mae_px"]
        shape_gains[family] = 100*(1-observed/raw)
    lines += ["", f"形貌留出失败主要集中在 **polygon_mesa**：其 MAE 相对不纠偏增加 {-shape_gains['polygon_mesa']:.2f}%；mixed 和 rings 则分别改善 {shape_gains['mixed']:.2f}% 和 {shape_gains['rings']:.2f}%。所以当前结果不是所有未知形貌均失效，也不能用部分形貌的改善掩盖总体未达目标。", "",
        "### 零漂移误改在未见形貌上的集中程度", "",
        "将 test_zero 按训练形貌族与留出形貌族分开，各自对 family 等权；两组分别为32幅、12幅独立表面。", "",
        "| 模型 | 训练过的8族零漂移MAE px | 留出的3族零漂移MAE px |", "|---|---:|---:|"]
    zero_subgroups = {}
    for v in VARIANTS:
        zero_subgroups[v] = {}
        for label in ("seen", "heldout"):
            values = []
            for seed in SEEDS:
                by = results[v][seed]["splits"]["test_zero"]["by_family"]
                chosen = [f for f in by if (f in families) == (label == "heldout")]
                values.append(np.mean([by[f]["dx_mae_px"] for f in chosen]))
            zero_subgroups[v][label] = stats(values)
        lines.append(f"| {v} | {pm(zero_subgroups[v]['seen'])} | {pm(zero_subgroups[v]['heldout'])} |")
    polygon_zero = np.mean([results["robust"][s]["splits"]["test_zero"]["by_family"]["polygon_mesa"]["dx_mae_px"] for s in SEEDS])
    lines += ["", f"robust 在零漂移 polygon_mesa 上仍错误施加平均 **{polygon_zero:.4f} px** 位移。这与形貌先验/匹配证据混淆的解释相容，但本轮消融不足以确定唯一原因。低 val identity 主要反映训练形貌族上的行为，未自动转化成未知形貌的安全纠偏。", "",
        "![全部形貌族误差](figures/03_family_errors.png)", "", "## 3. 误差结构、图像与高度保持", "",
        "先检验完整 dx，再辅助观察图像 RMSE。几何 RMSE 来自无噪 geometry_raw；Oracle 是已知 GT 位移的插值参考，绝非网络输出。所有指标沿用原 GT valid_mask。", "",
        "| 划分 | 不纠偏图像RMSE nm | robust图像RMSE nm | robust几何RMSE nm | Oracle几何RMSE nm | robust Rq绝对偏差 nm |", "|---|---:|---:|---:|---:|---:|"]
    for split in SPLITS:
        lines.append(f"| {SPLIT_CN[split]} | {a['raw'][split]['image_rmse_nm']:.4f} | {pm(robust[split]['image_rmse_nm'])} | {pm(robust[split]['geometry_rmse_nm'])} | {robust[split]['oracle_geometry_rmse_nm']['mean']:.4f} | {pm(robust[split]['rq_absolute_error_nm'])} |")
    zero_change = 100*(robust["test_zero"]["image_rmse_nm"]["mean"]/a["raw"]["test_zero"]["image_rmse_nm"]-1)
    lines += ["", f"零漂移图像 RMSE 相对原 raw 变化 **{zero_change:+.1f}%**；该项应与零漂移 dx 误改共同判断。其他划分图像更平滑也不能单独作为几何纠偏证据。", "",
        "| 划分 | robust非线性dx误差 px | robust剪切端点差误差 px | 逐图MAE>2px比例（形貌宏平均） | 预测/GT平均幅值 |", "|---|---:|---:|---:|---:|"]
    for split in SPLITS:
        gt = a["raw"][split]["dx_mae_px"]
        ratio = f"{100*robust[split]['predicted_mean_abs_dx_px']['mean']/gt:.1f}%" if gt else "—"
        lines.append(f"| {SPLIT_CN[split]} | {pm(robust[split]['dx_nonaffine_mae_px'])} | {pm(robust[split]['dx_shear_error_across_scan_px'])} | {100*robust[split]['failure_rate_over_2px']['mean']:.1f}% | {ratio} |")
    lines += ["", "幅值接近GT不等于位移曲线正确；明显偏低则提示不足纠偏。非线性指标只用于诊断，最终纠偏仍使用包含线性项的完整预测。", "",
        "![预测幅值和训练成本](figures/04_motion_and_cost.png)", "", "## 4. 成对不确定性", "",
        "先按相同训练种子配对，再联合重采样种子和形貌族内独立 clean surface，保持同一表面的两条漂移成簇，5,000次。下表为 dx MAE 差值，负值有利于 robust。只有三个种子，联合区间是探索性不确定性描述，不是强显著性证明；另提供固定三个模型、仅重采样表面的条件区间于 analysis.json。", "",
        "| 划分 | robust−geometry px [联合95%区间] | robust−不纠偏 px [联合95%区间] |", "|---|---:|---:|"]
    for split in SPLITS:
        cells = []
        for comparator in ("geometry", "raw"):
            r = paired[split][f"robust_minus_{comparator}"]
            lo, hi = r["joint_seed_surface_ci95_px"]
            cells.append(f"{r['mean_delta_px']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        lines.append(f"| {SPLIT_CN[split]} | "+" | ".join(cells)+" |")
    lines += ["", "robust 相对 geometry 的漂移OOD联合区间跨过0，当前三个种子还不能说明该项有稳定优势。形貌OOD相对不纠偏的区间也跨过0，结果不支持宣称超过不纠偏；其点估计还略差。", "",
        "## 5. 预先建议的工程目标是否达到", "",
        "以下为实验前方案中的候选目标，依据三个种子的均值检查；没有为通过目标而重新选择 seed、checkpoint 或评分区域。", "",
        "| 工程目标 | 结果 |", "|---|---|",
        f"| 形貌OOD相对不纠偏改善至少10% | {'达到' if acceptance['shape_ood_raw_improvement_at_least_10pct'] else '未达到'}（{robust['test_shape_ood']['improvement_vs_raw_pct']:+.2f}%） |",
        f"| 形貌OOD优于本轮geometry | {'达到' if acceptance['shape_ood_better_than_geometry'] else '未达到'} |",
        f"| 零漂移MAE≤0.2px | {'达到' if acceptance['zero_mae_at_most_0p2px'] else '未达到'}（{robust['test_zero']['dx_mae_px']['mean']:.4f}px） |",
        f"| ID相对geometry退步不超过10% | {'达到' if acceptance['id_no_more_than_10pct_regression_vs_geometry'] else '未达到'} |",
        f"| 漂移OOD相对geometry退步不超过10% | {'达到' if acceptance['drift_ood_no_more_than_10pct_regression_vs_geometry'] else '未达到'} |", "",
        f"整体判断：**{'全部达到候选目标' if acceptance['all_passed'] else '未全部达到候选目标'}**。", "",
        "## 6. 纠偏前后案例", "",
        "示例统一使用首个种子20261104，不依据测试排名选择种子。按中位难度、观察到的最好/最坏变化和零漂移误改选择；选择规则写入 selected_examples.json，仅用于解释，不用于选权重或估计总体效果。每幅图共享高度色标，按真实物理纵横比显示，附完整GT/预测dx曲线。", ""]
    for i, case in enumerate(cases, 1):
        lines += [f"### 案例{i}：{case['id']}", "", f"选择规则：{case['reason']}。", "", f"![案例{i}]({case['figure']})", ""]
    lines += ["## 7. 对前一轮Qwen结论的补充与后续建议", "",
        "前一轮Qwen预实验只有1,000步，本轮为20,000步且架构/目标/增强不同。本轮可说明数值几何模型在更长预算下获得了相应任务能力，不能用这次结果单独证明‘大模型一定无效’或‘新Qwen微调已成功’。正式 Frozen/LoRA 残差组尚未运行。", "",
        "当前优先根据上述形貌OOD与零漂移结果定位失败族，保留不纠偏作为实际决策对照。若候选目标未全部达到，应避免直接把 robust 描述为可靠的任意形貌纠偏器。下一轮先用内部族留出或新冻结审计集验证方案，再决定是否投入Qwen残差实验；不要继续对本轮已观察测试集做反复调参。", "",
        "若拆分原因，新增 aug-only、regularized-only 及同额外视图/计算预算对照，才能区分形貌随机化、成对监督和额外计算的贡献。当前 geometry 相对 baseline 同时改变encoder、匹配、搜索半径和参数量，也不构成单因素消融。", "",
        "单幅未知形貌的天然弯曲/倾斜与漂移可能不可辨识，无纹理或周期区域尤其困难。真实AFM迁移应纳入重复帧、正交扫描或独立参考；本轮全部为既有合成生成器的数据，原test已被历史诊断使用，不能称盲测。本次没有新增真实数据或新冻结审计结果。", "",
        "## 8. 复现与文件", "",
        f"已核对 **{artifact['predictions_checked']:,}** 组保存的 dx/校正高度，确认原始高度重采样、原GT mask和评测数值在数值容差内一致。保存预测重算dx MAE的最大差为 {artifact['maxima']['dx_mae_px']:.3g} px；独立CPU重采样与GPU保存高度的最大差为 {artifact['maxima']['cpu_warp_nm']:.3g} nm。汇总过程中 optimizer 更新数为0。", "",
        "- [机器可读汇总、成对区间、训练记录与来源哈希](analysis.json)",
        "- [逐种子/划分完整指标](metrics_by_seed.csv)", "- [逐形貌族指标](family_metrics.csv)",
        "- [预测数组与原始高度独立校验](artifact_validation.json)", "- [可视化样本选择规则](selected_examples.json)",
        f"- [各次正式训练、best/last与逐图评测]({os.path.relpath(run_root, folder)})", "",
        "重新生成汇总（不训练、不重新推理、不改变best）：", "", "```bash", "cd /home/lichongkai/AFM_DriftCorrection_Exp2", "source scripts/activate_qwen.sh", "python scripts/build_generalization_experiment_report.py", "```", ""]
    (folder/"实验总结.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
