"""Summarize all fixed DINO checkpoints and two test suites, without inference."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from afm_exp.dataset import FixedDataset
from afm_exp.model import warp_rows
from afm_qwen.common import atomic_json, data_provenance, sha256, seed_all
from afm_qwen.checkpoint import read_state
from afm_dino.common import fingerprint
from afm_dino.model import DinoCorrector
from scripts.make_dino_configs import VARIANTS, SEEDS
from scripts.build_generalization_experiment_report import paired_bootstrap, stats, pm

SPLITS = ("test_id", "test_shape_ood", "test_drift_ood", "test_zero")
SPLIT_CN = dict(zip(SPLITS, ("同分布ID", "形貌OOD", "漂移OOD", "零漂移")))
SPLIT_EN = dict(zip(SPLITS, ("ID", "Shape OOD", "Drift OOD", "Zero drift")))
COLORS = dict(numeric="#687681", random_frozen="#DA9C4A", frozen="#4C78BB", random_finetune="#C8768A", finetune="#218A74")
LABELS = dict(numeric="Numeric", random_frozen="Rand frozen", frozen="DINO frozen", random_finetune="Rand tuned", finetune="DINO tuned")
COMPARISONS = (("frozen", "random_frozen"), ("finetune", "random_finetune"), ("finetune", "frozen"),
               ("frozen", "numeric"), ("finetune", "numeric"), ("frozen", "raw"), ("finetune", "raw"))
METRICS = dict(dx_mae_px="macro_dx_mae_px", image_rmse_nm="image_rmse_nm", geometry_rmse_nm="geometry_rmse_nm",
               oracle_geometry_rmse_nm="oracle_geometry_rmse_nm", rq_absolute_error_nm="rq_absolute_error_nm",
               nonaffine_mae_px="dx_nonaffine_mae_px", shear_error_px="dx_shear_error_across_scan_px",
               failure_rate_over_2px="failure_rate_over_2px", predicted_abs_dx_px="macro_predicted_mean_abs_dx_px",
               family_median_dx_px="dx_median_px", family_p90_dx_px="dx_p90_px")


def macro(report, field):
    return float(report[field]) if field in report else float(np.mean([g[field] for g in report["by_family"].values()]))


def csv_write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def savefig(fig, folder, name, pdf=True):
    fig.savefig(folder/f"{name}.png", dpi=170, bbox_inches="tight", facecolor="white")
    if pdf:fig.savefig(folder/f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def training_record(run):
    last, best = read_state(run/"last"), read_state(run/"best")
    assert (last["step"], last["samples_seen"], last["auxiliary_samples"], last["skipped_updates"]) == (20000,160000,117000,0)
    _, provenance = data_provenance(ROOT/"data")
    assert fingerprint(last["config"],provenance)[0] == last["fingerprint"]
    vals = {}
    for p in sorted(run.glob("validation_*.json")):
        row = json.loads(p.read_text())
        if row["optimizer_step"] <= last["step"]:vals[row["optimizer_step"]] = row
    selected = vals[best["step"]]
    assert best["best_score"] == min(v["selection_score"] for v in vals.values())
    env = json.loads((run/"environment.json").read_text())
    fields = ("macro_dx_mae_px", "identity_macro_dx_mae_px", "selection_score", "optimizer_step", "predicted_to_gt_amplitude_ratio")
    return dict(config=last["config"], best_step=best["step"], best_score=best["best_score"],
                best_checkpoint=str((run/"best").resolve()),
                last={k:last[k] for k in ("step","samples_seen","auxiliary_samples","skipped_updates","elapsed_s","peak_allocated_gib")},
                selected_validation={k:selected[k] for k in fields},
                validation=[{k:vals[s][k] for k in fields} for s in sorted(vals)],
                parameters=env["parameters"], fingerprint=last["fingerprint"],
                new_modules_sha256=sha256(run/"best/new_modules.pt"),
                dino_trainable_sha256=sha256(run/"best/dino_trainable.pt"))


def summarize(results, datasets):
    agg={v:{} for v in VARIANTS};agg["raw"]={}
    rows=[];families=[];zero={};drift=[]
    for split in SPLITS:
        ref=results["numeric"][SEEDS[0]]["splits"][split]
        agg["raw"][split]=dict(dx_mae_px=macro(ref,"no_correction_dx_mae_px"),image_rmse_nm=macro(ref,"no_correction_image_rmse_nm"))
        ids={r["id"] for r in datasets[split].records}
        for v in VARIANTS:
            a={name:stats([macro(results[v][s]["splits"][split],field) for s in SEEDS]) for name,field in METRICS.items()}
            raw=agg["raw"][split]["dx_mae_px"]
            a["gain_vs_raw_pct"]=100*(1-a["dx_mae_px"]["mean"]/raw) if raw else None
            agg[v][split]=a
            for s in SEEDS:
                r=results[v][s]["splits"][split]
                assert {row["id"] for row in r["samples"]}==ids
                for field in ("no_correction_dx_mae_px","no_correction_image_rmse_nm"):
                    assert macro(r,field)==macro(ref,field)
                for field in METRICS.values():
                    if field in r:
                        family_field=field.removeprefix("macro_")
                        np.testing.assert_allclose(r[field],np.mean([g[family_field] for g in r["by_family"].values()]),atol=1e-8)
                rows.append(dict(model=v,seed=s,split=split,**{name:macro(r,field) for name,field in METRICS.items()}))
            for family in sorted(ref["by_family"]):
                value=stats([results[v][s]["splits"][split]["by_family"][family]["dx_mae_px"] for s in SEEDS])
                families.append(dict(split=split,family=family,model=v,dx_mae_px=value["mean"],seed_std=value["seed_std"],
                                     raw_dx_mae_px=ref["by_family"][family]["no_correction_dx_mae_px"]))
    heldout={"rings","polygon_mesa","mixed"}
    for v in VARIANTS:
        zero[v]={}
        for label in ("seen","heldout"):
            values=[]
            for s in SEEDS:
                by=results[v][s]["splits"]["test_zero"]["by_family"]
                values.append(np.mean([g["dx_mae_px"] for f,g in by.items() if (f in heldout)==(label=="heldout")]))
            zero[v][label]=stats(values)
    metadata={r["id"]:r for r in datasets["test_drift_ood"].records}
    for kind in sorted({r["drift_kind"] for r in metadata.values()}):
        for v in VARIANTS:
            errors=[];raw=[]
            for s in SEEDS:
                groups={};base={}
                for row in results[v][s]["splits"]["test_drift_ood"]["samples"]:
                    if metadata[row["id"]]["drift_kind"]==kind:
                        groups.setdefault(row["family"],[]).append(row["dx_mae_px"])
                        base.setdefault(row["family"],[]).append(row["no_correction_dx_mae_px"])
                errors.append(np.mean([np.mean(a) for a in groups.values()]))
                raw.append(np.mean([np.mean(a) for a in base.values()]))
            drift.append(dict(drift_kind=kind,model=v,dx_mae_px=float(np.mean(errors)),seed_std=float(np.std(errors,ddof=1)),
                              raw_dx_mae_px=float(np.mean(raw)),families=len(groups)))
    return dict(aggregate=agg,zero_subgroups=zero),rows,families,drift


def validate_predictions(run_root, results, datasets, evaluation):
    n=0;maximum=dict(mae_px=0.,image_rmse_nm=0.,cpu_warp_nm=0.)
    for split in SPLITS:
        lookup={(v,s):{r["id"]:r for r in results[v][s]["splits"][split]["samples"]} for v in VARIANTS for s in SEEDS}
        for rec in datasets[split].records:
            with np.load(datasets[split].root/rec["npz"],allow_pickle=False) as z:
                raw,target,clean,mask=(z[k].copy() for k in ("raw","dx","clean","valid_mask"))
            for v in VARIANTS:
                for s in SEEDS:
                    with np.load(run_root/f"{v}_seed{s}"/evaluation/split/f"{rec['id']}.npz",allow_pickle=False) as z:
                        dx,corrected=z["dx"].copy(),z["corrected"].copy()
                    assert dx.shape==(180,) and corrected.shape==(180,384) and dx.dtype==np.float32 and corrected.dtype==np.float32
                    assert np.isfinite(dx).all() and np.isfinite(corrected).all() and abs(dx.mean())<1e-4
                    row=lookup[v,s][rec["id"]]
                    mae=float(np.abs(dx-target).mean());rmse=float(np.sqrt(np.mean((corrected[mask]-clean[mask])**2)))
                    np.testing.assert_allclose(mae,row["dx_mae_px"],atol=1e-5,rtol=1e-5)
                    np.testing.assert_allclose(rmse,row["image_rmse_nm"],atol=1e-4,rtol=1e-5)
                    expected=warp_rows(torch.from_numpy(raw)[None,None],torch.from_numpy(dx)[None])[0,0].numpy()
                    np.testing.assert_allclose(corrected,expected,atol=3e-3,rtol=3e-5)
                    maximum["mae_px"]=max(maximum["mae_px"],abs(mae-row["dx_mae_px"]))
                    maximum["image_rmse_nm"]=max(maximum["image_rmse_nm"],abs(rmse-row["image_rmse_nm"]))
                    maximum["cpu_warp_nm"]=max(maximum["cpu_warp_nm"],float(np.max(np.abs(corrected-expected))))
                    n+=1
    return dict(passed=True,predictions_checked=n,maxima=maximum,
                checks=["finite float32 dimensions and displacement gauge","original GT valid_mask metrics","saved corrected height equals original raw warp within CPU/GPU numerical tolerance"])


def parameter_changes(training, run_root):
    result={}
    for v in VARIANTS:
        result[v]={}
        for s in SEEDS:
            updates=torch.load(run_root/f"{v}_seed{s}/best/dino_trainable.pt",map_location="cpu",weights_only=True)
            if v in ("finetune","random_finetune"):
                seed_all(s);model=DinoCorrector(training[v][s]["config"]["model"],"cpu")
                initial=dict(model.backbone.named_parameters())
                assert set(updates)=={name for name,p in initial.items() if p.requires_grad}
                delta=sum(float((updates[name]-initial[name].detach()).square().sum()) for name in updates)**.5
                assert delta>0
                result[v][s]=dict(trainable_dino_tensors=len(updates),dino_parameter_change_l2=delta)
                del model,initial
            else:
                assert not updates
                result[v][s]=dict(trainable_dino_tensors=0,dino_parameter_change_l2=0.)
    return result


def acceptance(summary):
    a=summary["aggregate"];out={}
    for v in ("frozen","finetune"):
        shape_gain=100*(1-a[v]["test_shape_ood"]["dx_mae_px"]["mean"]/a["numeric"]["test_shape_ood"]["dx_mae_px"]["mean"])
        checks=dict(shape_gain_vs_numeric_at_least_10pct=shape_gain>=10,
                    zero_mae_at_most_0p2px=a[v]["test_zero"]["dx_mae_px"]["mean"]<=.2,
                    id_regression_vs_numeric_at_most_10pct=a[v]["test_id"]["dx_mae_px"]["mean"]<=1.1*a["numeric"]["test_id"]["dx_mae_px"]["mean"],
                    drift_regression_vs_numeric_at_most_10pct=a[v]["test_drift_ood"]["dx_mae_px"]["mean"]<=1.1*a["numeric"]["test_drift_ood"]["dx_mae_px"]["mean"])
        out[v]=dict(checks=checks,all_passed=all(checks.values()),shape_gain_vs_numeric_pct=shape_gain,
                    shape_gain_vs_raw_pct=a[v]["test_shape_ood"]["gain_vs_raw_pct"],
                    zero_heldout_mae_px=summary["zero_subgroups"][v]["heldout"]["mean"])
    return out


def figures(training, results, summaries, paired, datasets, cases, run_root, folder):
    fig,axes=plt.subplots(1,3,figsize=(16,4.7),layout="constrained")
    for v in VARIANTS:
        for ax,field in zip(axes,("macro_dx_mae_px","identity_macro_dx_mae_px","selection_score")):
            values=[]
            for s in SEEDS:
                rows=training[v][s]["validation"];x=[r["optimizer_step"] for r in rows];y=[r[field] for r in rows]
                ax.plot(x,y,color=COLORS[v],lw=.7,alpha=.18);values.append(y)
            a=np.asarray(values);ax.plot(x,a.mean(0),color=COLORS[v],label=LABELS[v],lw=2)
            ax.fill_between(x,a.mean(0)-a.std(0,ddof=1),a.mean(0)+a.std(0,ddof=1),color=COLORS[v],alpha=.08)
    for ax,title in zip(axes,("Validation dx MAE","Validation identity MAE","Validation selection score")):
        ax.set(title=title,xlabel="Optimizer update",ylabel="Pixels");ax.grid(alpha=.2)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle("15 formal runs: three seeds per group; line = mean, shade = seed SD")
    savefig(fig,folder,"01_validation")
    for dataset in ("audit","legacy"):
        a=summaries[dataset]["aggregate"]
        fig,axes=plt.subplots(1,4,figsize=(18,4.8),layout="constrained")
        for ax,split in zip(axes,SPLITS):
            for i,v in enumerate(VARIANTS):
                r=a[v][split]["dx_mae_px"];ax.bar(i,r["mean"],yerr=r["seed_std"],capsize=3,color=COLORS[v])
            ax.axhline(a["raw"][split]["dx_mae_px"],ls="--",color="#333",lw=1,label="No correction")
            ax.set_xticks(range(5),[LABELS[v] for v in VARIANTS],rotation=35,ha="right",fontsize=8)
            ax.set(title=SPLIT_EN[split],ylabel="Family-macro dx MAE (px)");ax.grid(axis="y",alpha=.2)
        axes[0].legend(frameon=False,fontsize=8)
        fig.suptitle(f"{dataset.title()} set | fixed val-selected checkpoints | error bars: seed SD")
        savefig(fig,folder,f"02_{dataset}_dx")
    a=summaries["audit"]["aggregate"]
    fig,axes=plt.subplots(1,2,figsize=(15,5.2),layout="constrained")
    for ax,split in zip(axes,("test_shape_ood","test_zero")):
        for i,(v,other) in enumerate(COMPARISONS):
            p=paired["audit"][split][v+"_minus_"+other];lo,hi=p["joint_seed_surface_ci95_px"]
            ax.hlines(i,lo,hi,color=COLORS[v],lw=2);ax.plot(p["mean_delta_px"],i,"o",color=COLORS[v])
        ax.axvline(0,color="#333",ls="--",lw=1)
        ax.set_yticks(range(len(COMPARISONS)),[f"{LABELS[v]} - {LABELS.get(c,'Raw')}" for v,c in COMPARISONS],fontsize=8)
        ax.set(title=SPLIT_EN[split],xlabel="Paired dx MAE difference (px); negative favors first")
        ax.grid(axis="x",alpha=.2)
    fig.suptitle("Fresh audit: paired seed + surface bootstrap, 95% exploratory intervals")
    savefig(fig,folder,"03_pretraining_contrasts")
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for ax,split in zip(axes,("test_shape_ood","test_zero")):
        fams=sorted(results["audit"]["numeric"][SEEDS[0]]["splits"][split]["by_family"])
        if split=="test_zero":fams=[f for f in fams if f in ("rings","polygon_mesa","mixed")]
        vals=[]
        for f in fams:
            ref=results["audit"]["numeric"][SEEDS[0]]["splits"][split]["by_family"][f]
            vals.append([ref["no_correction_dx_mae_px"]]+[np.mean([results["audit"][v][s]["splits"][split]["by_family"][f]["dx_mae_px"] for s in SEEDS]) for v in VARIANTS])
        data=np.array(vals);im=ax.imshow(data,cmap="YlOrRd",aspect="auto",vmin=0,vmax=max(6,float(data.max())))
        ax.set_xticks(range(6),["Raw"]+[LABELS[v] for v in VARIANTS],rotation=35,ha="right",fontsize=8)
        ax.set_yticks(range(len(fams)),fams);ax.set_title(SPLIT_EN[split]+" | held-out families")
        for y in range(len(fams)):
            for x in range(6):ax.text(x,y,f"{data[y,x]:.2f}",ha="center",va="center",fontsize=8)
        fig.colorbar(im,ax=ax,label="dx MAE (px)",shrink=.8)
    savefig(fig,folder,"04_audit_families")
    for case in cases:
        split=case["split"];seed=SEEDS[0]
        rec=next(r for r in datasets["audit"][split].records if r["id"]==case["id"])
        with np.load(datasets["audit"][split].root/rec["npz"],allow_pickle=False) as z:
            clean,raw,target=(z[k].copy() for k in ("clean","raw","dx"))
        predictions={};metrics={}
        for v in VARIANTS:
            with np.load(run_root/f"{v}_seed{seed}"/"evaluation_audit"/split/f"{case['id']}.npz",allow_pickle=False) as z:
                predictions[v]={k:z[k].copy() for k in ("dx","corrected")}
            metrics[v]=next(r for r in results["audit"][v][seed]["splits"][split]["samples"] if r["id"]==case["id"])
        images=[clean,raw]+[predictions[v]["corrected"] for v in VARIANTS]
        lo,hi=min(float(z.min()) for z in images),max(float(z.max()) for z in images)
        fig=plt.figure(figsize=(21,10.5),layout="constrained")
        grid=fig.add_gridspec(2,8,width_ratios=[1]*7+[.08],height_ratios=[3.2,1])
        titles=["Clean GT\nReference only",f"Observed raw\ndx MAE {metrics['numeric']['no_correction_dx_mae_px']:.3f} px"]
        titles += [f"{LABELS[v]}\ndx MAE {metrics[v]['dx_mae_px']:.3f} px" for v in VARIANTS]
        for i,(image,title) in enumerate(zip(images,titles)):
            ax=fig.add_subplot(grid[0,i]);im=ax.imshow(image,extent=(-.5,383.5,987.25,-2.75),origin="upper",aspect="equal",cmap="afmhot",vmin=lo,vmax=hi,interpolation="nearest")
            ax.set(title=title,xlabel="x (nm)");ax.title.set_fontsize(9)
            if i==0:ax.set_ylabel("y (nm)")
            else:ax.tick_params(labelleft=False)
        fig.colorbar(im,cax=fig.add_subplot(grid[0,7]),label="Height nm (shared)")
        ax=fig.add_subplot(grid[1,:7]);ax.plot(target,color="#222",lw=2,label="Known GT dx")
        ax.axhline(0,color="#777",ls="--",lw=.8,label="No correction")
        for v in VARIANTS:ax.plot(predictions[v]["dx"],color=COLORS[v],label=LABELS[v],lw=1.5)
        ax.set(xlabel="Original scan row",ylabel="dx (original x pixels)");ax.grid(alpha=.2);ax.legend(ncol=7,fontsize=8,frameon=False)
        fig.suptitle(f"Seed {seed} | {case['id']}\n{case['reason']}",fontsize=12)
        savefig(fig,folder,Path(case["figure"]).stem,pdf=False)


def choose_cases(results):
    seed=SEEDS[0];shape=results["finetune"][seed]["splits"]["test_shape_ood"]["samples"]
    numeric={r["id"]:r for r in results["numeric"][seed]["splits"]["test_shape_ood"]["samples"]}
    median=np.median([r["dx_mae_px"] for r in shape])
    picks=[("test_shape_ood",min(shape,key=lambda r:abs(r["dx_mae_px"]-median)),"Median tuned-DINO Shape OOD error"),
           ("test_shape_ood",min(shape,key=lambda r:r["dx_mae_px"]-numeric[r["id"]]["dx_mae_px"]),"Largest observed tuned-DINO gain relative to numeric"),
           ("test_shape_ood",max(shape,key=lambda r:r["dx_mae_px"]-numeric[r["id"]]["dx_mae_px"]),"Largest observed tuned-DINO minus numeric error difference")]
    zero=[r for r in results["finetune"][seed]["splits"]["test_zero"]["samples"] if r["family"] in ("rings","polygon_mesa","mixed")]
    picks.append(("test_zero",max(zero,key=lambda r:r["dx_mae_px"]),"Largest tuned-DINO false correction among held-out zero-drift shapes"))
    drift=results["finetune"][seed]["splits"]["test_drift_ood"]["samples"];median=np.median([r["dx_mae_px"] for r in drift])
    picks.append(("test_drift_ood",min(drift,key=lambda r:abs(r["dx_mae_px"]-median)),"Median tuned-DINO Drift OOD error"))
    cases=[]
    for split,row,reason in picks:
        if not any(c["id"]==row["id"] for c in cases):
            cases.append(dict(split=split,id=row["id"],family=row["family"],reason=reason,seed=seed,figure=f"figures/example_{len(cases)+1:02d}.png"))
    return cases


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root",type=Path,default=ROOT/"runs/dino/formal")
    ap.add_argument("--output",type=Path,default=ROOT/"reports/dino/formal_results_20261108")
    args=ap.parse_args();torch.set_num_threads(4)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    args.output.mkdir(parents=True,exist_ok=True);(args.output/"figures").mkdir(exist_ok=True)
    pre=json.loads((args.output/"pre_evaluation_check.json").read_text())
    for name,digest in pre["audit_protocol"]["manifests"].items():
        assert sha256(ROOT/"audit/dino_20261107/manifests"/name)==digest
    before={(r["mode"],r["seed"]):r for r in pre["runs"]}
    training={v:{} for v in VARIANTS}
    for v in VARIANTS:
        for s in SEEDS:
            t=training_record(args.run_root/f"{v}_seed{s}")
            assert t["new_modules_sha256"]==before[v,s]["best_weights_sha256"]
            assert t["dino_trainable_sha256"]==before[v,s]["best_dino_trainable_sha256"]
            training[v][s]=t
            assert t["parameters"]["trainable"]==dict(numeric=513987,random_frozen=736580,frozen=736580,
                                                        random_finetune=4287812,finetune=4287812)[v]
    suites=dict(audit=(ROOT/"audit/dino_20261107","evaluation_audit"),legacy=(ROOT/"data","evaluation"))
    results={};datasets={};summaries={};paired={};validations={};metric_rows=[];family_rows=[];drift_rows=[]
    for label,(data,evaluation) in suites.items():
        results[label]={v:{} for v in VARIANTS};datasets[label]={s:FixedDataset(data,s) for s in SPLITS}
        for v in VARIANTS:
            for seed in SEEDS:
                path=args.run_root/f"{v}_seed{seed}"/evaluation/"all_metrics.json"
                r=json.loads(path.read_text());t=training[v][seed]
                assert set(r["splits"])==set(SPLITS) and "inference" in r and r["step"]==t["best_step"]
                assert Path(r["checkpoint"]).resolve()==Path(t["best_checkpoint"])
                assert r["best_selection_score"]==t["best_score"]
                for split in SPLITS:assert r["splits"][split]["manifest_sha256"]==sha256(data/"manifests"/f"{split}.jsonl")
                r["report_sha256"]=sha256(path);results[label][v][seed]=r
        summary,rows,fams,drift=summarize(results[label],datasets[label]);summaries[label]=summary
        metric_rows.extend(dict(dataset=label,**r) for r in rows);family_rows.extend(dict(dataset=label,**r) for r in fams);drift_rows.extend(dict(dataset=label,**r) for r in drift)
        paired[label]={split:{v+"_minus_"+other:paired_bootstrap(results[label],datasets[label][split].records,split,v,other)
                            for v,other in COMPARISONS} for split in SPLITS}
        for split in SPLITS:
            for v,other in COMPARISONS:
                base=summary["aggregate"][other][split]["dx_mae_px"]
                base=base if other=="raw" else base["mean"]
                np.testing.assert_allclose(paired[label][split][v+"_minus_"+other]["mean_delta_px"],
                                           summary["aggregate"][v][split]["dx_mae_px"]["mean"]-base,atol=1e-7)
        print("Independently checking saved predictions:",label,flush=True)
        validations[label]=validate_predictions(args.run_root,results[label],datasets[label],evaluation)
    diagnostic=parameter_changes(training,args.run_root);cases=choose_cases(results["audit"])
    counts={label:{s:dict(images=len(ds),surfaces=len({r["surface_id"] for r in ds.records})) for s,ds in group.items()} for label,group in datasets.items()}
    analysis=dict(date="2026-11-08",stage="formal",seeds=list(SEEDS),models=list(VARIANTS),training=training,
                  summaries=summaries,paired=paired,acceptance=acceptance(summaries["audit"]),
                  dataset_counts=counts,artifact_validation=validations,parameter_changes=diagnostic,
                  selected_examples=cases,weights_unchanged_since_pre_evaluation_check=True,optimizer_updates_during_reporting=0,
                  report_builder_sha256=sha256(Path(__file__)),
                  evaluation_sources={label:{f"{v}_seed{s}":r["report_sha256"] for v,group in models.items() for s,r in group.items()} for label,models in results.items()})
    atomic_json(analysis,args.output/"analysis.json");atomic_json(validations,args.output/"artifact_validation.json");atomic_json(cases,args.output/"selected_examples.json")
    csv_write(args.output/"metrics_by_seed.csv",metric_rows);csv_write(args.output/"family_metrics.csv",family_rows);csv_write(args.output/"drift_kind_metrics.csv",drift_rows)
    print("Drawing figures...",flush=True)
    figures(training,results,summaries,paired,datasets,cases,args.run_root,args.output/"figures")
    write_markdown(args.output,analysis,family_rows,drift_rows,results,args.run_root)
    print(args.output/"实验总结.md",flush=True)


def write_markdown(folder,a,family_rows,drift_rows,results,run_root):
    primary=a["summaries"]["audit"]["aggregate"];zero=a["summaries"]["audit"]["zero_subgroups"]
    gain=lambda v,s:100*(1-primary[v][s]["dx_mae_px"]["mean"]/primary["numeric"][s]["dx_mae_px"]["mean"])
    lines=["# DINOv2视觉预训练迁移：正式实验测试总结","","日期：2026-11-08。工程：`AFM_DriftCorrection_Exp2`。","",
        "## 结论","",
        "**DINO迁移改善了受控数值基线，但本轮结果仍不足以证明它能可靠处理任意未见形貌；零漂移误改仍是主要障碍。**","",
        "15次正式训练全部完成：五组各三个种子，每次20,000次有效更新、160,000主样本和117,000额外视图。本轮真实使用DINOv2预训练权重；预训练冻结和部分微调都与对应随机初始化组进行比较。","",
        "本轮模型是DINOv2视觉编码器与数值几何分支的组合。DINO自监督预训练由模型作者完成，本工程进行特征迁移和末两层适配；本轮没有执行从零视觉预训练或Qwen3-VL微调。","",
        f"新审计集形貌OOD：数值基线 **{pm(primary['numeric']['test_shape_ood']['dx_mae_px'])} px**，冻结DINO **{pm(primary['frozen']['test_shape_ood']['dx_mae_px'])} px**，微调DINO **{pm(primary['finetune']['test_shape_ood']['dx_mae_px'])} px**。两种预训练路线相对数值基线分别改善 **{gain('frozen','test_shape_ood'):+.2f}%、{gain('finetune','test_shape_ood'):+.2f}%**；不纠偏为 **{primary['raw']['test_shape_ood']['dx_mae_px']:.4f} px**。","",
        f"新审计零漂移误改：冻结DINO **{pm(primary['frozen']['test_zero']['dx_mae_px'])} px**，微调DINO **{pm(primary['finetune']['test_zero']['dx_mae_px'])} px**；其中留出形貌族分别为 **{pm(zero['frozen']['heldout'])}、{pm(zero['finetune']['heldout'])} px**。","",
        f"未见漂移类型方面，微调DINO为 **{pm(primary['finetune']['test_drift_ood']['dx_mae_px'])} px**，相对numeric改善 **{gain('finetune','test_drift_ood'):.2f}%**，相对不纠偏改善 **{primary['finetune']['test_drift_ood']['gain_vs_raw_pct']:.2f}%**。这项收益比形貌OOD上相对不纠偏的优势更明确。","",
        "实验设计和预先建议的工程目标见[原方案](../实验方案_20261107.md)。","",
        "±表示三个训练种子的样本标准差，不是置信区间；下述结果是三个独立模型的统计，不是把预测做集成。预训练有无收益需结合随机对照、未见漂移和零漂移误改共同判断。","",
        "## 1. 实验与数据审计","",
        "权重为Meta `facebook/dinov2-small`，固定revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`；视觉参数22,056,576。输入只来自raw浮点高度，不做8-bit量化；补边180×384→182×392，读取第3/6/9/12层364个patch特征，与数值几何分支融合。只预测完整逐行dx并从原raw重采样，不生成高度、逐行平坦化或移除线性剪切。","",
        "| 组别 | 视觉权重/训练范围 | 总可训练参数 |","|---|---|---:|",
        "| numeric | 无视觉分支 | 513,987 |","| random_frozen | 同规格随机权重、全部冻结 | 736,580 |",
        "| frozen | 官方预训练权重、全部冻结 | 736,580 |","| random_finetune | 随机权重、仅末两块及最终LayerNorm训练 | 4,287,812 |",
        "| finetune | 预训练权重、仅末两块及最终LayerNorm微调 | 4,287,812 |","",
        "所有组使用相同robust数值主干、增强、损失、在线样本序列和验证规则；数值/融合模块LR=3e-4，开放视觉层LR=1e-5，BF16，micro batch=4、累积2、有效batch=8。所有组从相同种子的数值初始化开始，没有从旧模型best热启动。随机局部训练组不等于完整视觉网络从零训练；结论只对应本次匹配的训练层集合。","",
        "选权重规则为 `val_macro_dx_mae_px + 0.5 × val_identity_macro_dx_mae_px`。20,000步是每次训练完成的总预算，实际测试的是验证集选出的best（17,500–20,000步），不统一强制使用last。测试前已检查训练完成、指纹及验证最优点；测试后再次核对best参数SHA256未改变。本次未继续训练或基于测试重选权重。","",
        "主结论来自2026-11-07在正式训练前生成的新种子审计集，seed=2026110701；旧测试集已经被多轮诊断，仅作历史可比参考。新审计是既有合成生成器的新表面，不是新真实AFM或全新形貌机制。","",
        "| 数据 | ID 图/表面 | 形貌OOD 图/表面 | 漂移OOD 图/表面 | 零漂移 图/表面 |","|---|---:|---:|---:|---:|"]
    for label,title in (("audit","新审计（主）"),("legacy","旧测试（辅）")):
        lines.append("| "+title+" | "+" | ".join(f"{a['dataset_counts'][label][s]['images']}/{a['dataset_counts'][label][s]['surfaces']}" for s in SPLITS)+" |")
    lines += ["","训练形貌族留出为rings/polygon_mesa/mixed，漂移类型留出为jump/chirp/piecewise；随机场可能有相似局部轮廓，不能声称几何内容完全不重叠。重复种子评测同一测试图不会增加独立表面数。","",
        "## 2. 新审计集主结果","","所有dx MAE均按形貌族等权宏平均，单位原始快轴像素，越低越好。","",
        "| 模型 | ID | 形貌OOD | 漂移OOD | 零漂移 |","|---|---:|---:|---:|---:|",
        "| 不纠偏 | "+" | ".join(f"{primary['raw'][s]['dx_mae_px']:.4f}" for s in SPLITS)+" |"]
    for v in VARIANTS:lines.append("| "+v+" | "+" | ".join(pm(primary[v][s]["dx_mae_px"]) for s in SPLITS)+" |")
    lines += ["","![新审计结果](figures/02_audit_dx.png)","","### 每个种子的结果","",
        "| 模型/种子 | ID | 形貌OOD | 漂移OOD | 零漂移 |","|---|---:|---:|---:|---:|"]
    for v in VARIANTS:
        for seed in SEEDS:lines.append(f"| {v}/{seed} | "+" | ".join(f"{results['audit'][v][seed]['splits'][s]['macro_dx_mae_px']:.4f}" for s in SPLITS)+" |")
    lines += ["","## 3. 预训练知识还是新增容量：成对比较","",
        "下面在同种子之间配对，再联合重采样种子与各family内独立clean surface，保留同一表面的漂移变体成簇，5,000次。差值为前者−后者，负值有利于前者。只有三个种子，区间是探索性描述；多项比较未作多重检验校正，不能仅凭区间排除0宣布普遍有效。固定三个模型、只重采样表面的条件区间另存analysis.json。","",
        "| 对比 | 形貌OOD差 px [联合95%区间] | 漂移OOD差 px [联合95%区间] | 零漂移差 px [联合95%区间] |","|---|---:|---:|---:|"]
    for v,other in COMPARISONS:
        cells=[]
        for s in ("test_shape_ood","test_drift_ood","test_zero"):
            p=a["paired"]["audit"][s][v+"_minus_"+other];lo,hi=p["joint_seed_surface_ci95_px"]
            cells.append(f"{p['mean_delta_px']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        lines.append(f"| {v} − {other} | "+" | ".join(cells)+" |")
    lines += ["","`frozen−random_frozen`检验固定表征的预训练收益；`finetune−random_finetune`检验匹配局部训练条件下的初始化收益；`finetune−frozen`反映开放视觉层是否进一步改善。仅与numeric比较会混入融合结构、容量和额外计算的作用。","",
        "微调DINO相对numeric的形貌OOD联合区间位于0以下；相对不纠偏的区间跨过0，因此可以说它改善本轮基线，但不能据此确认稳定优于不纠偏。`frozen−random_frozen`的形貌OOD区间也跨过0，固定预训练表征在该项上的点估计收益仍有较大不确定性。","",
        "`finetune−random_finetune`的形貌OOD区间同样跨0（上界约+0.019px）。因此本轮不能把相对numeric的全部形貌改善都归因于预训练知识。两种预训练对照在漂移OOD上的联合区间均在0以下，该项更支持预训练表征/初始化的实际收益；判断范围仍限于所匹配的局部训练方案。","",
        "`finetune−frozen`在形貌OOD上的区间跨0，当前未证明开放视觉层能稳定改善未见形貌；在漂移OOD上则有更一致的下降。两者的取舍取决于任务重点，不能把增加微调参数直接解释成形貌泛化增强。","",
        "![成对比较](figures/03_pretraining_contrasts.png)","","## 4. 失败集中在哪些形貌与漂移","",
        "### 三个留出形貌族","","| 形貌 | 不纠偏 | numeric | random_frozen | frozen | random_finetune | finetune |","|---|---:|---:|---:|---:|---:|---:|"]
    for family in ("mixed","polygon_mesa","rings"):
        raw=next(r["raw_dx_mae_px"] for r in family_rows if r["dataset"]=="audit" and r["split"]=="test_shape_ood" and r["family"]==family)
        cells=[]
        for v in VARIANTS:
            r=next(r for r in family_rows if r["dataset"]=="audit" and r["split"]=="test_shape_ood" and r["family"]==family and r["model"]==v)
            cells.append(f"{r['dx_mae_px']:.4f} ± {r['seed_std']:.4f}")
        lines.append(f"| {family} | {raw:.4f} | "+" | ".join(cells)+" |")
    lines += ["","微调DINO在三个留出族上的平均MAE，仅mixed低于不纠偏；polygon_mesa与rings仍高于不纠偏。形貌OOD总体均值的小幅正收益不能代表每一种未知形貌都有效。","",
        "### 零漂移误改按训练族/留出族分开","",
        "| 模型 | 训练过的8族 | 留出的3族 |","|---|---:|---:|"]
    for v in VARIANTS:lines.append(f"| {v} | {pm(zero[v]['seen'])} | {pm(zero[v]['heldout'])} |")
    polygon_zero={v:next(r["dx_mae_px"] for r in family_rows if r["dataset"]=="audit" and r["split"]=="test_zero" and r["family"]=="polygon_mesa" and r["model"]==v) for v in VARIANTS}
    lines += ["",f"未见形貌上的误改明显高于训练过的形貌。尤其polygon_mesa，微调DINO在无漂移输入上的平均MAE为 **{polygon_zero['finetune']:.4f}px**，反而高于numeric的 **{polygon_zero['numeric']:.4f}px**，说明真实形貌仍可能被当成漂移；这是直接观察，具体表征机制尚未被本轮消融证实。","",
        "训练族内的validation/identity分数改善没有转化为留出形貌上的同等保护。当前选权重只看既有验证域，因此下一轮应在训练族内部做形貌留出开发，而不是继续用本轮审计挑超参数。","",
        "![留出形貌与零漂移](figures/04_audit_families.png)","","### 留出漂移类型","",
        "对每个类型，只在含该类型样本的family内计算均值，再对这些family等权；不等同于对原整体指标直接拆分加权。","",
        "| 类型 | 不纠偏 | numeric | random_frozen | frozen | random_finetune | finetune |","|---|---:|---:|---:|---:|---:|---:|"]
    for kind in ("jump","chirp","piecewise"):
        group=[r for r in drift_rows if r["dataset"]=="audit" and r["drift_kind"]==kind]
        cells=[f"{next(r for r in group if r['model']==v)['dx_mae_px']:.4f} ± {next(r for r in group if r['model']==v)['seed_std']:.4f}" for v in VARIANTS]
        lines.append(f"| {kind} | {group[0]['raw_dx_mae_px']:.4f} | "+" | ".join(cells)+" |")
    lines += ["","## 5. 图像保持与位移误差结构","",
        "下表为新审计集。校正图像从带噪原raw重采样；几何RMSE使用无噪geometry_raw。Oracle是已知GT位移的插值参考，绝非网络输出。所有指标保持原GT valid_mask，不随预测改变评分区域。","",
        "| 划分/模型 | 图像RMSE nm | 几何RMSE nm | Rq绝对偏差 nm | 非线性dx MAE px | 剪切端点差误差 px | MAE>2px比例 | 预测/GT幅值 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split in SPLITS:
        for v in ("numeric","frozen","finetune"):
            r=primary[v][split];gt=primary["raw"][split]["dx_mae_px"]
            ratio=f"{100*r['predicted_abs_dx_px']['mean']/gt:.1f}%" if gt else "—"
            lines.append(f"| {SPLIT_CN[split]}/{v} | {pm(r['image_rmse_nm'])} | {pm(r['geometry_rmse_nm'])} | {pm(r['rq_absolute_error_nm'])} | {pm(r['nonaffine_mae_px'])} | {pm(r['shear_error_px'])} | {100*r['failure_rate_over_2px']['mean']:.1f}% | {ratio} |")
    lines += ["","形貌OOD的非线性位移误差从numeric的2.7182px降至微调DINO的2.6674px，变化较小；剪切端点差误差则从9.8558px降至7.1490px。当前剩余问题仍包括局部非线性位移，不能只看全量MAE降低便推断精细行间匹配已解决。这两项诊断也不是可直接相加的误差分解。","",
        "图像变平滑或幅值接近GT都不足以说明位移曲线正确。下表先对各family内的逐图MAE计算中位数/P90，再对family等权；它不是全部样本合并后的分位数。","",
        "| 划分 | numeric中位数/P90 px | frozen中位数/P90 px | finetune中位数/P90 px |","|---|---:|---:|---:|"]
    for s in SPLITS:
        lines.append(f"| {SPLIT_CN[s]} | "+" | ".join(f"{primary[v][s]['family_median_dx_px']['mean']:.4f} / {primary[v][s]['family_p90_dx_px']['mean']:.4f}" for v in ("numeric","frozen","finetune"))+" |")
    lines += ["",
        "| 划分 | 不纠偏图像RMSE nm | Oracle几何RMSE nm | frozen图像RMSE变化 | finetune图像RMSE变化 |","|---|---:|---:|---:|---:|"]
    for s in SPLITS:
        raw=primary["raw"][s]["image_rmse_nm"]
        lines.append(f"| {SPLIT_CN[s]} | {raw:.4f} | {primary['numeric'][s]['oracle_geometry_rmse_nm']['mean']:.4f} | {100*(primary['frozen'][s]['image_rmse_nm']['mean']/raw-1):+.1f}% | {100*(primary['finetune'][s]['image_rmse_nm']['mean']/raw-1):+.1f}% |")
    lines += ["","## 6. 预先设定的工程目标","",
        "依据三个种子的均值检查原方案候选目标，没有因观察测试结果改变阈值。相对numeric改善不必然代表优于不纠偏，后者单列。","",
        "| 目标 | frozen | finetune |","|---|---|---|"]
    criteria=(("形貌OOD相对numeric至少改善10%","shape_gain_vs_numeric_at_least_10pct"),("零漂移整体MAE≤0.2px","zero_mae_at_most_0p2px"),
              ("ID相对numeric退步≤10%","id_regression_vs_numeric_at_most_10pct"),("漂移OOD相对numeric退步≤10%","drift_regression_vs_numeric_at_most_10pct"))
    for text,key in criteria:lines.append(f"| {text} | "+" | ".join("达到" if a["acceptance"][v]["checks"][key] else "未达到" for v in ("frozen","finetune"))+" |")
    lines.append("| 上述目标全部满足 | "+" | ".join("是" if a["acceptance"][v]["all_passed"] else "否" for v in ("frozen","finetune"))+" |")
    for v in ("frozen","finetune"):
        lines += ["",f"{v}在新审计形貌OOD上相对不纠偏的改善为 **{primary[v]['test_shape_ood']['gain_vs_raw_pct']:+.2f}%**，留出族零漂移误改为 **{zero[v]['heldout']['mean']:.4f}px**；这两项必须与相对对照收益一起判断。"]
    lines += ["","## 7. 旧测试集：历史可比诊断","",
        "使用同一批val固定的best，未根据旧test重选。旧test已在前几轮使用，结果不作为新的盲测证据。","",
        "| 模型 | ID | 形貌OOD | 漂移OOD | 零漂移 |","|---|---:|---:|---:|---:|"]
    legacy=a["summaries"]["legacy"]["aggregate"]
    lines.append("| 不纠偏 | "+" | ".join(f"{legacy['raw'][s]['dx_mae_px']:.4f}" for s in SPLITS)+" |")
    for v in VARIANTS:lines.append("| "+v+" | "+" | ".join(pm(legacy[v][s]["dx_mae_px"]) for s in SPLITS)+" |")
    lines += ["","旧测试中，微调与冻结的形貌OOD均值非常接近，微调略高；与新审计一起看，不支持微调稳定胜过冻结的形貌泛化结论。两个数据集均观察到微调组整体零漂移误改高于冻结组的点估计，尽管新审计成对区间仍跨0。","",
        "![旧测试结果](figures/02_legacy_dx.png)","","## 8. 训练完成情况、真实更新与计算成本","",
        "所有模型完成20,000步、无跳过更新；每个模型相同的277,000个主/额外视图不代表相同FLOPs。以下墙钟取last，包含验证，并发排队和外部GPU负载影响很大，不能当作独占硬件速度基准。各任务用时之和不等于多卡实际等待时长。峰值GiB为各训练进程的PyTorch最大已分配显存，不包含其他进程、全部缓存或驱动开销。","",
        "| 组别/种子 | best步 | val dx | val identity | 选择分数 | 总训练h | 峰值GiB | best DINO变化L2 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for v in VARIANTS:
        for seed in SEEDS:
            t=a["training"][v][str(seed)] if str(seed) in a["training"][v] else a["training"][v][seed]
            val=t["selected_validation"]
            change=a["parameter_changes"][v].get(seed,a["parameter_changes"][v].get(str(seed)))
            lines.append(f"| {v}/{seed} | {t['best_step']} | {val['macro_dx_mae_px']:.4f} | {val['identity_macro_dx_mae_px']:.4f} | {t['best_score']:.4f} | {t['last']['elapsed_s']/3600:.3f} | {t['last']['peak_allocated_gib']:.3f} | {change['dino_parameter_change_l2']:.5f} |")
    lines += ["","冻结组的DINO参数不更新，新增数值/融合模块参与训练；局部微调组的开放视觉参数变化均非零。检查只能证明更新确实发生，不能单独证明特征对泛化有用。","",
        "![验证曲线](figures/01_validation.png)","","| 模型 | 训练用时h均值±SD | 审计单图推理ms均值±跨模型SD |","|---|---:|---:|"]
    for v in VARIANTS:
        trainvals=list(a["training"][v].values())
        wall=stats([t["last"]["elapsed_s"]/3600 for t in trainvals]);latency=stats([results["audit"][v][s]["inference"]["median_single_image_ms"] for s in SEEDS])
        lines.append(f"| {v} | {pm(wall,3)} | {pm(latency,2)} |")
    lines += ["","推理每模型预热3次、同步计时10次，先取单模型中位数再汇总。指标评测batch=4，延迟batch=1；BF16在不同batch下可能有小数值差异，不承诺逐bit相同。评测使用两张RTX 4090；审计/历史任务并行期间每卡至多两路本轮评测，且已有其他高GPU负载。上述延迟包含共享GPU排队影响，只描述本次运行，不能用于判定独占推理速度或微调带来的架构加速。","",
        "## 9. 纠偏前后案例","",
        "统一取首个种子20261104，未按测试排名挑选种子。以部分微调组的中位误差、对numeric的观察到的最好/最坏差值、零漂移误改选择案例，仅作诊断，不表示它是最优组。每图共享高度色标、采用真实物理纵横比，GT只作参考，附完整位移曲线。规则见selected_examples.json。",""]
    for i,c in enumerate(a["selected_examples"],1):lines += [f"### 案例{i}：{c['id']}","",c["reason"],"",f"![案例{i}]({c['figure']})",""]
    total=sum(r["predictions_checked"] for r in a["artifact_validation"].values())
    lines += ["## 10. 后续方向、结论范围与复现","",
        "本轮优先保留numeric与冻结DINO作后续对照；若重点是未见漂移，可继续研究部分微调。当前不建议只扩大DINO规格或开放更多层就直接启动下一轮长训练：本轮形貌OOD上微调相对冻结的额外收益尚不明确，零漂移目标也未达到。","",
        "后续优先研究三件事，均需新的内部开发留出与独立审计来检验，本次没有启动这些训练：","",
        "1. **降低未见形貌误改。** 在训练族内轮流留出形貌做开发验证，校准基于行匹配置信度、反射/重加漂移一致性的纠偏门控或拒绝机制；同时约束无漂移保持和非零漂移精度。不能用本轮测试的family标签或GT决定是否纠偏，也不能用简单整体收缩位移掩盖漏纠偏。",
        "2. **让预训练任务更接近AFM几何。** 若尝试域内自监督预训练，仅用训练域/独立无标注AFM高度图，保留浮点高度和物理坐标，比较各向异性patch、物理视图及逐行位移等变任务。它们是待验证假设，不能从本轮结果推断一定有效；若预训练包含留出域，需明确重新定义泛化评测范围。",
        "3. **扩大独立证据。** 增加独立表面、真实AFM及多次扫描验证；条件允许时利用正反扫或重复扫描约束，缓解单图中形貌弯曲与漂移的可辨识性问题。模型参数增多不会增加观测信息。","",
        "本轮只检验DINOv2-S/14、多层patch特征及末两块适配这一配置。DINO看到的是数组像素比例视图，物理坐标在融合时提供，并非直接使用真实物理纵横比渲染。结论不能推广成所有视觉基础模型或语言大模型必然有效/无效。","",
        "新审计仍是同一组合成生成器的新表面；真实AFM、不同采集间距、额外噪声机制和任意幅值漂移仍未验证。天然弯曲和漂移的单图可辨识性限制仍存在。若继续开发，使用新的内部留出/审计数据，不应对本轮审计反复调参后再称独立验证。","",
        f"独立核对了 **{total:,}** 组预测/校正高度：float32维度与有限性、整体位移规范、原GT mask指标、原始raw重采样均在CPU/GPU数值容差内一致。权重SHA256与评测前一致，本次optimizer更新为0。","",
        "- [机器可读汇总、来源哈希与成对区间](analysis.json)","- [逐模型/种子/划分完整指标](metrics_by_seed.csv)",
        "- [逐形貌族指标](family_metrics.csv)","- [漂移类型指标](drift_kind_metrics.csv)",
        "- [预测数组独立校验](artifact_validation.json)","- [评测前完成情况与权重哈希](pre_evaluation_check.json)",
        f"- [正式训练、checkpoint与逐图评测]({os.path.relpath(run_root,folder)})","",
        "重新生成（不训练、不重新推理、不重选权重）：","","```bash","cd /home/lichongkai/AFM_DriftCorrection_Exp2","source scripts/activate_dino.sh","python scripts/build_dino_experiment_report.py","```",""]
    (folder/"实验总结.md").write_text("\n".join(lines))


if __name__=="__main__":main()
