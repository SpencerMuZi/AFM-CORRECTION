"""Audit completed v3 development runs and export a report/PDF with real corrections.

Frozen checkpoint inference only. Never trains or evaluates the held-out test splits.
Plotting requires matplotlib/pypdf; Chinese text requires --font or the cached Noto font.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo

import numpy as np
import torch
from afm_exp.model import DriftCorrector,warp_rows
from afm_exp.objectives import identity_input
from afm_exp.dataset import FixedDataset
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parent
HELD=("steps_mesa","curved_lines")
ORDER=("baseline","aug_reference","surface_only","zero_only","small_only","balanced",
       "random25","random50","mixstyle25","mixstyle50","row_encoder","row_ncc")
PRIMARY=("baseline","row_ncc","mixstyle50","aug_reference")
LABELS={"periodic_grating":"周期光栅","aperiodic_grating":"非周期光栅","isolated_lines":"孤立线",
        "hole_array":"孔阵列","steps_mesa":"台阶 / 留出","fractal":"分形粗糙面",
        "curved_lines":"曲线条纹 / 留出","particles":"颗粒"}
COLORS={"baseline":"#2563a5","row_ncc":"#c8552c","mixstyle50":"#17866b","aug_reference":"#9553a0"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path,rows):
    with path.open("w",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)


def group_metrics(report,families):
    groups=[report["by_family"][f] for f in families]
    keys=("dx_mae_px","image_rmse_nm","no_correction_dx_mae_px","no_correction_image_rmse_nm",
          "dx_nonaffine_mae_px","dx_shear_error_across_scan_px","rq_absolute_error_nm","geometry_rmse_nm")
    values={k:statistics.mean(g[k] for g in groups) for k in keys}
    samples=[r for r in report["samples"] if r["family"] in families]
    values.update(p90_sample_mae_px=float(np.percentile([r["dx_mae_px"] for r in samples],90)),
                  failure_rate_over_2px=statistics.mean(r["dx_mae_px"]>2 for r in samples),
                  image_improvement_pct=100*(1-values["image_rmse_nm"]/values["no_correction_image_rmse_nm"]))
    return values


def audit(args):
    records=[json.loads(s) for s in (args.data/"manifests/val.jsonl").read_text().splitlines() if s.strip()]
    families=sorted({r["family"] for r in records})
    train=[f for f in families if f not in HELD]
    ids=sorted(r["id"] for r in records)
    audits={};reports={};traces={};checkpoints={};rows=[]
    failures=json.loads((args.runs/"failures.json").read_text())
    if failures:
        raise ValueError(f"Launcher failures present: {failures}")
    for name in ORDER:
        run=args.runs/f"{name}_seed20261104"
        cfg=json.loads((run/"training_config.json").read_text())
        gen=json.loads((run/"generation_config.json").read_text())
        paths=sorted(run.glob("validation_step_*.json"))
        curve=[(int(p.stem.rsplit("_",1)[1]),json.loads(p.read_text())) for p in paths]
        if len(curve)!=40 or curve[-1][0]!=20000 or cfg["steps"]!=20000:
            raise ValueError(f"Incomplete run: {run}")
        step,selected=min(curve,key=lambda pair:pair[1]["selection_score"])
        frozen=json.loads((run/"evaluation/all_metrics.json").read_text())
        if set(frozen["splits"])!={"val"} or frozen["step"]!=step:
            raise ValueError(f"Frozen evaluation/checkpoint mismatch: {run}")
        report=frozen["splits"]["val"]
        if sorted(r["id"] for r in report["samples"])!=ids:
            raise ValueError(f"Validation sample mismatch: {name}")
        if set(gen["train_families"])!=set(train) or set(cfg["selection"]["holdout_families"])!=set(HELD):
            raise ValueError(f"Development protocol differs: {name}")
        best=torch.load(run/"best.pt",map_location="cpu",weights_only=False)
        last=torch.load(run/"last.pt",map_location="cpu",weights_only=False)
        if best["step"]!=step or last["step"]!=20000 or best["training"]!=cfg or last["training"]!=cfg:
            raise ValueError(f"Checkpoint audit failed: {name}")
        for value in best["model"].values():
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"Nonfinite checkpoint: {name}")
        nparams=sum(v.numel() for v in best["model"].values())
        score=.5*selected["development_train_macro_dx_mae_px"]+.5*selected["development_holdout_macro_dx_mae_px"]+.5*selected["identity_macro_dx_mae_px"]
        if not np.isclose(score,selected["selection_score"],atol=1e-8):
            raise ValueError("Selection score arithmetic mismatch")
        for sample in report["samples"]:
            if not all(np.isfinite(v) for v in sample.values() if isinstance(v,(int,float))):
                raise ValueError("Nonfinite evaluation metric")
        with (run/"train_log.csv").open() as fh:
            logs=list(csv.DictReader(fh))
        a={"best_step":step,"last_step":last["step"],"parameter_count":nparams,"validation_count":len(curve),
           "scheduler_updates":last["scheduler"]["last_epoch"],"data_fingerprint":best["data_fingerprint"],
           "last_log_elapsed_s":float(logs[-1]["elapsed_s"]),"last_log_step":int(logs[-1]["step"]),
           "config":cfg,"generation":gen,"best_sha256":sha(run/"best.pt"),"last_sha256":sha(run/"last.pt"),
           "evaluation_sha256":sha(run/"evaluation/all_metrics.json")}
        audits[name]=a;reports[name]=report;traces[name]=curve
        checkpoints[name]=run/"best.pt"
        row={"model":name,"best_step":step,"score":score,
             "train_mae":selected["development_train_macro_dx_mae_px"],
             "heldout_mae":selected["development_holdout_macro_dx_mae_px"],
             "identity_mae":selected["identity_macro_dx_mae_px"],
             "identity_train_mae":statistics.mean(selected["identity_by_family_dx_mae_px"][f] for f in train),
             "identity_heldout_mae":statistics.mean(selected["identity_by_family_dx_mae_px"][f] for f in HELD),
             "last_score":curve[-1][1]["selection_score"],
             "train_metrics":group_metrics(report,train),"heldout_metrics":group_metrics(report,HELD),
             "identity_by_family":selected["identity_by_family_dx_mae_px"]}
        rows.append(row)
        del best,last
    if len({a["data_fingerprint"] for a in audits.values()})!=1:
        raise ValueError("Data fingerprints differ across runs")
    return records,families,train,audits,reports,traces,checkpoints,rows


@torch.inference_mode()
def infer(args,records,checkpoints,reports,rows):
    dataset=FixedDataset(args.data,"val")
    predictions={};identity_rows=[];max_discrepancy={"dx_mae_px":0.,"image_rmse_nm":0.,"identity_mae_px":0.}
    for name in ORDER:
        print(f"Frozen inference: {name}",flush=True)
        ck=torch.load(checkpoints[name],map_location="cpu",weights_only=False)
        model=DriftCorrector(**ck["model_config"]).to(args.device).eval()
        model.load_state_dict(ck["model"],strict=True)
        predictions[name]={}
        old={r["id"]:r for r in reports[name]["samples"]}
        identity_errors={}
        for batch in DataLoader(dataset,batch_size=8,num_workers=0):
            data={k:v.to(args.device) if torch.is_tensor(v) else v for k,v in batch.items()}
            normal=model(data["raw"])[-1]
            zero_raw=identity_input(data)
            identity=model(zero_raw)[-1]
            corrected=warp_rows(data["raw"],normal)
            zero_corrected=warp_rows(zero_raw,identity)
            for i,sid in enumerate(batch["sample_id"]):
                mask=data["valid_mask"][i]
                error=float((normal[i]-data["dx"][i]).abs().mean().cpu())
                rmse=float(((corrected[i]-data["clean"][i])[mask].square().mean()).sqrt().cpu())
                for key,value in (("dx_mae_px",error),("image_rmse_nm",rmse)):
                    delta=abs(value-old[sid][key]);max_discrepancy[key]=max(max_discrepancy[key],delta)
                    if not np.isclose(value,old[sid][key],atol=.002,rtol=.001):
                        raise ValueError(f"Inference differs from frozen metrics: {name}/{sid}/{key}")
                # Identity has its own fixed zero-drift mask: exclude one x pixel at each edge.
                zm=torch.ones_like(mask);zm[:,:,[0,-1]]=False
                clean=data["clean"][i]
                before=float((zero_raw[i]-clean)[zm].square().mean().sqrt().cpu())
                after=float((zero_corrected[i]-clean)[zm].square().mean().sqrt().cpu())
                mae=float(identity[i].abs().mean().cpu())
                family=batch["family"][i]
                identity_errors.setdefault(family,[]).append(mae)
                identity_rows.append({"model":name,"id":sid,"family":family,"surface_id":next(r["surface_id"] for r in records if r["id"]==sid),
                                      "dx_mae_px":mae,"before_rmse_nm":before,"after_rmse_nm":after})
                predictions[name][sid]={"normal":normal[i].cpu().numpy(),"identity":identity[i].cpu().numpy()}
        target=next(r for r in rows if r["model"]==name)
        for family,values in identity_errors.items():
            expected=target["identity_by_family"][family]
            value=statistics.mean(values)
            max_discrepancy["identity_mae_px"]=max(max_discrepancy["identity_mae_px"],abs(value-expected))
            if not np.isclose(value,expected,atol=.002,rtol=.001):
                raise ValueError(f"Identity inference differs: {name}/{family}")
        for label,fams in (("all",list(identity_errors)),("train",[f for f in identity_errors if f not in HELD]),("heldout",list(HELD))):
            rr=[r for r in identity_rows if r["model"]==name and r["family"] in fams]
            target[f"identity_{label}_before_rmse_nm"]=statistics.mean(r["before_rmse_nm"] for r in rr)
            target[f"identity_{label}_after_rmse_nm"]=statistics.mean(r["after_rmse_nm"] for r in rr)
        del model,ck
    return predictions,identity_rows,max_discrepancy


def bootstrap(records,reports,rows,draws=20000):
    """Exploratory paired surface resampling, conditioned on selected checkpoints."""
    rng=np.random.default_rng(20261107)
    out=[]
    for label,families in (("train",sorted({r["family"] for r in records}-set(HELD))),('heldout',list(HELD))):
        paired={}
        for family in families:
            surfaces=sorted({r["surface_id"] for r in records if r["family"]==family})
            indices=rng.integers(0,len(surfaces),size=(draws,len(surfaces)))
            paired[family]=(surfaces,indices)
        for name,reference in (("row_ncc","baseline"),("mixstyle50","baseline"),("mixstyle50","balanced"),("random50","balanced")):
            mean_deltas=[];resampled=[]
            for family,(surfaces,indices) in paired.items():
                def surface_errors(model):
                    lookup={r["id"]:r["dx_mae_px"] for r in reports[model]["samples"]}
                    return np.array([statistics.mean(lookup[r["id"]] for r in records if r["surface_id"]==sid) for sid in surfaces])
                delta=surface_errors(name)-surface_errors(reference)
                mean_deltas.append(delta.mean());resampled.append(delta[indices].mean(1))
            distribution=np.mean(resampled,axis=0)
            out.append({"group":label,"comparison":f"{name} - {reference}","delta_mae_px":float(np.mean(mean_deltas)),
                        "low_95_px":float(np.percentile(distribution,2.5)),"high_95_px":float(np.percentile(distribution,97.5)),
                        "n_surfaces":sum(len(v[0]) for v in paired.values()),"draws":draws})
    return out


def select_cases(records,reports,identity_rows):
    cases=[]
    for family in sorted({r["family"] for r in records}):
        candidates=[r for r in records if r["family"]==family and not r["is_zero"]]
        errors={r["id"]:r["dx_mae_px"] for r in reports["baseline"]["samples"]}
        median=statistics.median(errors[r["id"]] for r in candidates)
        chosen=min(candidates,key=lambda r:(abs(errors[r["id"]]-median),r["id"]))
        cases.append({"record":chosen,"kind":"normal","primary":"mixstyle50" if family in HELD else "row_ncc",
                      "rule":"按 baseline 单图 dx MAE，选该形貌非零扫描中最接近中位数的样本"})
    # Explicit tail example, not a representative average.
    r=max((r for r in reports['baseline']['samples'] if r['family']=='curved_lines'),key=lambda r:r['dx_mae_px'])
    chosen=next(v for v in records if v["id"]==r["id"])
    cases.append({"record":chosen,"kind":"normal","primary":"mixstyle50","rule":"baseline 在留出曲线条纹上的最大单图 dx MAE，明确标作尾部失败诊断"})
    for family in ("periodic_grating","steps_mesa","curved_lines"):
        rr=[r for r in identity_rows if r["model"]=="baseline" and r["family"]==family]
        median=statistics.median(r["dx_mae_px"] for r in rr)
        r=min(rr,key=lambda r:(abs(r["dx_mae_px"]-median),r["id"]))
        chosen=next(v for v in records if v["id"]==r["id"])
        cases.append({"record":chosen,"kind":"identity","primary":"aug_reference",
                      "rule":"从 val 构造零漂移输入，按 baseline identity MAE 选该形貌中位附近样本"})
    for i,case in enumerate(cases,1):
        case["number"]=i
    return cases


def case_arrays(args,case,predictions):
    with np.load(args.data/case["record"]["npz"],allow_pickle=False) as z:
        a={k:z[k].copy() for k in ("raw","clean","geometry_raw","dx","valid_mask")}
    if case["kind"]=="identity":
        a["raw"]=a["clean"]+(a["raw"]-a["geometry_raw"])
        a["dx"]=np.zeros_like(a["dx"])
        a["valid_mask"]=np.ones_like(a["valid_mask"]);a["valid_mask"][:,[0,-1]]=False
    outputs={}
    for name in ORDER:
        dx=predictions[name][case["record"]["id"]][case["kind"]]
        corrected=warp_rows(torch.from_numpy(a["raw"])[None,None],torch.from_numpy(dx)[None])[0,0].numpy()
        mask=a["valid_mask"]
        rmse=lambda image:float(np.sqrt(np.mean((image[mask]-a["clean"][mask])**2)))
        outputs[name]={"dx":dx,"corrected":corrected,"dx_mae_px":float(np.abs(dx-a["dx"]).mean()),
                       "before_rmse_nm":rmse(a["raw"]),"after_rmse_nm":rmse(corrected)}
    return a,outputs


def render(args,rows,reports,traces,cases,rendered,bootstrap_rows,summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import Normalize,LinearSegmentedColormap,TwoSlopeNorm
    from matplotlib.font_manager import FontProperties,fontManager
    fontManager.addfont(str(args.font))
    font_name=FontProperties(fname=args.font).get_name()
    plt.rcParams.update({"font.family":font_name,"font.size":10,"axes.titlesize":11,
                         "axes.unicode_minus":False,"pdf.fonttype":42,"axes.spines.top":False,
                         "axes.spines.right":False,"figure.facecolor":"white"})
    cmap=LinearSegmentedColormap.from_list("afm",["#140c08","#5c280d","#a54d1c","#dd904b","#f9d7a7","#fff9ed"])
    cmap.set_bad("#d8dde1")
    errors=plt.get_cmap("magma").copy();errors.set_bad("#d8dde1")
    sorted_rows=sorted(rows,key=lambda r:r["score"])
    names=[r["model"] for r in sorted_rows]
    families=summary["families"]
    before_train=rows[0]["train_metrics"]["no_correction_dx_mae_px"]
    before_held=rows[0]["heldout_metrics"]["no_correction_dx_mae_px"]
    pages=[]
    pdf_path=args.output.parent/f"第三轮纠偏前后对比汇总_{args.tag}.pdf"
    with PdfPages(pdf_path,metadata={"Title":"AFM 第三轮开发验证：纠偏前后对比","Author":"AFM experiment","Subject":"Frozen checkpoint inference; validation development study"}) as pdf:
        def save(fig,stem):
            n=len(pages)+1
            fig.text(.99,.008,f"{n:02d} | val 开发验证 | {args.tag}",ha="right",va="bottom",fontsize=8,color="#65717c")
            pdf.savefig(fig,dpi=160)
            fig.savefig(args.output/f"{stem}.png",dpi=140,bbox_inches="tight")
            pages.append({"page":n,"stem":stem})
            plt.close(fig)

        def text_page(title,blocks,stem):
            fig=plt.figure(figsize=(11.7,8.3))
            fig.text(.07,.91,title,fontsize=23,weight="bold",color="#153b50")
            y=.80
            for heading,text in blocks:
                fig.text(.07,y,heading,fontsize=14,weight="bold",va="top",color="#1e6683")
                fig.text(.07,y-.052,text,fontsize=11,va="top",linespacing=1.7)
                y-=.052+.041*(text.count("\n")+1)+.05
            save(fig,stem)

        text_page("AFM 第三轮训练总结与纠偏前后对比",[
            ("完成范围","12 组 × 20,000 步；batch 8；单种子 20261104；每组 40 次验证。\n六类形貌训练，steps_mesa / curved_lines 作内部留出；仅评测 val。"),
            ("主要发现",f"综合分数最低：row_ncc，{next(r['score'] for r in rows if r['model']=='row_ncc'):.3f}。\n留出形貌 dx MAE 最低：mixstyle50，{next(r['heldout_mae'] for r in rows if r['model']=='mixstyle50'):.3f} px。\n两者存在纠偏能力与零漂移保护的取舍，仍未证明普遍形貌泛化成功。"),
            ("阅读方式","先看整体指标和训练轨迹，再看同输入下的校正与误差图。\n所有校正图均来自 best.pt 的真实推理；同时画出 GT 与预测位移。")],"00_cover")

        fig,ax=plt.subplots(figsize=(11.7,8.3));ax.axis("off")
        table=[[r['model'],f"{r['best_step']:,}",f"{r['score']:.3f}",f"{r['train_mae']:.3f}",f"{r['heldout_mae']:.3f}",f"{r['identity_mae']:.3f}"] for r in sorted_rows]
        tbl=ax.table(cellText=table,colLabels=["方案","best 步数","选择分数","训练族 MAE","留出族 MAE","identity MAE"],bbox=[0,.17,1,.73],cellLoc="center",colWidths=[.25,.14,.14,.16,.16,.15])
        tbl.auto_set_font_size(False);tbl.set_fontsize(11)
        for (i,j),cell in tbl.get_celld().items():
            cell.set_edgecolor("#dce4e8")
            if i==0:cell.set_facecolor("#153b50");cell.set_text_props(color="white",weight="bold")
            elif i%2:cell.set_facecolor("#edf4f7")
        ax.set_title("12 组总体结果：按预先约定的验证分数排列",fontsize=19,pad=24)
        fig.text(.08,.14,"score = 0.5 × 训练六类 MAE + 0.5 × 留出两类 MAE + 0.5 × 八类 identity MAE",fontsize=11)
        fig.text(.08,.09,f"MAE 单位 px；不纠偏的相同形式分数约 {summary['no_correction_score']:.3f}。\n每行均为同一个 score 最优 checkpoint，各列没有分别取最优。",fontsize=10)
        save(fig,"01_model_table")

        fig,axes=plt.subplots(1,3,figsize=(14,8),layout="constrained")
        for ax,key,title,before in zip(axes,("train_mae","heldout_mae","identity_mae"),
                ("训练六类：新表面","内部留出两类","八类零漂移 identity"),(before_train,before_held,0.)):
            ax.barh(names,[r[key] for r in sorted_rows],color=[COLORS.get(n,"#8fa4af") for n in names])
            ax.axvline(before,color="#222",linestyle="--",label=f"不纠偏 {before:.3f}")
            ax.invert_yaxis();ax.set_title(title);ax.set_xlabel("dx MAE (px)");ax.grid(axis="x",alpha=.2)
            ax.legend(fontsize=9)
        fig.suptitle("低位移误差与低误校正，并不由同一个模型同时实现",fontsize=19)
        save(fig,"02_mae_bars")

        for metric,label,stem in (("dx_mae_px","dx MAE 改善率","03_family_dx"),("image_rmse_nm","图像 RMSE 改善率","04_family_rmse")):
            source="no_correction_dx_mae_px" if metric=="dx_mae_px" else "no_correction_image_rmse_nm"
            matrix=np.array([[100*(1-reports[n]['by_family'][f][metric]/reports[n]['by_family'][f][source]) for f in families] for n in names])
            vmax=max(40.,float(np.abs(matrix).max()))
            fig,ax=plt.subplots(figsize=(13,9),layout="constrained")
            image=ax.imshow(matrix,cmap="RdYlGn",norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax),aspect="auto")
            for i in range(len(names)):
                for j in range(len(families)):
                    ax.text(j,i,f"{matrix[i,j]:+.1f}%",ha="center",va="center",fontsize=10)
            ax.set_xticks(range(len(families)),[LABELS[f] for f in families],rotation=30,ha="right")
            ax.set_yticks(range(len(names)),names)
            ax.set_title(f"逐形貌 {label}：相对不纠偏，绿色为改善、红色为恶化",fontsize=16,pad=20)
            fig.colorbar(image,ax=ax,label="改善率 (%)",shrink=.8)
            save(fig,stem)

        fig,axes=plt.subplots(3,4,figsize=(15,10),layout="constrained",sharex=True)
        for name,ax in zip(ORDER,axes.flat):
            trace=traces[name];xx=np.array([s for s,r in trace])/1000;yy=[r['selection_score'] for s,r in trace]
            best=min(trace,key=lambda p:p[1]['selection_score'])
            ax.plot(xx,yy,color=COLORS.get(name,"#4d7689"));ax.scatter(best[0]/1000,best[1]['selection_score'],color="#c8552c",s=30,zorder=3)
            ax.axhline(summary['no_correction_score'],color="#777",linestyle=":",linewidth=.8)
            ax.set_title(f"{name} | best {best[0]:,}");ax.grid(alpha=.2)
            ax.set_xlabel("训练步数 (千)");ax.set_ylabel("score")
        fig.suptitle("完整训练轨迹：多个候选的最优点较早，继续训练并未持续改善开发泛化",fontsize=18)
        save(fig,"05_training_curves")

        fig,axes=plt.subplots(2,2,figsize=(13,9),layout="constrained")
        for name,ax in zip(PRIMARY,axes.flat):
            trace=traces[name];xx=np.array([s for s,r in trace])/1000
            for key,label,color in (("development_train_macro_dx_mae_px","训练族","#2563a5"),
                    ("development_holdout_macro_dx_mae_px","留出族","#c8552c"),("identity_macro_dx_mae_px","identity","#17866b")):
                ax.plot(xx,[r[key] for s,r in trace],label=label,color=color)
            best=min(trace,key=lambda p:p[1]['selection_score'])
            ax.axvline(best[0]/1000,color="#777",linestyle=":")
            ax.set_title(name);ax.set_xlabel("训练步数 (千)");ax.set_ylabel("MAE (px)");ax.grid(alpha=.2);ax.legend()
        fig.suptitle("关键方案分项轨迹：更好的训练族拟合不自动带来留出族收益",fontsize=18)
        save(fig,"06_component_curves")

        fig,axes=plt.subplots(1,2,figsize=(14,8),layout="constrained")
        y=np.arange(len(names));height=.36
        for ax,keys,title,before in ((axes[0],('identity_train_mae','identity_heldout_mae'),"零漂移位移：训练族 / 留出族",None),
                (axes[1],('identity_train_after_rmse_nm','identity_heldout_after_rmse_nm'),"零漂移图像 RMSE：训练族 / 留出族",rows[0]['identity_all_before_rmse_nm'])):
            ax.barh(y-height/2,[r[keys[0]] for r in sorted_rows],height,label="训练六类",color="#4c89ad")
            ax.barh(y+height/2,[r[keys[1]] for r in sorted_rows],height,label="留出两类",color="#d37b55")
            ax.set_yticks(y,names);ax.invert_yaxis();ax.set_title(title);ax.legend();ax.grid(axis="x",alpha=.2)
            ax.set_xlabel("MAE (px)" if before is None else "RMSE (nm)")
            if before is not None:
                ax.axvline(before,color="#222",linestyle=":")
        fig.suptitle("零漂移保护的域差异：identity 来自 val clean + 原噪声，不是 test_zero",fontsize=18)
        save(fig,"07_identity_summary")

        for label,title in (("train","训练六类"),("heldout","内部留出两类")):
            fig,ax=plt.subplots(figsize=(12,8));ax.axis('off')
            content=[]
            for row in sorted_rows:
                m=row[f'{label}_metrics']
                content.append([row['model'],f"{m['image_rmse_nm']:.3f}",f"{m['image_improvement_pct']:+.1f}%",
                                f"{m['dx_nonaffine_mae_px']:.3f}",f"{m['dx_shear_error_across_scan_px']:.3f}",
                                f"{m['p90_sample_mae_px']:.3f}",f"{m['failure_rate_over_2px']:.1%}",f"{m['rq_absolute_error_nm']:.4f}"])
            table=ax.table(cellText=content,colLabels=['方案','RMSE nm','改善率','去仿射 px','线性幅度 px','单图 P90','MAE>2px','Rq偏差 nm'],cellLoc='center',bbox=[0,.12,1,.77],colWidths=[.2,.1,.1,.12,.13,.12,.11,.12])
            table.auto_set_font_size(False);table.set_fontsize(9)
            for (i,j),cell in table.get_celld().items():
                cell.set_edgecolor('#dce4e8')
                if i==0:cell.set_facecolor('#153b50');cell.set_text_props(color='white')
                elif i%2:cell.set_facecolor('#edf4f7')
            ax.set_title(f"{title}：高度误差、尾部风险及几何分解",fontsize=19,pad=20)
            fig.text(.09,.09,"P90 是各扫描平均 MAE 的第 90 百分位；MAE>2 px 仅作诊断。\n线性误差是跨扫描幅度，不能与平均 MAE 直接相加；Rq 衡量高度分布，不代表横向几何正确。",fontsize=10)
            save(fig,f'08_{label}_metrics')

        def show(ax,z,a,title,*,error=False,norm=None,physical=False):
            if norm is None:
                norm=Normalize(min(float(a['raw'].min()),float(a['clean'].min())),max(float(a['raw'].max()),float(a['clean'].max())))
            kw=dict(cmap=errors if error else cmap,norm=norm,interpolation='nearest',origin='upper',aspect='equal')
            if physical:
                kw['extent']=(-.5,383.5,179.5*5.5,-.5*5.5)
            image=ax.imshow(np.ma.array(z,mask=~a['valid_mask']),**kw)
            ax.set_title(title,fontsize=10)
            ax.set_xlabel('x (nm)' if physical else '快轴像素');ax.set_ylabel('y (nm)' if physical else '扫描行')
            ax.tick_params(labelsize=8)
            return image

        for page,start in enumerate((0,4),1):
            fig,axes=plt.subplots(4,4,figsize=(14,11),layout='constrained')
            for i,case in enumerate(cases[start:start+4]):
                a,out=rendered[case['number']]
                family=case['record']['family']
                images=(a['clean'],a['raw'],out['row_ncc']['corrected'],out['mixstyle50']['corrected'])
                before=out['baseline']['before_rmse_nm']
                titles=(f"{LABELS[family]} | GT",f"纠偏前 {before:.3f} nm",f"row_ncc {out['row_ncc']['after_rmse_nm']:.3f} nm",f"mixstyle50 {out['mixstyle50']['after_rmse_nm']:.3f} nm")
                for j in range(4):
                    artist=show(axes[i,j],images[j],a,titles[j]);axes[i,j].set(xlabel='',ylabel='');axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
                fig.colorbar(artist,ax=list(axes[i]),label='高度 (nm)',shrink=.7,pad=.01)
            fig.suptitle(f"前后对比总览 {page}：同一输入、同一有效边界、每行共享高度量程",fontsize=18)
            save(fig,f'09_overview_{page}')

        metrics=[]
        for case in cases:
            a,out=rendered[case['number']];name=case['primary'];p=out[name];before=p['before_rmse_nm']
            fig=plt.figure(figsize=(13,9),layout='constrained')
            grid=fig.add_gridspec(3,3,height_ratios=[1.2,1.1,1])
            axes=[fig.add_subplot(grid[0,i]) for i in range(3)]
            titles=('干净真值 GT',f"纠偏前 | RMSE {before:.3f} nm",f"纠偏后 {name} | RMSE {p['after_rmse_nm']:.3f} nm")
            for ax,z,title in zip(axes,(a['clean'],a['raw'],p['corrected']),titles):image=show(ax,z,a,title)
            fig.colorbar(image,ax=axes,label='高度 (nm)',shrink=.8,pad=.01)
            ee=[np.abs(a['raw']-a['clean']),np.abs(p['corrected']-a['clean'])]
            error_norm=Normalize(0,max(float(v[a['valid_mask']].max()) for v in ee))
            eaxes=[fig.add_subplot(grid[1,i]) for i in range(2)]
            for ax,z,title in zip(eaxes,ee,('校正前绝对误差','校正后绝对误差')):image=show(ax,z,a,title,error=True,norm=error_norm)
            fig.colorbar(image,ax=eaxes,label='绝对高度误差 (nm)',shrink=.8,pad=.01)
            ax=fig.add_subplot(grid[1,2]);ax.axis('off')
            text='同输入方案对比\n方案 / dx MAE px / RMSE nm\n'
            for n in PRIMARY:text+=f"{n}: {out[n]['dx_mae_px']:.3f} / {out[n]['after_rmse_nm']:.3f}\n"
            text+=f"\n主展示改善率 {100*(1-p['after_rmse_nm']/before):+.1f}%\n灰色边界固定，不参与评分。\n像素比例视图，非真实物理比例。"
            ax.text(0,.97,text,va='top',fontsize=10,linespacing=1.6)
            ax=fig.add_subplot(grid[2,:]);ax.plot(a['dx'],color='#111',linewidth=2.1,label='真值 dx')
            for n in PRIMARY:ax.plot(out[n]['dx'],color=COLORS[n],label=n,linewidth=1.4)
            ax.axhline(0,color='#aaa',linestyle=':',linewidth=.8);ax.grid(alpha=.2)
            ax.set(xlabel='扫描行',ylabel='快轴位移 (原始 px)',xlim=(0,len(a['dx'])-1));ax.legend(ncol=5,fontsize=9)
            kind='零漂移 identity' if case['kind']=='identity' else '带漂移扫描'
            title=f"案例 {case['number']:02d} | {LABELS[case['record']['family']]} | {kind}"
            if case['number']==9:title+=' | 尾部失败诊断'
            fig.suptitle(title+'\n'+case['record']['id'],fontsize=15)
            stem=f"case_{case['number']:02d}_{case['kind']}_{case['record']['family']}"
            save(fig,stem)
            arrays={'clean_nm':a['clean'],'raw_nm':a['raw'],'gt_dx_px':a['dx'],'valid_mask':a['valid_mask']}
            curves=[np.arange(len(a['dx'])),a['dx']]
            for n in ORDER:
                q=out[n];arrays[f'{n}_dx_px']=q['dx'];arrays[f'{n}_corrected_nm']=q['corrected'];curves.append(q['dx'])
                metrics.append({'case':case['number'],'sample_id':case['record']['id'],'family':case['record']['family'],
                                'kind':case['kind'],'model':n,**{k:v for k,v in q.items() if k not in ('dx','corrected')}})
            np.savez_compressed(args.output/f'{stem}_data.npz',**arrays)
            np.savetxt(args.output/f'{stem}_dx.csv',np.column_stack(curves),delimiter=',',header='row,gt_dx_px,'+','.join(ORDER))

        for number in (2,4,12):
            case=cases[number-1];a,out=rendered[number]
            fig,axes=plt.subplots(2,7,figsize=(18,7),layout='constrained')
            panels=[('GT',a['clean']),('纠偏前',a['raw'])]+[(f"{n}\nRMSE {out[n]['after_rmse_nm']:.3f} nm\nMAE {out[n]['dx_mae_px']:.3f} px",out[n]['corrected']) for n in ORDER]
            for ax,(title,z) in zip(axes.flat,panels):
                image=show(ax,z,a,title);ax.set(xlabel='',ylabel='');ax.set_xticks([]);ax.set_yticks([])
            fig.colorbar(image,ax=list(axes.flat),label='共享高度 (nm)',shrink=.65,pad=.01)
            fig.suptitle(f"同一输入的全部 12 个方案 | 案例 {number:02d} | {case['record']['id']}",fontsize=17)
            save(fig,f'12_all_models_case_{number:02d}')

        for number in (2,8):
            case=cases[number-1];a,out=rendered[number]
            fig,axes=plt.subplots(1,4,figsize=(12,11),layout='constrained')
            for ax,z,title in zip(axes,(a['clean'],a['raw'],out['row_ncc']['corrected'],out['mixstyle50']['corrected']),
                                    ('GT','纠偏前','row_ncc','mixstyle50')):image=show(ax,z,a,title,physical=True)
            fig.colorbar(image,ax=list(axes),label='高度 (nm)',shrink=.65,pad=.01)
            fig.suptitle(f"真实物理比例：x/y 轴使用相同 nm 尺度 | 案例 {number:02d}",fontsize=17)
            save(fig,f'13_physical_case_{number:02d}')

        text_page('统计边界与后续验证',[
            ('这些图能够说明什么','所有图来自冻结 best.pt 的实际推理；高度面板共享量程、误差面板共享量程。\n八类常规案例按 baseline 非零单图 MAE 的中位附近规则挑选；尾部案例另行标明。'),
            ('这些图与数据不能证明什么','本次是已用于 checkpoint 选择的 val 开发验证；不是独立盲测。\n仅一个训练种子；内部留出仅 8 个独立表面。没有评测三类最终留出形貌。'),
            ('建议保留的候选','row_ncc：纠偏能力路线；mixstyle50 / aug_reference：降低跨形貌误改的路线。\n先换内部留出折并重复种子，再决定完整八类训练；不根据单个示例定最终模型。')], '14_limitations')
    write_csv(args.output/'case_metrics.csv',metrics)
    (args.output/'pdf_pages.json').write_text(json.dumps(pages,ensure_ascii=False,indent=2)+'\n')
    return pdf_path,pages,metrics


def write_report(args,rows,reports,traces,audits,bootstrap_rows,pdf_path,summary):
    by={r['model']:r for r in rows};b=by['baseline'];n=by['row_ncc'];m=by['mixstyle50'];a=by['aug_reference'];s=by['small_only']
    change=lambda x,y:100*(x/y-1)
    before_train=b['train_metrics']['no_correction_dx_mae_px'];before_held=b['heldout_metrics']['no_correction_dx_mae_px']
    rank=sorted(rows,key=lambda r:r['score'])
    rel=args.output.name
    lines=[f"# AFM 第三轮训练总结报告（{args.tag}）",'',
        '本报告覆盖 `runs/generalization_v3_dev` 的 12 组开发实验。依据实际 checkpoint、40 次验证 JSON、',
        '冻结 val 评估、训练日志与重新核对的推理结果撰写；本次没有继续训练或更新权重。',
        f'图册：[纠偏前后对比汇总 PDF]({pdf_path.name})；完整指标与审计：[{rel}/metrics_and_audit.json]({rel}/metrics_and_audit.json)。','',
        '## 1. 主要结论','',
        '**12 组训练与开发评估全部完成；纠偏能力和跨形貌误校正仍存在明显取舍，尚不能宣称可靠泛化。**','',
        f"- **row_ncc 的预设综合分数最低：{n['score']:.4f}**，相对 baseline 的 {b['score']:.4f} 降低 {100*(1-n['score']/b['score']):.1f}%。"
        f"训练六类 MAE 从 {b['train_mae']:.3f} 降到 {n['train_mae']:.3f} px（降低 {100*(1-n['train_mae']/b['train_mae']):.1f}%）。",
        f"- **mixstyle50 的留出两类 MAE 最低：{m['heldout_mae']:.3f} px**，相对 baseline 降低 {100*(1-m['heldout_mae']/b['heldout_mae']):.1f}%，"
        f"相对不纠偏的 {before_held:.3f} px 降低 {100*(1-m['heldout_mae']/before_held):.1f}%。"
        f"但留出图像 RMSE 为 {m['heldout_metrics']['image_rmse_nm']:.3f} nm，仍高于原图 {m['heldout_metrics']['no_correction_image_rmse_nm']:.3f} nm。",
        f"- **增强不能一概视作有效。** surface_only 改善了训练族拟合，却没有改善留出 MAE（{by['surface_only']['heldout_mae']:.3f} vs baseline {b['heldout_mae']:.3f} px）；"
        f"完整 aug_reference 更保守，留出 MAE 为 {a['heldout_mae']:.3f} px、整体 identity MAE 为 {a['identity_mae']:.3f} px。",
        f"- **small_only 的 identity MAE 最低（{s['identity_mae']:.3f} px），同时接近不纠偏。** "
        f"训练族 MAE 为 {s['train_mae']:.3f} px，不纠偏为 {before_train:.3f} px；不能把低误校正直接解释为纠偏成功。",
        '- 建议保留 row_ncc 作为纠偏能力候选，mixstyle50 / aug_reference 作为跨形貌保守性候选；先换内部留出折及重复种子，再决定全八类训练。','',
        '## 2. 本轮实际协议与完成状态','',
        '**这是开发验证，不是对最终三类未知形貌的独立测试。** 六类在线训练：周期/非周期光栅、孤立线、孔阵列、分形粗糙面、颗粒。',
        '原八类中的 `steps_mesa`、`curved_lines` 从训练中移除，只在原固定 val 中用于内部未知族验证。',
        '所有模型评估同一批 64 张扫描、32 个独立干净表面；训练族 48 张/24 表面，留出族 16 张/8 表面。',
        '每个表面两个扫描版本，不把它们当作独立表面。各模型的完整样本 ID 已核对。','',
        'identity 输入为 `val clean + (val raw - val geometry_raw)`，即保留相同噪声但令真实漂移为零。',
        '共 64 个 identity 视图、32 个基础表面；这是 val identity，不是 test_zero。',
        '本轮没有评估 test_shape_ood 中的 rings / polygon_mesa / mixed，也没有评估 test_drift_ood；不能根据本报告声称这些测试域已经改善。','',
        '共同设置：180×384；x/y 间距 1.0/5.5 nm；高度单位 nm，dx 单位快轴 px；在线数据、batch 8、workers 2、',
        'AdamW、初始学习率 3e-4、余弦调度、CUDA/AMP。每组 20,000 循环步、40 次验证，共 240,000 步、',
        '1,920,000 个保留训练轨迹的主样本位置。中断恢复可能产生重复计算，不能据此计算实际总 GPU 计费时间。','',
        'checkpoint 选择公式预先固定为：','',
        '```text','score = 0.5 × val 训练六类宏平均 dx MAE',
        '      + 0.5 × val 留出两类宏平均 dx MAE',
        '      + 0.5 × val 八类 identity 宏平均 dx MAE','```','',
        '模型与 checkpoint 均可能适配这批开发验证数据；下面的差异是开发期观察。第二轮使用八类训练，',
        '本轮只使用六类且选择公式不同，不宜把两轮的 baseline 数字直接当作同协议对照。','',
        '| 组别 | best 步数 | last 步数 | 验证次数 | 参数量 | 调度器有效推进 |',
        '|---|---:|---:|---:|---:|---:|']
    for name in ORDER:
        z=audits[name]
        lines.append(f"| {name} | {z['best_step']} | {z['last_step']} | {z['validation_count']} | {z['parameter_count']:,} | {z['scheduler_updates']} |")
    lines += ['',
        '已核对 best.pt 步数与最小验证分数位置一致、last.pt 步数为 20,000、冻结评估使用同一 best；',
        '全部数据指纹一致，checkpoint 权重及逐图指标有限，启动器最终失败清单为空。',
        'AMP 允许因非有限梯度跳过更新，调度器计数可能小于循环步数；这不是训练提前结束。',
        '失败清单为空也不能证明历史上没有中断。','',
        '## 3. 12 组总体指标','',
        '以下各列对应同一个 score 最优 checkpoint，不是为每个指标分别挑最优步。MAE 单位 px，越低越好。','',
        '| 方案 | score | 训练族 MAE | 留出族 MAE | 八类 identity MAE | best 步数 |',
        '|---|---:|---:|---:|---:|---:|',
        f"| 不纠偏 | {summary['no_correction_score']:.4f} | {before_train:.3f} | {before_held:.3f} | 0.000 | — |"]
    for r in rank:
        lines.append(f"| {r['model']} | {r['score']:.4f} | {r['train_mae']:.3f} | {r['heldout_mae']:.3f} | {r['identity_mae']:.3f} | {r['best_step']} |")
    lines += ['',f"![整体 MAE 对比]({rel}/02_mae_bars.png)",'',
        '## 4. 前后图像误差、尾部与几何分解','',
        '每张扫描先在固定 GT 有效区计算 RMSE，再对扫描/形貌平均；不合并所有像素计算一个全局值。',
        '改善率为 `100 × (1 - 校正 RMSE / 原图 RMSE)`，负值为恶化。','',
        '| 方案 | 训练族前→后 RMSE nm | 改善 | 留出族前→后 RMSE nm | 改善 |',
        '|---|---:|---:|---:|---:|']
    for r in rank:
        t=r['train_metrics'];h=r['heldout_metrics']
        lines.append(f"| {r['model']} | {t['no_correction_image_rmse_nm']:.3f} → {t['image_rmse_nm']:.3f} | {t['image_improvement_pct']:+.1f}% | {h['no_correction_image_rmse_nm']:.3f} → {h['image_rmse_nm']:.3f} | {h['image_improvement_pct']:+.1f}% |")
    lines += ['',
        f"row_ncc 在训练六类的图像 RMSE 改善为 {n['train_metrics']['image_improvement_pct']:.1f}%，"
        f"但在留出两类恶化 {abs(n['heldout_metrics']['image_improvement_pct']):.1f}%。其综合分数领先主要不能被解释为跨形貌全面领先。",
        f"mixstyle50 的留出 dx MAE 已优于不纠偏，但图像 RMSE 仍恶化 {abs(m['heldout_metrics']['image_improvement_pct']):.1f}%；"
        '位移均值误差下降与高度图净收益需要同时衡量。','',
        '| 方案 | 留出去仿射 MAE px | 留出线性误差幅度 px | 留出单图 P90 px | 留出 MAE>2px | 留出 Rq 绝对偏差 nm |',
        '|---|---:|---:|---:|---:|---:|']
    for r in rank:
        h=r['heldout_metrics']
        lines.append(f"| {r['model']} | {h['dx_nonaffine_mae_px']:.3f} | {h['dx_shear_error_across_scan_px']:.3f} | {h['p90_sample_mae_px']:.3f} | {h['failure_rate_over_2px']:.1%} | {h['rq_absolute_error_nm']:.4f} |")
    lines += ['',
        'P90 是各扫描平均 MAE 的第 90 百分位；2 px 仅是沿用的诊断阈值，不是 AFM 计量合格线。',
        '线性误差表示投影到 -0.5…0.5 行坐标后的跨扫描幅度，不能与平均 MAE 相加。',
        'Rq 是高度分布统计，不能单独证明横向几何正确；插值也会改变 Rq。','',
        '## 5. 两类留出形貌并不表现一致','',
        '| 方案 | 台阶 MAE px | 台阶 RMSE nm | 曲线条纹 MAE px | 曲线条纹 RMSE nm |',
        '|---|---:|---:|---:|---:|',
        '| 不纠偏 | '+ ' | '.join(f"{reports['baseline']['by_family'][f][k]:.3f}" for f in HELD for k in ('no_correction_dx_mae_px','no_correction_image_rmse_nm'))+' |']
    for r in rank:
        lines.append('| '+r['model']+' | '+' | '.join(f"{reports[r['model']]['by_family'][f][k]:.3f}" for f in HELD for k in ('dx_mae_px','image_rmse_nm'))+' |')
    lines += ['',
        'row_ncc 在留出台阶上表现较好；曲线条纹上则仍出现大幅误校正，推高了图像误差。',
        'mixstyle50/aug_reference 降低曲线条纹误改，但没有在两类留出形貌上同时取得所有指标最优。',
        '因此不应把两类宏平均值写成对任意未知形貌都成立的能力。','',
        f"![逐形貌图像收益]({rel}/04_family_rmse.png)",'',
        '## 6. identity：误校正集中在哪里','',
        '下表“原图→校正图 RMSE”使用重新推理的全 64 个 val identity 视图，统一使用零漂移 GT 有效区',
        '（左右各排除一个像素），没有用预测结果改变掩膜，也没有读取 test_zero。','',
        '| 方案 | 训练族 identity MAE px | 留出族 identity MAE px | 整体 identity RMSE 原→后 nm |',
        '|---|---:|---:|---:|']
    for r in rank:
        lines.append(f"| {r['model']} | {r['identity_train_mae']:.3f} | {r['identity_heldout_mae']:.3f} | {r['identity_all_before_rmse_nm']:.3f} → {r['identity_all_after_rmse_nm']:.3f} |")
    lines += ['',
        f"row_ncc 的留出族 identity MAE 为 {n['identity_heldout_mae']:.3f} px，"
        f"baseline 为 {b['identity_heldout_mae']:.3f} px；其源族收益并没有自动提供未知形貌的零漂移保护。",
        f"aug_reference 的整体 identity MAE 为 {a['identity_mae']:.3f} px，优于 mixstyle50 的 {m['identity_mae']:.3f} px。",
        '这些视图共享 val 基础表面，不能当作额外独立测试样本增加统计样本量。','',
        '## 7. 消融说明与训练轨迹','',
        f"- **surface_only 对比 baseline：** 训练族 MAE 变化 {change(by['surface_only']['train_mae'],b['train_mae']):+.1f}%，"
        f"留出族变化 {change(by['surface_only']['heldout_mae'],b['heldout_mae']):+.1f}%。说明本折的单独表面变换主要帮助源族拟合。",
        f"- **balanced 对比 aug_reference：** 恢复较低零漂移采样概率后，训练族改善，但留出族 MAE 从 {a['heldout_mae']:.3f} 升至 {by['balanced']['heldout_mae']:.3f} px；不能预设“更平衡”就更泛化。",
        f"- **MixStyle p=.5 对比 balanced：** 留出 MAE 变化 {change(m['heldout_mae'],by['balanced']['heldout_mae']):+.1f}%，"
        f"整体 identity MAE 变化 {change(m['identity_mae'],by['balanced']['identity_mae']):+.1f}%，但训练族 MAE 变化 {change(m['train_mae'],by['balanced']['train_mae']):+.1f}%。",
        '- **随机表面：** random25/random50 相比 balanced 有局部收益，但没有超越本轮更好的留出候选。替换概率还改变命名训练族的曝光量，不能把结果只归因于“几何更多”。',
        '- **逐行编码器：** row_encoder 没有形成纠偏与泛化的整体优势，限制跨行编码上下文本身不足以解决失配。',
        f"- **逐行相关归一化：** row_ncc 是综合分数最低的方案，值得保留；但它的留出 MAE {n['heldout_mae']:.3f} px 仍略高于不纠偏的 {before_held:.3f} px。",'',
        '多组 best 出现在 500–4,000 步，虽然训练均完成了 20,000 步。应从完整轨迹看开发误差变化，',
        '不能把早期 best 误读成训练中断，也不能仅比较最后一步而忽略预先约定的模型选择。',
        '单种子及非完整因子设计限制了结构/增强独立因果结论；不同方案的最优 checkpoint 时间也不同。','',
        f"![完整训练轨迹]({rel}/05_training_curves.png)",'',
        '## 8. 探索性表面 bootstrap','',
        '按形貌分层，对独立表面配对重采样，保留同表面的两个扫描版本；20,000 次，种子 20261107。',
        '每次重算逐形貌均值再宏平均，以下为差值的 2.5%/97.5% 百分位区间，负值表示前一个方案更好。','',
        '| 分组 | 比较 | MAE 差值 px | 95% 探索区间 px | 独立表面数 |',
        '|---|---|---:|---|---:|']
    for r in bootstrap_rows:
        lines.append(f"| {'训练族' if r['group']=='train' else '留出族'} | {r['comparison']} | {r['delta_mae_px']:+.3f} | [{r['low_95_px']:+.3f}, {r['high_95_px']:+.3f}] | {r['n_surfaces']} |")
    lines += ['',
        '**这些区间不能作确认性泛化证明。** checkpoint 与方案已用同一 val 开发数据选择；区间只在已选模型固定的条件下',
        '描述表面重采样变化，不覆盖训练种子、模型选择或域变化不确定性。样本很少，没有多重比较校正。','',
        '## 9. 可视化图册的内容与选择规则','',
        f'完整 PDF 共 {summary["pdf_page_count"]} 页，包含：总体分数表、逐形貌收益热图、40 点训练轨迹、identity 指标、',
        '八类形貌前后总览、12 个详细案例、三组同输入的全 12 模型比较、两张真实物理比例图与限制说明。',
        '每个详细案例均含 GT、纠偏前、实际校正后、统一量程的绝对误差图，以及 GT/四个代表模型的位移曲线。',
        '常规案例按 baseline 单图 dx MAE 最接近该形貌非零扫描中位数挑选；另单列 baseline 最差曲线条纹作为尾部诊断，',
        'identity 案例同样按该形貌 baseline 中位附近规则选择。它们是说明性案例，不替代全体统计。','',
        'PDF 提供逐页书签，并内嵌总体、逐形貌、identity、案例与 bootstrap CSV，便于单独分享和复核。',
        '高度图共享样本内色标，误差图共享样本内误差色标；灰色是固定 GT 无效边界。主要图按像素比例显示，',
        '真实物理比例图使用相同 nm 轴尺度，避免把 1.0/5.5 nm 的非等距像素误认成真实长宽。','',
        f"![前后总览 1]({rel}/09_overview_1.png)",'',f"![前后总览 2]({rel}/09_overview_2.png)",'',
        '## 10. 后续建议','',
        '1. 保留 row_ncc、mixstyle50、aug_reference，加 baseline 作对照，在其他内部留出折（例如 hole_array/particles）重复，而不是直接把当前三类测试形貌纳入训练。',
        '2. 对候选重复至少三个训练种子，报告源族纠偏、留出族误改、identity 与图像净收益的均值和波动。先冻结方案再评测测试域。',
        '3. row_ncc + MixStyle 可以作为新组合假设，但本轮没有训练该组合，不能声称叠加一定更好；若尝试需独立对照。',
        '4. 对曲线条纹优先检查真实形貌倾斜与漂移线性项的不可辨识性；若追求真实定量能力，需要重复/正反向扫描或独立参考。',
        '5. 本轮不能提供 rings/polygon_mesa/mixed 或漂移 OOD 的新结论；最终仍需独立审计集。','',
        '## 11. 原始材料与复核入口','',
        f'- [完整指标、checkpoint 哈希、推理核对与选择规则]({rel}/metrics_and_audit.json)',
        f'- [总体比较 CSV]({rel}/summary.csv)',f'- [逐形貌完整指标 CSV]({rel}/by_family.csv)',
        f'- [val identity 逐图指标 CSV]({rel}/identity_samples.csv)',f'- [说明性案例逐模型指标 CSV]({rel}/case_metrics.csv)',
        f'- [表面 bootstrap CSV]({rel}/bootstrap.csv)',f'- [PDF 页码与 PNG 索引]({rel}/pdf_pages.json)',
        '- 原始训练目录：`runs/generalization_v3_dev/<方案>_seed20261104/`。',
        '- 每个案例同时导出 `_data.npz` 与 `_dx.csv`，保存浮点高度与所有模型的位移，不能以 PNG 替代定量数据。','',
        '本次重新推理仅使用冻结 best.pt；所有 64 张 val 扫描的 dx MAE/图像 RMSE、逐形貌 identity MAE',
        '均与原保存结果核对，容差为 0.002 + 0.1% 相对误差。没有改变原始评测文件或训练权重。','',
        '复现需 PyTorch、NumPy、Matplotlib 与中文字体；本次绘图依赖从 `/tmp/afm_comparison_plotting` 加载，没有修改训练环境。','',
        '```bash', 'PYTHONPATH=/tmp/afm_comparison_plotting python make_v3_training_report.py \\',
        '  --device cpu --tag reproduced --output reports/generalization_v3_summary_reproduced', '```','',
        '以上重算会生成新目录中的图像与数据；报告/PDF 名称使用 --tag（默认 20261107），复现时请使用不同 --tag，避免覆盖交付文件。','']
    report_path=args.output.parent/f'训练总结报告_{args.tag}.md'
    report_path.write_text('\n'.join(lines))
    return report_path


def finalize_pdf(pdf_path,output,pages):
    from pypdf import PdfReader,PdfWriter
    writer=PdfWriter(clone_from=PdfReader(pdf_path))
    labels={'00_cover':'训练总结与主要结论','01_model_table':'12 组总体指标','02_mae_bars':'训练族 / 留出族 / identity MAE',
            '03_family_dx':'逐形貌位移收益','04_family_rmse':'逐形貌图像收益','05_training_curves':'完整训练轨迹',
            '06_component_curves':'关键方案分项轨迹','07_identity_summary':'零漂移保护',
            '08_train_metrics':'训练族尾部与几何误差','08_heldout_metrics':'留出族尾部与几何误差',
            '09_overview_1':'前后对比总览 1','09_overview_2':'前后对比总览 2','14_limitations':'限制与后续验证'}
    for entry in pages:
        writer.add_outline_item(labels.get(entry['stem'],entry['stem']),entry['page']-1)
    for filename in ('summary.csv','by_family.csv','identity_samples.csv','case_metrics.csv','bootstrap.csv','pdf_pages.json'):
        writer.add_attachment(filename,(output/filename).read_bytes())
    temp=pdf_path.with_suffix('.indexed.tmp.pdf')
    with temp.open('wb') as fh:writer.write(fh)
    temp.replace(pdf_path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--runs',type=Path,default=ROOT/'runs/generalization_v3_dev')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/generalization_v3_summary_20261107')
    parser.add_argument('--tag',default='20261107')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--font',type=Path,default=Path('/tmp/afm_comparison_plotting/NotoSansSC-Regular.ttf'))
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output directory must be new or empty')
    if any((args.output.parent/name).exists() for name in
           (f'训练总结报告_{args.tag}.md',f'第三轮纠偏前后对比汇总_{args.tag}.pdf')):
        parser.error('Report/PDF already exists; use a different --tag and --output')
    if not args.font.is_file():parser.error('Chinese font missing; provide --font')
    if args.device=='cuda' and not torch.cuda.is_available():parser.error('CUDA unavailable')
    torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=True)
    records,families,train,audits,reports,traces,checkpoints,rows=audit(args)
    print('Audit passed: 12 complete runs; val only; same sample IDs and fingerprint.',flush=True)
    predictions,identity_rows,discrepancy=infer(args,records,checkpoints,reports,rows)
    boot=bootstrap(records,reports,rows)
    cases=select_cases(records,reports,identity_rows)
    rendered={c['number']:case_arrays(args,c,predictions) for c in cases}
    summary={'created_at':datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),'tag':args.tag,'device':args.device,
             'operation':'checkpoint audit, frozen inference and plotting; zero optimizer updates',
             'protocol':'six training families, two source holdout families; val only; no test evaluation',
             'families':families,'training_families':train,'heldout_families':list(HELD),
             'n_val_scans':len(records),'n_surfaces':len({r['surface_id'] for r in records}),
             'no_correction_score':.5*rows[0]['train_metrics']['no_correction_dx_mae_px']+.5*rows[0]['heldout_metrics']['no_correction_dx_mae_px'],
             'audits':audits,'models':rows,'bootstrap':boot,'inference_max_absolute_discrepancy':discrepancy,'cases':cases}
    (args.output/'metrics_and_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    write_csv(args.output/'summary.csv',[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in rows])
    write_csv(args.output/'by_family.csv',[{'model':n,'family':f,**g,'identity_mae_px':next(r for r in rows if r['model']==n)['identity_by_family'][f]} for n in ORDER for f,g in reports[n]['by_family'].items()])
    write_csv(args.output/'identity_samples.csv',identity_rows)
    write_csv(args.output/'bootstrap.csv',boot)
    print('Inference and numerical checks passed; rendering PDF.',flush=True)
    pdf,pages,metrics=render(args,rows,reports,traces,cases,rendered,boot,summary)
    finalize_pdf(pdf,args.output,pages)
    summary['pdf_page_count']=len(pages);summary['pdf_sha256']=sha(pdf)
    report=write_report(args,rows,reports,traces,audits,boot,pdf,summary)
    summary['report_sha256']=sha(report);summary['source_sha256']=sha(Path(__file__))
    (args.output/'metrics_and_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'report':str(report),'pdf':str(pdf),'pages':len(pages),'cases':len(cases),'inference_discrepancy':discrepancy},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
