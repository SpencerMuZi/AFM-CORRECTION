"""Render reproducible AFM before/after figures from frozen checkpoints, without training."""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import torch
from tqdm import tqdm

from afm_exp.model import DriftCorrector,warp_rows

ROOT=Path(__file__).resolve().parent
VARIANTS=("baseline","aug","matching","regularized","combined")
COLORS={"baseline":"#0072B2","aug":"#D55E00","matching":"#009E73",
        "regularized":"#CC79A7","combined":"#8B6B00"}
SPECS=(
    ("test_id","periodic_grating","baseline","Seen shape / grating"),
    ("test_id","hole_array","baseline","Seen shape / hole array"),
    ("test_id","isolated_lines","baseline","Seen shape / isolated lines"),
    ("test_drift_ood","particles","baseline","Unseen drift / particles"),
    ("test_shape_ood","mixed","aug","Unseen shape / mixed"),
    ("test_shape_ood","polygon_mesa","aug","Unseen shape / polygon mesa"),
    ("test_zero","curved_lines","aug","Zero drift / seen shape"),
    ("test_zero","polygon_mesa","aug","Zero drift / unseen shape"),
)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=ROOT/"data")
    ap.add_argument("--runs",type=Path,default=ROOT/"runs/generalization_v2")
    ap.add_argument("--output",type=Path,default=ROOT/"reports/correction_comparisons_20261106")
    ap.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--dpi",type=int,default=180)
    args=ap.parse_args()
    if args.threads<1 or args.dpi<72:
        ap.error("threads must be positive and dpi must be at least 72")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap,Normalize
    except ImportError as exc:
        raise SystemExit("Optional plotting dependency missing: python -m pip install matplotlib") from exc
    if args.output.exists() and any(args.output.iterdir()):
        ap.error("Output directory is not empty; choose a new --output")
    if args.device=="cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable; use --device cpu")
    torch.set_num_threads(args.threads)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,
                         "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    cmap=LinearSegmentedColormap.from_list("afm_height",["#140c08","#5c280d","#a54d1c","#dd904b","#f9d7a7","#fff9ed"])
    cmap.set_bad("#dedede")
    error_cmap=plt.get_cmap("magma").copy()
    error_cmap.set_bad("#dedede")
    reports={v:json.loads((args.runs/f"{v}_seed20261104/evaluation/all_metrics.json").read_text()) for v in VARIANTS}
    generation=json.loads((args.data/"generation_config.json").read_text())
    manifests={s:{r["id"]:r for r in map(json.loads,(args.data/f"manifests/{s}.jsonl").read_text().splitlines())}
               for s in {x[0] for x in SPECS}}
    cases=[]
    for number,(split,family,primary,title) in enumerate(SPECS,1):
        rows=[r for r in reports[primary]["splits"][split]["samples"]
              if r["family"]==family and (split=="test_zero" or not manifests[split][r["id"]]["is_zero"])]
        def score(r):
            return r["dx_mae_px"] if split=="test_zero" else 1-r["image_rmse_nm"]/r["no_correction_image_rmse_nm"]
        median=statistics.median(score(r) for r in rows)
        record=min(rows,key=lambda r:(abs(score(r)-median),r["id"]))
        manifest=manifests[split][record["id"]]
        with np.load(args.data/manifest["npz"],allow_pickle=False) as z:
            arrays={k:z[k].copy() for k in ("clean","raw","dx","valid_mask")}
        cases.append({"number":number,"split":split,"family":family,"primary":primary,"title":title,
                      "id":record["id"],"manifest":manifest,"arrays":arrays,"predictions":{},"metrics":{},
                      "selection_rule":"nearest family median of per-image dx MAE" if split=="test_zero"
                                       else "nearest family median of image RMSE improvement among nonzero scans"})
    checkpoints={}
    with torch.inference_mode():
        for variant in tqdm(VARIANTS,desc="Checkpoint inference",unit="model"):
            path=args.runs/f"{variant}_seed20261104/best.pt"
            ck=torch.load(path,map_location=args.device,weights_only=False)
            for key in ("rows","cols","x_pitch_nm","y_pitch_nm"):
                if ck["generation"][key]!=generation[key]:
                    raise ValueError(f"Checkpoint/data mismatch for {key}")
            if ck["step"]!=reports[variant]["step"]:
                raise ValueError("Checkpoint differs from frozen evaluation")
            model=DriftCorrector(**ck["model_config"]).to(args.device).eval()
            model.load_state_dict(ck["model"],strict=True)
            checkpoints[variant]={"path":str(path.resolve()),"step":ck["step"],
                                  "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
            for case in cases:
                a=case["arrays"]
                raw=torch.from_numpy(a["raw"])[None,None].to(args.device)
                dx=model(raw)[-1]
                corrected=warp_rows(raw,dx)[0,0].cpu().numpy()
                predicted=dx[0].cpu().numpy()
                mask=a["valid_mask"]
                rmse=lambda x:float(np.sqrt(np.mean((x[mask]-a["clean"][mask])**2)))
                before=rmse(a["raw"])
                after=rmse(corrected)
                error=float(np.abs(predicted-a["dx"]).mean())
                old=next(r for r in reports[variant]["splits"][case["split"]]["samples"] if r["id"]==case["id"])
                if not np.isclose(error,old["dx_mae_px"],atol=.002,rtol=.001):
                    raise ValueError(f"Recomputed displacement differs from evaluation: {variant} / {case['id']}")
                if not np.isclose(after,old["image_rmse_nm"],atol=.002,rtol=.001):
                    raise ValueError(f"Recomputed image RMSE differs from evaluation: {variant} / {case['id']}")
                case["predictions"][variant]={"dx":predicted,"corrected":corrected}
                case["metrics"][variant]={"before_rmse_nm":before,"after_rmse_nm":after,"dx_mae_px":error,
                                           "image_rmse_improvement_pct":100*(1-after/before)}
            del model,ck
    args.output.mkdir(parents=True,exist_ok=True)

    def norm(case):
        a=case["arrays"]
        return Normalize(float(min(a["clean"].min(),a["raw"].min())),float(max(a["clean"].max(),a["raw"].max())))

    def show(ax,z,case,title,*,error=False,normalization=None,physical=False):
        image=np.ma.array(z,mask=~case["arrays"]["valid_mask"])
        kwargs={"origin":"upper","interpolation":"nearest","cmap":error_cmap if error else cmap,
                "norm":normalization if normalization is not None else norm(case)}
        if physical:
            h,w=z.shape; xp,yp=generation["x_pitch_nm"],generation["y_pitch_nm"]
            kwargs.update(extent=(-.5*xp,(w-.5)*xp,(h-.5)*yp,-.5*yp),aspect="equal")
        else:
            kwargs["aspect"]="equal"
        artist=ax.imshow(image,**kwargs)
        ax.set_title(title)
        ax.set_xlabel("x (nm)" if physical else "Column (px)")
        ax.set_ylabel("y (nm)" if physical else "Scan row")
        ax.tick_params(labelsize=8)
        return artist

    def save(fig,stem):
        fig.savefig(args.output/f"{stem}.png",dpi=args.dpi,facecolor="white")
        fig.savefig(args.output/f"{stem}.pdf",facecolor="white")
        plt.close(fig)

    summary=[]
    for case in tqdm(cases,desc="Rendering comparisons",unit="case"):
        number=case["number"];primary=case["primary"];a=case["arrays"]
        p=case["predictions"][primary];m=case["metrics"][primary]
        stem=f"case_{number:02d}_{case['split']}_{case['family']}"
        case["stem"]=stem
        fig=plt.figure(figsize=(12.8,9.0),layout="constrained")
        grid=fig.add_gridspec(3,3,height_ratios=[1.2,1.2,1.0])
        top=[fig.add_subplot(grid[0,j]) for j in range(3)]
        image=show(top[0],a["clean"],case,"Clean GT")
        show(top[1],a["raw"],case,f"Before | RMSE {m['before_rmse_nm']:.3f} nm")
        show(top[2],p["corrected"],case,f"After: {primary} | RMSE {m['after_rmse_nm']:.3f} nm")
        fig.colorbar(image,ax=top,label="Height (nm)",shrink=.8,pad=.01)
        errors=[np.abs(a["raw"]-a["clean"]),np.abs(p["corrected"]-a["clean"])]
        error_norm=Normalize(0,max(float(x[a["valid_mask"]].max()) for x in errors))
        err_axes=[fig.add_subplot(grid[1,j]) for j in range(2)]
        artist=show(err_axes[0],errors[0],case,"Absolute error: before",error=True,normalization=error_norm)
        show(err_axes[1],errors[1],case,"Absolute error: after",error=True,normalization=error_norm)
        fig.colorbar(artist,ax=err_axes,label="Absolute height error (nm)",shrink=.8,pad=.01)
        metrics_ax=fig.add_subplot(grid[1,2]);metrics_ax.axis("off")
        metrics_ax.text(0,.95,"Quantitative comparison",fontsize=12,weight="bold",va="top")
        metrics_ax.text(0,.77,f"Model: {primary}\nCheckpoint step: {checkpoints[primary]['step']:,}\n"
                        f"dx MAE: {m['dx_mae_px']:.3f} px\nRMSE improvement: {m['image_rmse_improvement_pct']:+.1f}%\n"
                        f"GT-valid area: {a['valid_mask'].mean():.1%}\n\n"
                        "Gray: same GT-invalid border\nAll height panels share one scale.\n"
                        "Both error panels share one scale.\nNo row flattening or pixel generation.",
                        fontsize=10,va="top",linespacing=1.6)
        curve=fig.add_subplot(grid[2,:])
        curve.plot(a["dx"],color="#222222",linewidth=1.9,label="GT dx")
        curve.plot(p["dx"],color=COLORS[primary],linewidth=1.6,label=f"Predicted dx ({primary})")
        curve.axhline(0,color="#777777",linewidth=.7,linestyle=":")
        limit=max(1.,float(max(np.abs(a["dx"]).max(),np.abs(p["dx"]).max()))*1.1)
        curve.set(xlabel="Scan row",ylabel="dx (original x pixels)",ylim=(-limit,limit),xlim=(0,len(a["dx"])-1))
        curve.grid(alpha=.2);curve.legend(loc="best",ncol=2)
        fig.suptitle(f"Case {number:02d} | {case['title']}\n{case['id']}",fontsize=14,weight="bold")
        fig.supxlabel(f"Pixel aspect view | x pitch {generation['x_pitch_nm']} nm, y pitch {generation['y_pitch_nm']} nm | Actual frozen-checkpoint inference",fontsize=9)
        save(fig,stem)
        exported={"raw_nm":a["raw"],"clean_nm":a["clean"],"true_dx_px":a["dx"],"gt_valid_mask":a["valid_mask"]}
        curves=[np.arange(len(a["dx"])),a["dx"]]
        for variant in VARIANTS:
            q=case["predictions"][variant]
            exported[f"{variant}_dx_px"]=q["dx"]
            exported[f"{variant}_corrected_nm"]=q["corrected"]
            curves.append(q["dx"])
            summary.append({"case":number,"sample_id":case["id"],"split":case["split"],"family":case["family"],
                            "model":variant,"checkpoint_step":checkpoints[variant]["step"],**case["metrics"][variant]})
        np.savez_compressed(args.output/f"{stem}_data.npz",**exported)
        np.savetxt(args.output/f"{stem}_dx.csv",np.column_stack(curves),delimiter=",",fmt="%.7g",
                   header="row,gt_dx_px,"+",".join(v+"_dx_px" for v in VARIANTS))

    for page,start in enumerate((0,4),1):
        subset=cases[start:start+4]
        fig,axes=plt.subplots(4,3,figsize=(12.0,10.8),layout="constrained")
        for row,case in enumerate(subset):
            a=case["arrays"];primary=case["primary"];m=case["metrics"][primary]
            titles=[f"{case['number']:02d} | {case['family']} | GT",f"Before: {m['before_rmse_nm']:.3f} nm",
                    f"{primary}: {m['after_rmse_nm']:.3f} nm ({m['image_rmse_improvement_pct']:+.1f}%)"]
            for ax,z,title in zip(axes[row],(a["clean"],a["raw"],case["predictions"][primary]["corrected"]),titles):
                artist=show(ax,z,case,title)
                ax.set(xlabel="",ylabel="");ax.set_xticks([]);ax.set_yticks([])
            fig.colorbar(artist,ax=list(axes[row]),label="nm",shrink=.7,pad=.01)
        fig.suptitle("AFM correction: GT / before / actual network output"+f"\nOverview {page}: "+("seen shapes and unseen drift" if page==1 else "unseen shapes and zero drift"),fontsize=15)
        fig.supxlabel("Shared height scale within each row; different samples have separate scales.\nPixel aspect view; gray marks the same GT-invalid border. Metrics: valid-region image RMSE.",fontsize=9)
        save(fig,f"overview_{page:02d}")

    for index in (1,7):
        case=cases[index];a=case["arrays"]
        fig=plt.figure(figsize=(20,6.1),layout="constrained")
        grid=fig.add_gridspec(2,7,height_ratios=[1,1.2])
        axes=[fig.add_subplot(grid[0,j]) for j in range(7)]
        show(axes[0],a["clean"],case,"GT")
        show(axes[1],a["raw"],case,f"Before\nRMSE {case['metrics']['baseline']['before_rmse_nm']:.3f} nm")
        for ax,variant in zip(axes[2:],VARIANTS):
            m=case["metrics"][variant]
            show(ax,case["predictions"][variant]["corrected"],case,
                 f"{variant}\nRMSE {m['after_rmse_nm']:.3f} nm\ndx MAE {m['dx_mae_px']:.3f} px")
        for ax in axes:
            ax.set(xlabel="",ylabel="");ax.set_xticks([]);ax.set_yticks([])
        fig.colorbar(axes[0].images[0],ax=axes,label="Height (nm)",shrink=.7,pad=.01)
        ax=fig.add_subplot(grid[1,:])
        ax.plot(a["dx"],color="#222222",linewidth=2.2,label="GT dx")
        for variant in VARIANTS:
            ax.plot(case["predictions"][variant]["dx"],color=COLORS[variant],linewidth=1.3,label=variant)
        ax.set(xlabel="Scan row",ylabel="dx (original x pixels)",xlim=(0,len(a["dx"])-1))
        ax.grid(alpha=.2);ax.legend(ncol=6,loc="best")
        fig.suptitle(f"Same input, all five models | {case['id']}",fontsize=15)
        fig.supxlabel("One shared height scale for all image panels | Pixel aspect view | Actual validation-selected checkpoints",fontsize=9)
        save(fig,f"all_models_case_{case['number']:02d}")

    for index in (1,5):
        case=cases[index];a=case["arrays"];primary=case["primary"];m=case["metrics"][primary]
        fig,axes=plt.subplots(1,3,figsize=(10,10),layout="constrained")
        for ax,z,title in zip(axes,(a["clean"],a["raw"],case["predictions"][primary]["corrected"]),
                              ("GT",f"Before\nRMSE {m['before_rmse_nm']:.3f} nm",f"After: {primary}\nRMSE {m['after_rmse_nm']:.3f} nm")):
            artist=show(ax,z,case,title,physical=True)
        fig.colorbar(artist,ax=list(axes),label="Height (nm)",shrink=.7,pad=.01)
        fig.suptitle(f"True physical aspect | {case['id']}",fontsize=13)
        fig.supxlabel("Equal nm scale on x/y axes; x pitch = 1.0 nm, y pitch = 5.5 nm.\nThe underlying arrays and predicted displacement are unchanged.",fontsize=10)
        save(fig,f"physical_case_{case['number']:02d}")

    with (args.output/"comparison_metrics.csv").open("w",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    metadata={"created_at":datetime.datetime.now().astimezone().isoformat(),"operation":"frozen model inference and plotting; zero optimizer updates",
              "device":args.device,"torch":torch.__version__,"matplotlib":matplotlib.__version__,
              "checkpoints":checkpoints,"generation":generation,"sample_selection_is_for_illustration_only":True,
              "figures_do_not_estimate_dataset_average_performance":True,"mask":"same GT valid_mask for every panel and metric",
              "cases":[{k:v for k,v in c.items() if k not in ("arrays","predictions")} for c in cases]}
    (args.output/"selection_and_metrics.json").write_text(json.dumps(metadata,indent=2)+"\n")
    lines=["# 纠偏前后对比图集","","以下为训练后 best.pt 的真实推理结果，不是 Oracle，也没有重新训练。", "",
           "## 总览","","- [总览 1：已见形貌与未见漂移](overview_01.png) · [PDF](overview_01.pdf)",
           "- [总览 2：未见形貌与零漂移](overview_02.png) · [PDF](overview_02.pdf)","",
           "每行依次为 GT、纠偏前、纠偏后；每行共享高度色标，不同样本各自取色标范围。", "",
           "![总览 1](overview_01.png)","","![总览 2](overview_02.png)","",
           "## 单样本详细图","","每张含 GT/原图/校正图、统一量程的绝对误差图、真值与预测 dx 曲线。", "",
           "| 编号 | 划分 / 形貌 | 主展示模型 | 纠偏前 RMSE | 纠偏后 RMSE | RMSE 改善 | dx MAE | 图与 PDF |", "|---|---|---|---:|---:|---:|---:|---|"]
    for c in cases:
        m=c["metrics"][c["primary"]];s=c["stem"]
        lines.append(f"| {c['number']:02d} | {c['split']} / {c['family']} | {c['primary']} | {m['before_rmse_nm']:.3f} nm | {m['after_rmse_nm']:.3f} nm | {m['image_rmse_improvement_pct']:+.1f}% | {m['dx_mae_px']:.3f} px | [PNG]({s}.png) / [PDF]({s}.pdf) |")
    lines.extend(["","RMSE 改善为正表示高度图误差降低，为负表示恶化；图像 RMSE 改善不一定意味着 dx 误差足够小。", "",
                  "## 同一样本的五模型比较","","- [孔阵列：五个模型及其预测位移](all_models_case_02.png) · [PDF](all_models_case_02.pdf)",
                  "- [零漂移多边形：五模型的误校正差异](all_models_case_08.png) · [PDF](all_models_case_08.pdf)","",
                  "## 真实物理比例","","主图按数组像素比例显示；x/y 像素间距不同，不能将其直接理解为真实形状。下图使用相等的 nm 轴尺度：", "",
                  "- [孔阵列：真实物理比例](physical_case_02.png) · [PDF](physical_case_02.pdf)",
                  "- [留出多边形：真实物理比例](physical_case_06.png) · [PDF](physical_case_06.pdf)","",
                  "## 样本选择、边界与数据","",
                  "- 非零漂移例子选取给定划分/形貌中接近图像 RMSE 改善率中位数的扫描，零漂移例子选取接近单图 dx MAE 中位数的扫描；不是最大收益样本。",
                  "- 这是分层挑选的说明性图集，不代表整体测试统计。每张图的主展示模型已经标明，五模型图使用完全相同的输入。",
                  "- 所有面板与数值使用相同 GT 有效边界，灰色部分不评分；不通过预测掩膜扩大无效区。输出高度没有逐行拉平，也没有学习式重绘。",
                  "- 详细图底部同时画出真实与预测 dx；GT 全零并不意味着网络预测全零。",
                  "- [40 条样本×模型指标 CSV](comparison_metrics.csv) 与 [模型、选择规则和指标 JSON](selection_and_metrics.json)。",
                  "- 每个 case 的 `_dx.csv` 包含真值和五模型逐行位移；`_data.npz` 包含 float32 高度、校正结果、位移和 GT mask，数值分析应读取这些文件而非 PNG。",
                  "- CPU 重算的 MAE/RMSE 已与原 GPU 评测指标核对，容差为 0.002 加 0.1% 相对误差；微小浮点差异不改变已完成的原始评测。",
                  "- [完整训练总结](../训练总结报告_20261106.md)提供所有固定测试样本的统计，不能用这 8 个例子代替。", "",
                  "## 重新生成","","需要有 PyTorch、NumPy、Matplotlib；本次绘图依赖隔离安装在 `/tmp/afm_comparison_plotting`，不改变训练环境。图像/PDF 本身不依赖该临时目录。", "",
                  "```bash","# 在已具备绘图依赖的 afm-exp1 环境，从工程根目录执行；使用新的输出目录：",
                  "python make_correction_comparisons.py --device cpu --output reports/correction_comparisons_new","```",""])
    (args.output/"图集索引.md").write_text("\n".join(lines))
    print(f"Generated {len(list(args.output.glob('*.png')))} PNGs and {len(list(args.output.glob('*.pdf')))} PDFs: {args.output}")


if __name__=="__main__":
    main()
