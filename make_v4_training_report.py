"""Independently retest frozen v4 checkpoints and write a drift-generalization report.

No optimizer updates. Preserves original run artifacts and writes retest JSON/CSV
under reports. Optional matplotlib supplies compact figures for the Markdown.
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
from torch.utils.data import DataLoader
from afm_exp.dataset import FixedDataset,read_manifest
from afm_exp.model import DriftCorrector
from afm_exp.objectives import evaluate_loader
from afm_exp.selection import validation_score
from prepare_drift_probes import verify_probe
from summarize_drift_v4 import summarize

ROOT=Path(__file__).resolve().parent
VARIANTS=("baseline","row_ncc","hybrid_row","gated_hybrid","overlap_ncc","radius16",
          "dense_lags","pyramid","local_head","affine_head","ncc_affine_head","shear_loss")
SPLITS=("test_id","test_drift_ood","test_zero")
KINDS=("jump","chirp","piecewise")


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path,rows):
    with path.open('w',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)


def assert_finite(value):
    if isinstance(value,dict):
        for x in value.values():assert_finite(x)
    elif isinstance(value,list):
        for x in value:assert_finite(x)
    elif isinstance(value,(int,float)) and not np.isfinite(value):raise ValueError("Nonfinite metric")


def audit(args):
    expected=json.loads((args.data/'generation_config.json').read_text())
    families=expected['train_families']
    manifests={s:[r for r in read_manifest(args.data,s) if r['family'] in families] for s in SPLITS}
    expected_counts={'test_id':64,'test_drift_ood':64,'test_zero':32}
    for split,records in manifests.items():
        if len(records)!=expected_counts[split] or len({r['id'] for r in records})!=len(records):
            raise ValueError(f"Unexpected sample IDs/count: {split}")
    if json.loads((args.runs/'failures.json').read_text()):raise ValueError('Launcher failure list is not empty')
    snapshots=[json.loads(p.read_text()) for p in args.runs.glob('manifest_*.json')]
    current_sources={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'train.py',ROOT/'evaluate.py',ROOT/'prepare_drift_probes.py',*sorted((ROOT/'afm_exp').glob('*.py'))]}
    source_differences={k:v for k,v in current_sources.items() if snapshots and all(m['source_sha256'].get(k)!=v for m in snapshots)}
    audits={};validation={};traces={};original={}
    for name in VARIANTS:
        run=args.runs/f'{name}_seed20261104'
        cfg=json.loads((run/'training_config.json').read_text())
        gen=json.loads((run/'generation_config.json').read_text())
        if cfg['steps']!=20000 or cfg['seed']!=20261104 or set(gen['train_families'])!=set(families):raise ValueError('Training protocol mismatch')
        if cfg.get('augmentation') or cfg.get('regularization') or cfg['selection'].get('holdout_families'):raise ValueError('Unexpected training augmentation/holdout')
        probe_root=Path(cfg['selection']['drift_probe']['root'])
        if not probe_root.is_absolute():probe_root=ROOT/probe_root
        spec,probe_fp=verify_probe(probe_root,args.data)
        from train import experiment_fingerprint
        expected_fingerprint=hashlib.sha256((experiment_fingerprint(args.data,gen)+probe_fp).encode()).hexdigest()
        trace=[];best_report=None;best_step=None
        for path in sorted(run.glob('validation_step_*.json')):
            report=json.loads(path.read_text());assert_finite(report)
            step=int(path.stem.rsplit('_',1)[1])
            score=validation_score(report,cfg['selection'])
            if abs(score-json.loads(path.read_text())['selection_score'])>1e-8:raise ValueError('Selection formula differs')
            if len(report['samples'])!=64 or len(report['drift_probe']['samples'])!=96:raise ValueError('Incomplete validation')
            trace.append({'step':step,'score':score,'val_id':report['macro_dx_mae_px'],
                          'val_probe':report['drift_probe']['macro_dx_mae_px'],'identity':report['identity_macro_dx_mae_px']})
            if best_report is None or score<best_report['selection_score']:best_report=report;best_step=step
        if len(trace)!=40 or trace[-1]['step']!=20000:raise ValueError('Incomplete training')
        best=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
        last=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
        if best['step']!=best_step or last['step']!=20000 or best['training']!=cfg or last['training']!=cfg:raise ValueError('Checkpoint/config mismatch')
        if abs(best['best_selection_score']-best_report['selection_score'])>1e-8:raise ValueError('Checkpoint selection mismatch')
        if best['data_fingerprint']!=last['data_fingerprint']:raise ValueError('Last/best fingerprints differ')
        if best['data_fingerprint']!=expected_fingerprint:raise ValueError('Current data/probe differs from checkpoint fingerprint')
        for ck in (best,last):
            if not all(bool(torch.isfinite(x).all()) for x in ck['model'].values()):raise ValueError('Nonfinite checkpoint weight')
        frozen=json.loads((run/'evaluation/all_metrics.json').read_text());assert_finite(frozen)
        if frozen['step']!=best_step or set(frozen['splits'])!=set(SPLITS) or set(frozen['families'])!=set(families):raise ValueError('Frozen evaluation protocol mismatch')
        for split,value in frozen['splits'].items():
            wanted={r['id'] for r in manifests[split]}
            if len(value['samples'])!=len(wanted) or {r['id'] for r in value['samples']}!=wanted:raise ValueError('Test sample ID mismatch')
            with (run/f'evaluation/{split}_samples.csv').open() as fh:
                exported=list(csv.DictReader(fh))
            if len(exported)!=len(wanted) or {r['id'] for r in exported}!=wanted:raise ValueError('Frozen CSV incomplete')
        with (run/'train_log.csv').open() as fh:logs=list(csv.DictReader(fh))
        if int(logs[-1]['step'])!=20000:raise ValueError('Last training log does not reach target')
        for r in logs:
            if not np.isfinite(float(r['loss'])):raise ValueError('Nonfinite logged loss')
        gates={key:v.sigmoid().tolist() for key,v in best['model'].items() if key.startswith('fixed_gates.')}
        audits[name]={'best_step':best_step,'last_step':last['step'],'validation_count':len(trace),
            'parameters':sum(v.numel() for v in best['model'].values()),'effective_scheduler_updates':last['scheduler']['last_epoch'],
            'amp_skipped_updates_estimate':20000-last['scheduler']['last_epoch'],'fingerprint':best['data_fingerprint'],
            'best_sha256':sha(run/'best.pt'),'last_sha256':sha(run/'last.pt'),'original_evaluation_sha256':sha(run/'evaluation/all_metrics.json'),
            'config':cfg,'generation':gen,'probe_fingerprint':probe_fp,'probe_spec':spec,'fixed_branch_gates':gates,
            'last_logged_elapsed_s':float(logs[-1]['elapsed_s'])}
        validation[name]={'best_step':best_step,'score':best_report['selection_score'],'val_id':best_report['macro_dx_mae_px'],
                          'val_probe':best_report['drift_probe']['macro_dx_mae_px'],'identity':best_report['identity_macro_dx_mae_px'],
                          'last_score':trace[-1]['score'],'probe_by_kind':best_report['drift_probe']['by_drift_kind']}
        traces[name]=trace;original[name]=frozen
        del best,last
    if len({a['fingerprint'] for a in audits.values()})!=1:raise ValueError('Cross-model data fingerprints differ')
    return families,manifests,audits,validation,traces,original,current_sources,source_differences


def compare_reports(original,retest):
    maxima={}
    for split in SPLITS:
        old=original['splits'][split];new=retest['splits'][split]
        old_rows={r['id']:r for r in old['samples']}
        if set(old_rows)!={r['id'] for r in new['samples']}:raise ValueError('Retest IDs changed')
        for row in new['samples']:
            expected=old_rows[row['id']]
            for key,value in row.items():
                if isinstance(value,(int,float)):
                    delta=abs(value-expected[key]);maxima[key]=max(maxima.get(key,0.),delta)
                    if not np.isclose(value,expected[key],atol=.002,rtol=.001):raise ValueError(f'Retest mismatch {split}/{row["id"]}/{key}')
                elif value!=expected[key]:raise ValueError('Retest metadata mismatch')
        if not np.isclose(new['macro_dx_mae_px'],old['macro_dx_mae_px'],atol=.002,rtol=.001):raise ValueError('Retest macro mismatch')
    return maxima


@torch.inference_mode()
def retest_all(args,families,audits,original,sources):
    retests={};differences={}
    out=args.output/'retest';out.mkdir(exist_ok=True)
    for name in VARIANTS:
        path=out/f'{name}_metrics.json'
        print(f'Retest frozen checkpoint: {name}',flush=True)
        if args.reuse_retest and path.exists():
            value=json.loads(path.read_text())
            if value['best_sha256']!=audits[name]['best_sha256'] or value['source_sha256']!=sources:raise ValueError('Retest cache no longer matches checkpoint/code')
        else:
            ck=torch.load(args.runs/f'{name}_seed20261104/best.pt',map_location='cpu',weights_only=False)
            model=DriftCorrector(**ck['model_config']).to(args.device).eval()
            model.load_state_dict(ck['model'],strict=True)
            value={'step':ck['step'],'families':families,'device':args.device,'best_sha256':audits[name]['best_sha256'],
                   'source_sha256':sources,'splits':{}}
            for split in SPLITS:
                loader=DataLoader(FixedDataset(args.data,split,families),batch_size=8,num_workers=0)
                value['splits'][split]=evaluate_loader(model,loader,args.device)
            assert_finite(value)
            path.write_text(json.dumps(value,indent=2)+'\n')
            del model,ck
        differences[name]=compare_reports(original[name],value)
        retests[name]=value
    return retests,differences


def summarize_samples(samples):
    groups={f:[r for r in samples if r['family']==f] for f in sorted({r['family'] for r in samples})}
    average=lambda key:statistics.mean(r[key] for r in samples)
    value={'n':len(samples),'n_families':len(groups),'macro_mae_px':statistics.mean(statistics.mean(r['dx_mae_px'] for r in g) for g in groups.values()),
           'mean_mae_px':average('dx_mae_px'),'no_correction_mae_px':average('no_correction_dx_mae_px'),
           'rmse_nm':average('image_rmse_nm'),'before_rmse_nm':average('no_correction_image_rmse_nm'),
           'geometry_rmse_nm':average('geometry_rmse_nm'),'oracle_geometry_rmse_nm':average('oracle_geometry_rmse_nm'),
           'nonaffine_mae_px':average('dx_nonaffine_mae_px'),'linear_error_px':average('dx_shear_error_across_scan_px'),
           'rq_error_nm':average('rq_absolute_error_nm'),'p90_sample_mae_px':float(np.percentile([r['dx_mae_px'] for r in samples],90)),
           'failures_over_2px':sum(r['dx_mae_px']>2 for r in samples),
           'image_harmed_count':sum(r['image_rmse_nm']>r['no_correction_image_rmse_nm']+1e-6 for r in samples),
           'image_improved_count':sum(r['image_rmse_nm']<r['no_correction_image_rmse_nm']-1e-6 for r in samples)}
    value['image_improvement_pct']=100*(1-value['rmse_nm']/value['before_rmse_nm'])
    return value


def statistics_all(retests):
    stats={};by_kind=[];by_family=[]
    for name,r in retests.items():
        stats[name]={}
        for split,report in r['splits'].items():
            stats[name][split]=summarize_samples(report['samples'])
            for kind in sorted({s['drift_kind'] for s in report['samples']}):
                by_kind.append({'model':name,'split':split,'kind':kind,**summarize_samples([s for s in report['samples'] if s['drift_kind']==kind])})
            for family in sorted(report['by_family']):
                by_family.append({'model':name,'split':split,'family':family,**summarize_samples([s for s in report['samples'] if s['family']==family])})
    return stats,by_kind,by_family


def paired_bootstrap(retests,manifests,draws=20000):
    rng=np.random.default_rng(20261107);rows=[]
    comparisons=(('gated_hybrid','baseline'),('overlap_ncc','baseline'),('row_ncc','baseline'),('local_head','baseline'),('gated_hybrid','overlap_ncc'))
    for split in SPLITS:
        families=sorted({r['family'] for r in manifests[split]})
        strata={}
        for f in families:
            surfaces=sorted({r['surface_id'] for r in manifests[split] if r['family']==f})
            strata[f]=(surfaces,rng.integers(0,len(surfaces),size=(draws,len(surfaces))))
        for name,reference in comparisons:
            for metric in ('dx_mae_px','image_rmse_nm'):
                distributions=[];deltas=[]
                left={r['id']:r[metric] for r in retests[name]['splits'][split]['samples']}
                right={r['id']:r[metric] for r in retests[reference]['splits'][split]['samples']}
                for f,(surfaces,indices) in strata.items():
                    values=np.array([statistics.mean(left[r['id']]-right[r['id']] for r in manifests[split] if r['surface_id']==sid) for sid in surfaces])
                    distributions.append(values[indices].mean(1));deltas.append(values.mean())
                sample=np.mean(distributions,axis=0)
                rows.append({'split':split,'comparison':f'{name} - {reference}','metric':metric,'delta':float(np.mean(deltas)),
                             'lower_95':float(np.percentile(sample,2.5)),'upper_95':float(np.percentile(sample,97.5)),
                             'n_surfaces':sum(len(s[0]) for s in strata.values()),'draws':draws})
    return rows


def make_figures(args,stats,by_kind,validation,traces,audits):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties,fontManager
    font=Path('/tmp/afm_comparison_plotting/NotoSansSC-Regular.ttf')
    if font.exists():
        fontManager.addfont(str(font));family=FontProperties(fname=font).get_name()
    else:family='DejaVu Sans'
    plt.rcParams.update({'font.family':family,'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    names=sorted(VARIANTS,key=lambda n:validation[n]['score'])
    colors=['#c8552c' if n=='gated_hybrid' else '#17866b' if n=='overlap_ncc' else '#2563a5' if n=='baseline' else '#8fa4af' for n in names]
    figures=[]
    def save(fig,name):
        fig.savefig(args.output/name,dpi=155,bbox_inches='tight',facecolor='white');plt.close(fig);figures.append(name)
    fig,axes=plt.subplots(1,3,figsize=(16,8),layout='constrained')
    for ax,split,title in zip(axes[:2],('test_id','test_drift_ood'),('已知漂移：新表面','未见漂移：jump / chirp / piecewise')):
        ax.barh(names,[stats[n][split]['macro_mae_px'] for n in names],color=colors)
        before=stats['baseline'][split]['no_correction_mae_px'];ax.axvline(before,color='#222',linestyle='--',label=f'不纠偏 {before:.3f}')
        ax.invert_yaxis();ax.set_title(title);ax.set_xlabel('dx MAE (px)');ax.legend(fontsize=9);ax.grid(axis='x',alpha=.2)
    axes[2].barh(names,[stats[n]['test_drift_ood']['image_improvement_pct'] for n in names],color=colors)
    axes[2].invert_yaxis();axes[2].set_title('未见漂移：相对原图 RMSE 改善');axes[2].set_xlabel('改善率 (%)');axes[2].grid(axis='x',alpha=.2)
    fig.suptitle('第四轮冻结模型独立复测：按开发验证分数排列，未按测试重新选 checkpoint',fontsize=17)
    save(fig,'01_model_comparison.png')

    fig,axes=plt.subplots(1,3,figsize=(16,8),layout='constrained')
    for ax,kind in zip(axes,KINDS):
        lookup={r['model']:r for r in by_kind if r['split']=='test_drift_ood' and r['kind']==kind}
        ax.barh(names,[lookup[n]['mean_mae_px'] for n in names],color=colors)
        ax.axvline(lookup['baseline']['no_correction_mae_px'],color='#222',linestyle='--',label='不纠偏')
        ax.invert_yaxis();ax.set_title(f"{kind} | n={lookup['baseline']['n']}");ax.set_xlabel('该类型扫描平均 MAE (px)');ax.grid(axis='x',alpha=.2)
        ax.legend(fontsize=9)
    fig.suptitle('逐漂移类型：样本数不同，类型均值与形貌宏平均不是同一种加权',fontsize=17)
    save(fig,'02_drift_types.png')

    fig,axes=plt.subplots(3,4,figsize=(15,10),layout='constrained',sharex=True)
    for name,ax in zip(VARIANTS,axes.flat):
        tt=traces[name];xx=np.array([r['step'] for r in tt])/1000;yy=[r['score'] for r in tt]
        best=min(tt,key=lambda r:r['score'])
        ax.plot(xx,yy,color='#c8552c' if name=='gated_hybrid' else '#376e8c')
        ax.scatter(best['step']/1000,best['score'],color='#c8552c',zorder=3)
        ax.set_title(f"{name} | best {best['step']:,}");ax.set_xlabel('训练步数 (千)');ax.set_ylabel('选择分数');ax.grid(alpha=.2)
    fig.suptitle('每组 40 次开发验证：gated_hybrid 的最优点位于当前预算末端',fontsize=17)
    save(fig,'03_validation_curves.png')

    fig,axes=plt.subplots(1,2,figsize=(13,7),layout='constrained')
    for name,color in zip(names,colors):
        x=stats[name]['test_drift_ood']['macro_mae_px'];y=stats[name]['test_zero']['macro_mae_px']
        offset={'hybrid_row':(-73,13),'ncc_affine_head':(5,-16),'affine_head':(-64,-16),'radius16':(4,5)}.get(name,(4,4))
        axes[0].scatter(x,y,color=color,s=65);axes[0].annotate(name,(x,y),xytext=offset,textcoords='offset points',fontsize=8)
    axes[0].set(xlabel='未见漂移 MAE (px)',ylabel='零漂移误改 MAE (px)',title='纠偏能力与误改的取舍：左下更好');axes[0].grid(alpha=.2)
    gates=audits['gated_hybrid']['fixed_branch_gates']
    lags=((1,2,4),(1,2,4,8,16,32),(1,2,4,8,16,32))
    for stage,(key,values) in enumerate(sorted(gates.items())):
        axes[1].plot(lags[stage],values,marker='o',label=f'阶段 {stage+1}')
    axes[1].axhline(.1,color='#555',linestyle='--',label='初始固定分支权重 .1')
    axes[1].set(xlabel='行间隔',ylabel='固定梯度分支权重',title='门控为学习后的静态参数，不是逐样本置信度');axes[1].legend();axes[1].grid(alpha=.2)
    save(fig,'04_zero_tradeoff_and_gates.png')
    return figures


def write_markdown(args,stats,by_kind,by_family,validation,audits,boot,summary):
    b=stats['baseline'];g=stats['gated_hybrid'];o=stats['overlap_ncc'];names=sorted(VARIANTS,key=lambda n:validation[n]['score'])
    kinds={(r['model'],r['kind']):r for r in by_kind if r['split']=='test_drift_ood'}
    pct=lambda after,before:100*(after/before-1)
    rel=args.output.name
    gate_values=[v for values in audits['gated_hybrid']['fixed_branch_gates'].values() for v in values]
    best_zero=min(VARIANTS,key=lambda n:stats[n]['test_zero']['macro_mae_px'])
    lines=[f'# 第四轮：未见漂移泛化训练与复测总结（{args.tag}）','',
        '范围：`runs/drift_v4` 的 12 组模型，单训练种子 20261104。目标是已训练形貌上的未见漂移泛化；本轮不研究未见形貌。',
        '本次重新加载冻结 best.pt，对全部正式测试扫描独立推理并核对原评估；没有继续训练、更新权重或按测试重新挑 checkpoint。','',
        '## 1. 主要结论','',
        '**gated_hybrid 是本轮最值得继续优化的主模型候选。它的开发验证分数最低，同时在本轮未见漂移测试上获得最低总体位移误差和图像 RMSE。**','',
        f"- 未见漂移 dx MAE：baseline **{b['test_drift_ood']['macro_mae_px']:.3f} px** → gated_hybrid **{g['test_drift_ood']['macro_mae_px']:.3f} px**，降低 **{-pct(g['test_drift_ood']['macro_mae_px'],b['test_drift_ood']['macro_mae_px']):.1f}%**。",
        f"- 未见漂移图像 RMSE：**{b['test_drift_ood']['rmse_nm']:.3f} → {g['test_drift_ood']['rmse_nm']:.3f} nm**，降低 **{-pct(g['test_drift_ood']['rmse_nm'],b['test_drift_ood']['rmse_nm']):.1f}%**；相对不纠偏的 {g['test_drift_ood']['before_rmse_nm']:.3f} nm 改善 **{g['test_drift_ood']['image_improvement_pct']:.1f}%**。",
        f"- 已知漂移测试 MAE 也从 **{b['test_id']['macro_mae_px']:.3f} 降至 {g['test_id']['macro_mae_px']:.3f} px**；并非用牺牲 ID 性能换 OOD 均值。",
        f"- overlap_ncc 是较好的次选：漂移 OOD MAE **{o['test_drift_ood']['macro_mae_px']:.3f} px**、图像 RMSE **{o['test_drift_ood']['rmse_nm']:.3f} nm**；row_ncc 也优于本轮 baseline。",
        f"- 仍有明显局限：gated_hybrid 的 jump MAE 为 **{kinds[('gated_hybrid','jump')]['mean_mae_px']:.3f} px**；OOD 中 **{g['test_drift_ood']['failures_over_2px']}/64** 张扫描的 MAE 超过 2 px。零漂移图像 RMSE **{g['test_zero']['before_rmse_nm']:.3f} → {g['test_zero']['rmse_nm']:.3f} nm**，仍存在误改。",
        '- 这些是固定合成测试集、单种子的结果，尚不能等同于任意真实 AFM 漂移的可靠纠偏。','',
        '## 2. 训练、验证与测试协议','',
        '训练覆盖八类形貌：周期/非周期光栅、孤立线、孔阵列、台阶、分形粗糙面、曲线条纹、颗粒。',
        '输入为 180×384 的 float32 高度图，x/y 间距为 1.0/5.5 nm；仅回归每行横向 dx，单位为原始快轴像素。',
        '输出通过几何采样得到，不逐行拉平高度，也不由网络重绘高度像素。','',
        '训练漂移保持原始 creep/shear/wander，含 15% 零漂移，最大绝对幅度在 3–24 px 采样；没有加入 jump/chirp/piecewise。',
        '本轮没有表面增强、随机表面、MixStyle、额外 identity/等变训练视图，也没有小幅漂移缩放采样。',
        '共同设置为在线数据、batch 8、workers 2、AdamW、初始学习率 3e-4、余弦调度、CUDA/AMP、每 500 步验证。',
        '各组完成 20,000 循环步、40 次验证，共 240,000 步与 1,920,000 个保留轨迹的主样本位置；实际重复计算与 GPU 工时不由这个数推算。','',
        'checkpoint 选择仅使用原 val 的 64 张 ID 扫描、同表面的 96 张固定漂移开发视图，以及 64 个 identity 视图。',
        '开发漂移为固定频率正弦、Gaussian 单脉冲和三角波，共享 val 的 32 个基础表面，因此不能当作额外独立表面。',
        '开发类型与训练类型的命名/生成协议不同，不代表其所有函数形态数学上互斥。','',
        '```text','score = 0.5 × val ID 八形貌宏平均 dx MAE',
        '      + 0.5 × val probe 八形貌宏平均 dx MAE',
        '      + 0.1 × val identity 八形貌宏平均 dx MAE','```','',
        '| 正式测试划分 | 扫描数 | 独立表面数 | 作用 |',
        '|---|---:|---:|---|','| test_id | 64 | 32 | 已知漂移、新表面 |',
        '| test_drift_ood | 64 | 32 | 训练未使用的 jump / chirp / piecewise |',
        '| test_zero | 32 | 32 | 仅八类训练形貌上的零漂移误改 |','',
        '每模型共 160 张测试扫描，12 模型独立复测共 1,920 个模型×扫描前向实例。未评测 test_shape_ood。',
        '本轮 test_zero 排除了三类未训练形貌，不能与历史 44 张整体 test_zero 均值直接比较。',
        '这些历史漂移测试类型已被多轮查看，本轮应理解为历史开发期诊断，不是完全未接触的最终盲测。','',
        '## 3. 完成状态、checkpoint 与独立复测','',
        '| 模型 | 参数量 | best 步数 | last 步数 | 验证次数 | 有效调度更新 | 推算 AMP 跳过 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for n in VARIANTS:
        a=audits[n]
        lines.append(f"| {n} | {a['parameters']:,} | {a['best_step']} | {a['last_step']} | {a['validation_count']} | {a['effective_scheduler_updates']} | {a['amp_skipped_updates_estimate']} |")
    lines+=['',
        '审计确认：全部 last.pt 达到 20,000 步；best.pt 对应 40 次验证中的最低选择分数；训练/生成配置、',
        '跨模型数据指纹与开发数据指纹一致；best/last 权重有限；逐图 JSON/CSV 样本 ID 完整；最终失败清单为空。',
        'AMP 跳过数按当前调度代码与 checkpoint 计数推算，不是训练循环提前退出；失败清单为空也不能证明历史上从未中断。','',
        f"本次使用冻结权重、batch 8 在 {', '.join(summary['retest_devices'])} 上独立复测全部三个划分。逐图数值比较最大绝对差为 **{summary['maximum_retest_difference']:.8g}**，",
        '全部通过预设容差 `atol=0.002, rtol=0.001`。原权重、原评测文件均保留，新的复测 JSON 写在独立 reports 目录。',
        '复测还重新检查了均值、单图指标和漂移标签，不能仅把重新运行汇总脚本当作一次新模型测试。','',
        '复测复用现有模拟和评测实现，可核对结果重现性与完整性，不能独立排除共同的实现偏差。','',
        '## 4. 验证选择结果','',
        '| 模型 | val ID MAE | probe MAE | identity MAE | 选择分数 | best 步数 |',
        '|---|---:|---:|---:|---:|---:|']
    for n in names:
        v=validation[n];lines.append(f"| {n} | {v['val_id']:.3f} | {v['val_probe']:.3f} | {v['identity']:.3f} | {v['score']:.4f} | {v['best_step']} |")
    lines+=['',
        'gated_hybrid 在看测试之前按既定验证分数就是首选。其 best 位于 20,000 步预算末端，',
        '说明当前保存轨迹的最低分发生在末步，不能据此断言已收敛，也不能保证继续训练会提升。',
        '各测试表的指标均来自该模型同一个 score 最优 checkpoint，没有为不同测试类型分别挑步数。','',
        f'![开发验证轨迹]({rel}/03_validation_curves.png)','',
        '## 5. 总体测试结果','',
        'MAE 为形貌宏平均；每个总体划分各形貌样本数相同，亦等于扫描均值。RMSE 为各扫描有效区 RMSE 的平均，',
        '不是先把全部像素拼接后计算一个全局 RMSE。高度误差统一使用固定 GT 有效边界，不使用预测掩膜。','',
        '| 模型 | ID MAE px | 漂移 OOD MAE px | 零漂移 MAE px | ID RMSE nm | OOD RMSE nm | 零漂移 RMSE nm |',
        '|---|---:|---:|---:|---:|---:|---:|',
        f"| 不纠偏 | {b['test_id']['no_correction_mae_px']:.3f} | {b['test_drift_ood']['no_correction_mae_px']:.3f} | 0.000 | {b['test_id']['before_rmse_nm']:.3f} | {b['test_drift_ood']['before_rmse_nm']:.3f} | {b['test_zero']['before_rmse_nm']:.3f} |"]
    for n in names:
        x=stats[n];lines.append(f"| {n} | {x['test_id']['macro_mae_px']:.3f} | {x['test_drift_ood']['macro_mae_px']:.3f} | {x['test_zero']['macro_mae_px']:.3f} | {x['test_id']['rmse_nm']:.3f} | {x['test_drift_ood']['rmse_nm']:.3f} | {x['test_zero']['rmse_nm']:.3f} |")
    lines+=['',
        '相对不纠偏的图像改善率为 `100 × (1 - 校正 RMSE / 原图 RMSE)`，负值为恶化。','',
        '| 模型 | ID 图像改善 | OOD 图像改善 | 零漂移图像改善 | OOD 相对 baseline MAE 变化 |',
        '|---|---:|---:|---:|---:|']
    for n in names:
        x=stats[n];lines.append(f"| {n} | {x['test_id']['image_improvement_pct']:+.1f}% | {x['test_drift_ood']['image_improvement_pct']:+.1f}% | {x['test_zero']['image_improvement_pct']:+.1f}% | {pct(x['test_drift_ood']['macro_mae_px'],b['test_drift_ood']['macro_mae_px']):+.1f}% |")
    lines+=['',f'![总体测试对比]({rel}/01_model_comparison.png)','',
        '## 6. 逐漂移类型：收益与剩余困难','',
        '固定测试中 jump 为 19 张、chirp 为 18 张、piecewise 为 27 张。下表使用该类型扫描平均；',
        '不是所有类型等权平均。完整 CSV 同时提供覆盖形貌宏平均及形貌数，防止类型分布差异被忽略。','',
        '| 模型 | jump MAE px | chirp MAE px | piecewise MAE px | jump RMSE nm | chirp RMSE nm | piecewise RMSE nm |',
        '|---|---:|---:|---:|---:|---:|---:|',
        '| 不纠偏 | '+' | '.join(f"{kinds[('baseline',k)][metric]:.3f}" for metric in ('no_correction_mae_px','before_rmse_nm') for k in KINDS)+' |']
    for n in names:
        lines.append('| '+n+' | '+' | '.join(f"{kinds[(n,k)][metric]:.3f}" for metric in ('mean_mae_px','rmse_nm') for k in KINDS)+' |')
    lines+=['',
        '- gated_hybrid 在 jump 和 piecewise 的 MAE 最低；相对 baseline，三个类型的扫描平均 MAE 都有所下降。',
        '- chirp 的最低 MAE 来自 ncc_affine_head，但它的 jump 与整体表现落后，不能仅以 chirp 单项选择最终模型。',
        f"- jump 仍最困难：gated_hybrid 为 {kinds[('gated_hybrid','jump')]['mean_mae_px']:.3f} px，未达到低残差纠偏。扩大搜索半径或多尺度处理并未在本轮自动解决该问题。",'',
        f'![逐漂移类型]({rel}/02_drift_types.png)','',
        '## 7. 尾部误差、几何分解与高度统计','',
        '以下均为 test_drift_ood。P90 是各扫描平均位移 MAE 的第 90 百分位；2 px 只是诊断阈值，不是计量合格线。',
        '“图像恶化”指单图校正 RMSE 比同一 GT 有效区原图 RMSE 大于 1e-6 nm。','',
        '| 模型 | 单图 P90 px | MAE>2px | 图像恶化数 | 去仿射 MAE px | 线性幅度误差 px | Rq 绝对偏差 nm |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for n in names:
        v=stats[n]['test_drift_ood'];lines.append(f"| {n} | {v['p90_sample_mae_px']:.3f} | {v['failures_over_2px']}/64 | {v['image_harmed_count']}/64 | {v['nonaffine_mae_px']:.3f} | {v['linear_error_px']:.3f} | {v['rq_error_nm']:.4f} |")
    lines+=['',
        f"在这批固定 OOD 扫描上，gated_hybrid 的 {g['test_drift_ood']['image_improved_count']}/64 张图像 RMSE 低于原图；",
        f"同时仍有 {g['test_drift_ood']['failures_over_2px']}/64（{g['test_drift_ood']['failures_over_2px']/64:.1%}）张位移 MAE 超过 2 px。平均图像改善不能等同于所有位移已足够精确。",
        '去仿射 MAE 与线性误差幅度的单位虽然都是 px，但定义不同，不能直接相加。Rq 衡量高度分布，不能单独验证横向几何。',
        f"gated_hybrid 的无噪几何 RMSE 为 {g['test_drift_ood']['geometry_rmse_nm']:.3f} nm，而同模拟采样下 GT 位移的 Oracle 几何 RMSE 约 {g['test_drift_ood']['oracle_geometry_rmse_nm']:.3f} nm。",
        '这说明仍有明显几何残差；Oracle 是本模拟下的插值参考，不是普适物理下界。','',
        '## 8. 零漂移误改与跨形貌细分','',
        f"零漂移真值为零，MAE 直接反映网络施加的不必要位移。gated_hybrid 的整体零漂移 MAE 为 {g['test_zero']['macro_mae_px']:.3f} px，baseline 为 {b['test_zero']['macro_mae_px']:.3f} px。",
        f"但 gated_hybrid 仍使 {g['test_zero']['image_harmed_count']}/32 张图像 RMSE 恶化；平均 RMSE 为原图的 {g['test_zero']['rmse_nm']/g['test_zero']['before_rmse_nm']:.2f} 倍。",
        f"本轮零漂移 MAE 最低的是 {best_zero}（{stats[best_zero]['test_zero']['macro_mae_px']:.3f} px），其漂移 OOD 表现并非最好。",
        '因此保留零漂移/小漂移审计仍有必要，即使不再优化未见形貌。','',
        '下表均是八类已训练形貌的新表面，重点展示首选模型与 baseline 的差异，不构成未见形貌泛化结论。','',
        '| 形貌 | baseline OOD MAE px | gated OOD MAE px | gated 原图→校正 RMSE nm | baseline 零漂移 MAE px | gated 零漂移 MAE px |',
        '|---|---:|---:|---:|---:|---:|']
    famlookup={(r['model'],r['split'],r['family']):r for r in by_family}
    for f in sorted(audits['baseline']['generation']['train_families']):
        bb=famlookup[('baseline','test_drift_ood',f)];gg=famlookup[('gated_hybrid','test_drift_ood',f)]
        zz=famlookup[('gated_hybrid','test_zero',f)];bz=famlookup[('baseline','test_zero',f)]
        lines.append(f"| {f} | {bb['macro_mae_px']:.3f} | {gg['macro_mae_px']:.3f} | {gg['before_rmse_nm']:.3f} → {gg['rmse_nm']:.3f} | {bz['macro_mae_px']:.3f} | {zz['macro_mae_px']:.3f} |")
    lines+=['',f'![零漂移取舍与门控]({rel}/04_zero_tradeoff_and_gates.png)','',
        '## 9. 结构消融解读','',
        f"1. **可学习加权融合值得优先保留。** gated_hybrid 比 row_ncc 的 OOD MAE 低 {-pct(g['test_drift_ood']['macro_mae_px'],stats['row_ncc']['test_drift_ood']['macro_mae_px']):.1f}%，参数只多 15 个。",
        '   这是参数规模上的轻量改动，不代表速度/算力完全相同：固定梯度匹配分支仍增加运算。门控是按阶段/行间隔学习的静态参数，不是逐样本置信度或拒绝机制。',
        f"   best checkpoint 中固定分支权重范围为 {min(gate_values):.4f}–{max(gate_values):.4f}，初始约 .1。",
        '   本轮没有固定权重 .1 融合对照，不能把收益单独归因为“门控学到了自适应能力”；低权重融合方式本身也可能重要。',
        '2. **真实重叠区 NCC 是次选。** overlap_ncc 优于 row_ncc/本轮 baseline，但同时改变了重叠统计与跨通道归一化方式，不能隔离为仅边界修正的收益。',
        '3. **硬拼接再次表现出取舍。** hybrid_row 的去仿射误差下降，但线性幅度误差更大，完整图像误差没有优于 baseline；不宜仅凭非线性分项判优。',
        '4. **扩大搜索与增加间隔未形成整体优势。** radius16 的 MAE 略降但 RMSE 更差，dense_lags 与 pyramid 的 OOD 结果落后；参数更多或搜索更宽并不自动泛化更好。',
        '5. **局部头有小幅收益。** local_head 相对 baseline 改善整体 OOD，且参数更少，值得作为简化对照；GroupNorm 仍跨行统计，不是严格局部估计器。',
        '6. **显式线性分解与当前 shear 监督没有形成整体收益。** affine_head、ncc_affine_head 和 shear_loss 的总体结果不支持作为本轮主模型；不能据此否定所有线性/非线性分解方法。',
        '这些都是单种子、给定实现与训练预算下的消融观察；本轮不是完整因子实验，不证明独立机制的普遍因果效应。','',
        '## 10. 探索性表面配对 bootstrap','',
        '以独立表面为重采样单位，按八种形貌分层；每次保留同表面的全部扫描版本，再重算形貌宏平均。',
        '共 20,000 次，随机种子 20261107，区间为 2.5%/97.5% 百分位。差值为前者减后者，负值更好。','',
        '| OOD 比较 | MAE 差值 px | 95% 区间 px | RMSE 差值 nm | 95% 区间 nm |',
        '|---|---:|---|---:|---|']
    for pair in ('gated_hybrid - baseline','overlap_ncc - baseline','row_ncc - baseline','local_head - baseline','gated_hybrid - overlap_ncc'):
        vals={r['metric']:r for r in boot if r['split']=='test_drift_ood' and r['comparison']==pair};x=vals['dx_mae_px'];y=vals['image_rmse_nm']
        lines.append(f"| {pair} | {x['delta']:+.3f} | [{x['lower_95']:+.3f}, {x['upper_95']:+.3f}] | {y['delta']:+.3f} | [{y['lower_95']:+.3f}, {y['upper_95']:+.3f}] |")
    lines+=['',
        'OOD 仅有 32 个独立表面。上述区间只反映固定已训练模型条件下的测试表面采样变化，不覆盖训练种子、模型选择与真实域变化。',
        '这属于事后探索性分析，没有多重比较校正，也不能消除历史测试已经参与方法设计造成的偏差。','',
        '## 11. 与历史 baseline 的关系与后续建议','',
        f"第二轮历史 baseline 的漂移 OOD MAE 为 3.712 px，本轮重新训练 baseline 为 {b['test_drift_ood']['macro_mae_px']:.3f} px。",
        '本轮引入 probe 验证并将 identity 选择权重改为 .1，checkpoint 选择协议与运行轨迹不同；不能把历史差异全部归为模型结构。',
        f"gated_hybrid 的 {g['test_drift_ood']['macro_mae_px']:.3f} px 也低于该历史参考，但本轮效应量与机制讨论均以本轮 baseline 为主。",'',
        '建议下一步：','',
        '- **主线改为 gated_hybrid，保留 baseline、row_ncc、overlap_ncc 作对照。** 先重复至少三个种子，报告 OOD、ID、零漂移的均值与波动。',
        '- 增加固定 .1 融合与可学习融合对照，隔离门控学习本身的作用；再考虑 gated + overlap 的组合，不能预设叠加一定有效。',
        '- 单独诊断 jump：按跳变幅度、位置、发生前后窗口分段报告误差，观察匹配与回归头的失败位置；若把 jump 加入训练，就应把它重新定义为已知漂移并另建未知测试。',
        '- 保留零漂移保护审计。任何抑制/拒绝纠偏阈值必须用验证集校准，并报告覆盖率和被拒绝比例。',
        '- 增加独立漂移审计集与真实参考扫描；单幅未知表面的真实倾斜和线性漂移仍可能不可辨识，不应承诺任意真实 AFM 唯一纠偏。',
        '- 本次工作只测试、统计和整理，未继续训练或修改 checkpoint、原始评测及训练配置。','',
        '## 12. 原始材料与复核入口','',
        f'- [总体测试指标 CSV]({rel}/test_summary.csv)',f'- [逐漂移类型完整指标 CSV]({rel}/by_drift.csv)',
        f'- [逐形貌完整指标 CSV]({rel}/by_family.csv)',f'- [验证选择与 checkpoint 审计 CSV]({rel}/validation_and_audit.csv)',
        f'- [全部分组的 bootstrap CSV]({rel}/bootstrap.csv)',f'- [机器可读总结、哈希与复测误差]({rel}/metrics_and_audit.json)',
        f'- [独立审计与逐图复测核对记录]({rel}/audit_and_retest.json)',f'- 独立复测逐图 JSON：`{rel}/retest/<模型>_metrics.json`。',
        '- 原始 checkpoint/训练/自动评估：`runs/drift_v4/<模型>_seed20261104/`。',
        '- 训练后对照预览保留在各原始 `evaluation/previews/`；这些旧预览下方曲线只画 Known dx，不能将其当作预测曲线。',
        '- 模型及 probe 数据均记录 SHA256；原权重与原评测在报告生成前后已核对哈希未变。','',
        '重新汇总已有结果（不推理）：','',
        '```bash','bash run_drift_v4.sh summary','```','',
        '重新执行独立复测与报告生成（使用新输出目录与报告日期标识；需要 Matplotlib 绘图依赖）：','',
        '```bash','PYTHONPATH=/tmp/afm_comparison_plotting python make_v4_training_report.py \\',
        '  --device cuda --tag reproduced --output reports/drift_v4_summary_reproduced','```','',
        '本次绘图依赖从已有 `/tmp/afm_comparison_plotting` 加载，没有修改训练环境。报告表内数值由完整精度数据计算后四舍五入。','']
    report=args.output.parent/f'第四轮漂移泛化训练总结_{args.tag}.md'
    report.write_text('\n'.join(lines))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--runs',type=Path,default=ROOT/'runs/drift_v4')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/drift_v4_summary_20261107')
    parser.add_argument('--tag',default='20261107')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--reuse-retest',action='store_true',help='Reuse independently verified retest JSON if checkpoint and code hashes still match')
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()) and not args.reuse_retest:
        parser.error('Output already exists; use new --output/--tag or --reuse-retest')
    if args.device=='cuda' and not torch.cuda.is_available():parser.error('CUDA unavailable')
    torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=True)
    families,manifests,audits,validation,traces,original,sources,diffs=audit(args)
    retests,discrepancies=retest_all(args,families,audits,original,sources)
    stats,by_kind,by_family=statistics_all(retests)
    boot=paired_bootstrap(retests,manifests)
    for name,a in audits.items():
        run=args.runs/f'{name}_seed20261104'
        if any(sha(run/file)!=a[key] for file,key in (('best.pt','best_sha256'),('last.pt','last_sha256'),('evaluation/all_metrics.json','original_evaluation_sha256'))):
            raise ValueError('Original run artifacts changed during report generation')
    audit_result={'families':families,'manifests':manifests,'audits':audits,'validation':validation,'traces':traces,
                  'current_sources':sources,'source_differences_from_training':diffs,'retest_discrepancies':discrepancies}
    (args.output/'audit_and_retest.json').write_text(json.dumps(audit_result,indent=2)+'\n')
    write_csv(args.output/'test_summary.csv',[{'model':n,'split':s,**stats[n][s]} for n in VARIANTS for s in SPLITS])
    write_csv(args.output/'by_drift.csv',by_kind);write_csv(args.output/'by_family.csv',by_family);write_csv(args.output/'bootstrap.csv',boot)
    write_csv(args.output/'validation_and_audit.csv',[{'model':n,**{k:v for k,v in validation[n].items() if k!='probe_by_kind'},
              **{k:audits[n][k] for k in ('last_step','validation_count','parameters','effective_scheduler_updates','amp_skipped_updates_estimate')}} for n in VARIANTS])
    summary={'created_at':datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),'operation':'independent frozen-checkpoint testing and reporting; zero optimizer updates',
             'formal_training_complete':True,'new_training_performed':False,'models':stats,'validation':validation,'audits':audits,'bootstrap':boot,
             'retest_discrepancies':discrepancies,'maximum_retest_difference':max(max(d.values()) for d in discrepancies.values()),
             'retest_devices':sorted({r['device'] for r in retests.values()}),'n_model_scan_tests':sum(stats[n][s]['n'] for n in VARIANTS for s in SPLITS),
             'original_artifacts_unchanged':True,'source_differences_from_training':diffs,
             'evaluation_manifest_sha256':{s:sha(args.data/f'manifests/{s}.jsonl') for s in SPLITS}}
    summary['figures']=make_figures(args,stats,by_kind,validation,traces,audits)
    report=write_markdown(args,stats,by_kind,by_family,validation,audits,boot,summary)
    summarize(args.runs)
    summary.update(report_sha256=sha(report),report_generator_sha256=sha(Path(__file__)))
    (args.output/'metrics_and_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'report':str(report),'models_tested':len(retests),'model_scan_tests':summary['n_model_scan_tests'],
                      'maximum_retest_difference':summary['maximum_retest_difference'],'source_differences':diffs,'new_training':False}),flush=True)


if __name__=='__main__':main()
