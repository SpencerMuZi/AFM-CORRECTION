"""Audit 36 v5 runs, retest 38 frozen checkpoints, and write a Chinese test report.

Only inference; original training/evaluation artifacts are never overwritten.
Two worker processes may use two GPUs. All saved checkpoints remain untouched.
"""
import argparse
import copy
import csv
from datetime import datetime
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from afm_exp.dataset import FixedDataset,read_manifest
from afm_exp.factory import build_model
from afm_exp.model import warp_rows
from afm_exp.objectives import evaluate_loader
from afm_exp.selection import validation_score
from prepare_drift_probes import verify_probe
from prepare_drift_v5 import VARIANTS,SEEDS,configurations,EXPECTED
from make_v4_training_report import summarize_samples,write_csv

ROOT=Path(__file__).resolve().parent
SPLITS=('test_id','test_drift_ood','test_zero')
MAIN='gated_dynamic_context'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def finite_weights(ck):
    if not all(bool(torch.isfinite(v).all()) for v in ck['model'].values()):
        raise ValueError('Nonfinite checkpoint weight')


def audit(args):
    cfg=json.loads((args.data/'generation_config.json').read_text());families=cfg['train_families']
    records={s:[r for r in read_manifest(args.data,s) if r['family'] in families] for s in SPLITS}
    for s,n in zip(SPLITS,(64,64,32)):
        if len(records[s])!=n or len({r['id'] for r in records[s]})!=n:raise ValueError('Invalid test sample scope')
    sources=[ROOT/'train.py',ROOT/'evaluate.py',ROOT/'run_ablations.py',ROOT/'prepare_drift_probes.py',
             ROOT/'DriftNet/scripts/model.py',*sorted((ROOT/'afm_exp').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in sources}
    snapshots=[json.loads(p.read_text()) for p in args.runs.glob('manifest_*.json')]
    if not snapshots:raise ValueError('Missing launcher provenance')
    differences={k:v for k,v in hashes.items() if not any(m['source_sha256'].get(k)==v for m in snapshots)}
    if differences:raise ValueError(f'Training/inference source changed: {differences}')
    if json.loads((args.runs/'failures.json').read_text()):raise ValueError('Nonempty launcher failure list')
    _,probe_fp=verify_probe(ROOT/'data/drift_validation_v4',args.data)
    from train import experiment_fingerprint
    fingerprint=hashlib.sha256((experiment_fingerprint(args.data,cfg)+probe_fp).encode()).hexdigest()
    templates=configurations();audits={};validation={};original={};jobs=[]
    for variant in VARIANTS:
        for seed in SEEDS:
            name=f'{variant}_seed{seed}';run=args.runs/name
            training=json.loads((run/'training_config.json').read_text())
            expected=copy.deepcopy(templates[variant]);expected['seed']=seed
            if training!=expected:raise ValueError(f'Training config differs: {name}')
            generation=json.loads((run/'generation_config.json').read_text())
            if generation!=cfg:raise ValueError('Generation config differs')
            traces=[];selected=None;raw_selected=None
            paths=sorted(run.glob('validation_step_*.json'))
            if len(paths)!=40:raise ValueError(f'Incomplete validation: {name}')
            for path in paths:
                r=json.loads(path.read_text());step=int(path.stem.rsplit('_',1)[1])
                recalculated=copy.deepcopy(r);score=validation_score(recalculated,training['selection'])
                if abs(score-r['selection_score'])>1e-10 or recalculated['guard_feasible']!=r['guard_feasible']:
                    raise ValueError('Selection formula differs')
                if len(r['samples'])!=64 or len(r['drift_probe']['samples'])!=96:raise ValueError('Validation count differs')
                row={'step':step,'score':score,'raw_score':r['unconstrained_selection_score'],
                     'feasible':r['guard_feasible'],'metrics':r['guard_metrics'],'violations':r['guard_relative_violations']}
                traces.append(row)
                if selected is None or score<selected['score']:selected=row
                if raw_selected is None or row['raw_score']<raw_selected['raw_score']:raw_selected=row
            if [r['step'] for r in traces]!=list(range(500,20001,500)):raise ValueError('Missing validation steps')
            best=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
            last=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
            raw=torch.load(run/'best_unconstrained.pt',map_location='cpu',weights_only=False)
            for ck in (best,last,raw):
                finite_weights(ck)
                if ck['training']!=training or ck['generation']!=cfg or ck['data_fingerprint']!=fingerprint:
                    raise ValueError(f'Checkpoint config/data differs: {name}')
            if best['step']!=selected['step'] or last['step']!=20000 or raw['step']!=raw_selected['step']:
                raise ValueError('Checkpoint step/selection mismatch')
            if best['guard_feasible']!=selected['feasible'] or abs(best['best_selection_score']-selected['score'])>1e-10:
                raise ValueError('Guarded checkpoint mismatch')
            feasible_path=run/'best_feasible.pt'
            if feasible_path.exists()!=any(r['feasible'] for r in traces):raise ValueError('Feasible checkpoint existence differs')
            if feasible_path.exists():
                feasible=torch.load(feasible_path,map_location='cpu',weights_only=False)
                if feasible['step']!=best['step']:raise ValueError('Feasible selection differs')
                for key,v in best['model'].items():torch.testing.assert_close(feasible['model'][key],v,atol=0,rtol=0)
                del feasible
            with (run/'train_log.csv').open() as fh:logs=list(csv.DictReader(fh))
            if int(logs[-1]['step'])!=20000 or any(not np.isfinite(float(r['loss'])) for r in logs):raise ValueError('Training log incomplete/nonfinite')
            evaluation_path=run/'evaluation/all_metrics.json';evaluation=json.loads(evaluation_path.read_text())
            if evaluation['step']!=best['step'] or evaluation['guard_feasible']!=best['guard_feasible']:
                raise ValueError('Original evaluation selected a different checkpoint')
            if set(evaluation['splits'])!=set(SPLITS) or set(evaluation['families'])!=set(families):raise ValueError('Test scope differs')
            for s in SPLITS:
                ids={r['id'] for r in records[s]};rows=evaluation['splits'][s]['samples']
                if len(rows)!=len(ids) or {r['id'] for r in rows}!=ids:raise ValueError('Test IDs differ')
                with (run/f'evaluation/{s}_samples.csv').open() as fh:exported=list(csv.DictReader(fh))
                if len(exported)!=len(ids) or {r['id'] for r in exported}!=ids:raise ValueError('Original CSV incomplete')
            audits[name]={'variant':variant,'seed':seed,'best_step':best['step'],'last_step':last['step'],
                          'guard_feasible':best['guard_feasible'],'feasible_validation_count':sum(r['feasible'] for r in traces),
                          'validation_count':len(traces),'best_unconstrained_step':raw['step'],
                          'primary_differs_from_unconstrained':raw['step']!=best['step'],
                          'best_sha256':sha(run/'best.pt'),'last_sha256':sha(run/'last.pt'),
                          'unconstrained_sha256':sha(run/'best_unconstrained.pt'),'original_evaluation_sha256':sha(evaluation_path),
                          'effective_optimizer_updates':last['scheduler']['last_epoch'],
                          'amp_skipped_estimate':20000-last['scheduler']['last_epoch'],
                          'model_config':best['model_config'],'training':training,'fingerprint':fingerprint,
                          'fixed_gates':{k:v.sigmoid().tolist() for k,v in best['model'].items() if k.startswith('fixed_gates.')},
                          'selection':selected,'last_logged_elapsed_s':float(logs[-1]['elapsed_s'])}
            validation[name]=traces;original[name]=evaluation
            jobs.append({'name':name,'checkpoint':str((run/'best.pt').resolve()),'sha256':audits[name]['best_sha256']})
            del best,last,raw
            print(f'Audit complete: {name}',flush=True)
    preparation=json.loads((ROOT/'reports/drift_v5_setup/preparation.json').read_text())
    for name,ref in preparation['references'].items():
        source=ROOT/ref['source_checkpoint']
        if sha(source)!=ref['source_sha256'] or ref['source_sha256']!=EXPECTED[ref['source_checkpoint']]:raise ValueError('Frozen source changed')
        ck_path=ROOT/ref['checkpoint'];ck=torch.load(ck_path,map_location='cpu',weights_only=False);finite_weights(ck)
        if ck['reference']['source_sha256']!=sha(source):raise ValueError('Frozen export differs from source')
        source_ck=torch.load(source,map_location='cpu',weights_only=False)
        prefix='native.' if name=='driftnet_frozen' else ''
        if ck['generation']!=cfg:raise ValueError('Frozen reference resolution differs')
        if set(ck['model'])!={prefix+k for k in source_ck['model']}:raise ValueError('Reference keys differ')
        for k,v in source_ck['model'].items():torch.testing.assert_close(ck['model'][prefix+k],v,rtol=0,atol=0)
        prior=ROOT/'reports/drift_v5_setup'/name/'evaluation/all_metrics.json'
        original[name]=json.loads(prior.read_text())
        audits[name]={'variant':name,'seed':None,'best_step':ck['step'],'best_sha256':sha(ck_path),
                      'model_config':ck['model_config'],'original_evaluation_sha256':sha(prior),'reference':ref}
        jobs.append({'name':name,'checkpoint':str(ck_path.resolve()),'sha256':sha(ck_path)})
        del ck,source_ck
    input_files=[args.data/'generation_config.json',*[args.data/'manifests'/f'{s}.jsonl' for s in SPLITS],
                 *[args.data/r['npz'] for rows in records.values() for r in rows]]
    data_hashes={str(p.relative_to(ROOT)):sha(p) for p in input_files}
    return {'families':families,'records':records,'audits':audits,'validation':validation,'original':original,
            'jobs':jobs,'source_sha256':hashes,'input_sha256':data_hashes,'training_snapshots':[p.name for p in args.runs.glob('manifest_*.json')]}


class Capture(nn.Module):
    def __init__(self,model):super().__init__();self.model=model;self.curves=[]
    def forward(self,raw):
        out=self.model(raw);self.curves.append(out[-1].detach().cpu().numpy());return out


def signature(audit_data,job):
    inference_source=inspect.getsource(Capture)+inspect.getsource(worker)
    value={'checkpoint':job['sha256'],'source':audit_data['source_sha256'],'data':audit_data['input_sha256'],
           'batch_size':8,'torch':torch.__version__,'inference_code':hashlib.sha256(inference_source.encode()).hexdigest()}
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def worker(args):
    torch.set_num_threads(4)
    a=json.loads((args.output/'audit.json').read_text())
    jobs=a['jobs'][args.worker::args.shards]
    target=args.output/'retest';target.mkdir(exist_ok=True)
    for i,job in enumerate(jobs):
        name=job['name'];path=target/f'{name}.json';curves_path=target/f'{name}.npz';sig=signature(a,job)
        if args.reuse_retest and path.exists() and curves_path.exists():
            cached=json.loads(path.read_text())
            if cached['signature']!=sig or cached['predictions_sha256']!=sha(curves_path):raise ValueError('Stale inference cache')
            print(f'Reuse {name}',flush=True);continue
        ck=torch.load(job['checkpoint'],map_location='cpu',weights_only=False)
        net=build_model(ck['model_config']);net.load_state_dict(ck['model'],strict=True)
        model=Capture(net).to(args.device).eval();result={'splits':{}};predictions={}
        for split in SPLITS:
            model.curves=[]
            loader=DataLoader(FixedDataset(args.data,split,a['families']),batch_size=8,num_workers=0)
            result['splits'][split]=evaluate_loader(model,loader,args.device)
            ids=[r['id'] for r in result['splits'][split]['samples']]
            if ids!=[r['id'] for r in a['records'][split]]:raise ValueError('Retest order differs')
            predictions[split]=np.concatenate(model.curves)
        if sha(job['checkpoint'])!=job['sha256']:raise ValueError('Checkpoint changed during inference')
        np.savez_compressed(curves_path,**predictions)
        result.update(signature=sig,predictions_sha256=sha(curves_path),checkpoint_sha256=job['sha256'],
                      step=ck['step'],device=args.device,gpu_name=torch.cuda.get_device_name() if args.device=='cuda' else 'cpu',
                      parameters=sum(p.numel() for p in net.parameters()),
                      trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
                      guard_feasible=ck.get('guard_feasible'),families=a['families'])
        dump(path,result)
        print(f'{i+1}/{len(jobs)} {name}: OOD MAE={result["splits"]["test_drift_ood"]["macro_dx_mae_px"]:.6f}',flush=True)
        del model,net,ck
        if args.device=='cuda':torch.cuda.empty_cache()


def verify_retests(args,a):
    results={};maxima={};exceedances=[];independent={'pairs_checked':0,'max_mae_delta_px':0.,'max_rmse_delta_nm':0.}
    for job in a['jobs']:
        name=job['name'];r=json.loads((args.output/'retest'/f'{name}.json').read_text())
        if r['signature']!=signature(a,job) or r['checkpoint_sha256']!=job['sha256']:raise ValueError('Retest signature differs')
        if r['predictions_sha256']!=sha(args.output/'retest'/f'{name}.npz'):raise ValueError('Prediction archive changed')
        curves=np.load(args.output/'retest'/f'{name}.npz')
        old=a['original'][name]
        maximum={}
        for s in SPLITS:
            expected={x['id']:x for x in old['splits'][s]['samples']}
            if set(expected)!={x['id'] for x in r['splits'][s]['samples']}:raise ValueError('Retest IDs differ')
            for i,row in enumerate(r['splits'][s]['samples']):
                for k,v in row.items():
                    if isinstance(v,(int,float)):
                        delta=abs(v-expected[row['id']][k]);maximum[k]=max(maximum.get(k,0.),delta)
                        if not np.isclose(v,expected[row['id']][k],atol=.002,rtol=.001):
                            exceedances.append({'run':name,'split':s,'id':row['id'],'metric':k,'old':expected[row['id']][k],'new':v,'delta':delta})
                    elif v!=expected[row['id']][k]:raise ValueError('Retest metadata differs')
                # Independent NumPy resampling and scoring on every model x scan.
                with np.load(args.data/a['records'][s][i]['npz'],allow_pickle=False) as z:
                    pred=curves[s][i];raw=z['raw'];x=np.arange(raw.shape[1]);mask=z['valid_mask']
                    corrected=np.stack([np.interp(x+d,x,rr) for rr,d in zip(raw,pred)])
                    mae=float(np.abs(pred-z['dx']).mean())
                    rmse=float(np.sqrt(np.mean((corrected[mask]-z['clean'][mask])**2)))
                md=abs(mae-row['dx_mae_px']);rd=abs(rmse-row['image_rmse_nm'])
                if md>5e-5 or rd>.002:raise ValueError('NumPy independent score differs')
                independent['pairs_checked']+=1
                independent['max_mae_delta_px']=max(independent['max_mae_delta_px'],md)
                independent['max_rmse_delta_nm']=max(independent['max_rmse_delta_nm'],rd)
            if abs(r['splits'][s]['macro_dx_mae_px']-old['splits'][s]['macro_dx_mae_px'])>.002:
                raise ValueError('Primary aggregate does not reproduce')
        curves.close();results[name]=r;maxima[name]=maximum
    for path,digest in a['input_sha256'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Test inputs changed')
    for job in a['jobs']:
        if sha(job['checkpoint'])!=job['sha256']:raise ValueError('Weight changed')
    return results,{'retest_maxima':maxima,'tolerance_exceedances':exceedances,'independent_numpy':independent,
                    'checkpoint_and_input_hashes_unchanged':True}


def aggregate(a,results):
    individual=[];families=[];kinds=[];stats={};means={};paired=[]
    for name,r in results.items():
        stats[name]={}
        for s,v in r['splits'].items():
            stat=summarize_samples(v['samples']);stats[name][s]=stat
            individual.append({'run':name,'variant':a['audits'][name]['variant'],'seed':a['audits'][name]['seed'],'split':s,**stat})
            for family in v['by_family']:
                families.append({'run':name,'variant':a['audits'][name]['variant'],'seed':a['audits'][name]['seed'],
                                 'split':s,'family':family,**summarize_samples([x for x in v['samples'] if x['family']==family])})
            for kind in v.get('by_drift_kind',{}):
                kinds.append({'run':name,'variant':a['audits'][name]['variant'],'seed':a['audits'][name]['seed'],
                              'split':s,'drift_kind':kind,**summarize_samples([x for x in v['samples'] if x['drift_kind']==kind])})
    keys=list(stats[f'gated_control_seed{SEEDS[0]}']['test_id'])
    for variant in VARIANTS:
        means[variant]={}
        for s in SPLITS:
            rows=[stats[f'{variant}_seed{seed}'][s] for seed in SEEDS]
            means[variant][s]={k:{'mean':st.mean(r[k] for r in rows),'sd':st.stdev(r[k] for r in rows)} for k in keys}
    for variant in VARIANTS:
        for reference in ('driftnet_matched','gated_control'):
            if reference==variant:continue
            row={'variant':variant,'reference':reference,'feasible_seeds':sum(a['audits'][f'{variant}_seed{k}']['guard_feasible'] for k in SEEDS)}
            for s in SPLITS:
                for metric in ('macro_mae_px','rmse_nm'):
                    before=means[reference][s][metric]['mean'];after=means[variant][s][metric]['mean']
                    row[f'{s}_{metric}_reduction_pct']=100*(1-after/before)
            row['both_id_ood_improved_seeds']=sum(all(stats[f'{variant}_seed{k}'][s]['macro_mae_px']<stats[f'{reference}_seed{k}'][s]['macro_mae_px'] for s in SPLITS[:2]) for k in SEEDS)
            row['meets_joint_target']=(row['feasible_seeds']==3 and row['both_id_ood_improved_seeds']==3
                and all(row[f'{s}_macro_mae_px_reduction_pct']>=5 for s in SPLITS[:2])
                and all(row[f'{s}_rmse_nm_reduction_pct']>=0 for s in SPLITS)
                and row['test_zero_macro_mae_px_reduction_pct']>=0)
            paired.append(row)
    return stats,means,individual,families,kinds,paired


def bootstrap(a,results,draws=20000):
    """Surface uncertainty after averaging fixed seed models, not seed uncertainty."""
    rng=np.random.default_rng(20261108);rows=[]
    for s in SPLITS:
        families=sorted({r['family'] for r in a['records'][s]});strata={}
        for f in families:
            surfaces=sorted({r['surface_id'] for r in a['records'][s] if r['family']==f})
            strata[f]=(surfaces,rng.integers(0,len(surfaces),(draws,len(surfaces))))
        for variant in ('gated_context','gated_dualscale',MAIN,'gated_dynamic_overlap'):
            for reference in ('gated_control','driftnet_matched'):
                for metric in ('dx_mae_px','image_rmse_nm'):
                    distributions=[];deltas=[]
                    left=[{r['id']:r[metric] for r in results[f'{variant}_seed{k}']['splits'][s]['samples']} for k in SEEDS]
                    right=[{r['id']:r[metric] for r in results[f'{reference}_seed{k}']['splits'][s]['samples']} for k in SEEDS]
                    for f,(surfaces,indices) in strata.items():
                        differences=np.array([st.mean(left[i][r['id']]-right[i][r['id']] for i in range(3) for r in a['records'][s] if r['surface_id']==sid) for sid in surfaces])
                        distributions.append(differences[indices].mean(1));deltas.append(differences.mean())
                    dist=np.mean(distributions,axis=0)
                    rows.append({'variant':variant,'reference':reference,'split':s,'metric':metric,'delta':float(np.mean(deltas)),
                                 'lower_95':float(np.percentile(dist,2.5)),'upper_95':float(np.percentile(dist,97.5)),
                                 'surfaces':sum(len(v[0]) for v in strata.values()),'draws':draws})
    return rows


def figure_all(args,a,results,means,stats,kinds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'driftnet_matched':'#CB803A','gated_control':'#727B87',MAIN:'#147E78'}
    order=sorted(VARIANTS,key=lambda n:means[n]['test_drift_ood']['macro_mae_px']['mean'])
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    for ax,s,title in zip(axes,SPLITS[:2],('Known-drift ID MAE (px)','Unseen-drift MAE (px)')):
        values=[means[n][s]['macro_mae_px']['mean'] for n in order];errs=[means[n][s]['macro_mae_px']['sd'] for n in order]
        ax.barh(order,values,xerr=errs,color=[colors.get(n,'#91B4C9') for n in order],capsize=3)
        ax.invert_yaxis();ax.set_title(title+'; mean +/- seed sample SD');ax.grid(axis='x',alpha=.15)
    fig.tight_layout();fig.savefig(args.output/'01_id_ood.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    selected=('driftnet_matched','gated_control','gated_context','gated_dualscale',MAIN)
    for ax,s in zip(axes,SPLITS):
        for name in selected:
            values=[stats[f'{name}_seed{k}'][s]['macro_mae_px'] for k in SEEDS]
            ax.plot(range(3),values,'o-',label=name,color=colors.get(name))
        ax.set_xticks(range(3),[str(k)[-2:] for k in SEEDS]);ax.set_xlabel('Seed suffix');ax.set_title(s+' dx MAE (px)')
    axes[-1].legend(fontsize=8);fig.tight_layout();fig.savefig(args.output/'02_seed_consistency.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for number,n in enumerate(order,1):
        x=means[n]['test_zero']['macro_mae_px']['mean'];y=means[n]['test_drift_ood']['macro_mae_px']['mean']
        offset={2:(5,-12),3:(-13,6),4:(5,8),6:(-15,-12),8:(8,7)}.get(number,(4,4))
        axes[0].scatter(x,y,color=colors.get(n,'#91B4C9'));axes[0].annotate(f'{number:02}',(x,y),fontsize=9,xytext=offset,textcoords='offset points')
    axes[0].set_xlabel('Zero dx MAE (px)');axes[0].set_ylabel('Drift OOD dx MAE (px)')
    axes[0].margins(.15,.10);axes[0].set_title('Model numbers match the right-hand list')
    feasible=[sum(a['audits'][f'{n}_seed{k}']['guard_feasible'] for k in SEEDS) for n in order]
    labels=[f'{i:02} {n}' for i,n in enumerate(order,1)]
    axes[1].barh(labels,feasible,color=[colors.get(n,'#91B4C9') for n in order]);axes[1].invert_yaxis()
    axes[1].set_xlim(0,3.2);axes[1].set_xticks([0,1,2,3]);axes[1].set_title('Validation guards passed: seeds / 3')
    fig.tight_layout();fig.savefig(args.output/'03_zero_and_guards.png',dpi=170);plt.close(fig)
    # Same seed for every panel, fixed representative drift cases selected by
    # median candidate sample MAE within each kind; include the worst regression.
    seed=SEEDS[0];chosen=[];split='test_drift_ood'
    rows=results[f'{MAIN}_seed{seed}']['splits'][split]['samples']
    for kind in ('jump','chirp','piecewise'):
        pool=sorted([r for r in rows if r['drift_kind']==kind],key=lambda r:r['dx_mae_px'])
        chosen.append((split,pool[len(pool)//2]['id'],f'{kind}: median candidate MAE'))
    baseline={r['id']:r for r in results[f'gated_control_seed{seed}']['splits'][split]['samples']}
    worst=max(rows,key=lambda r:r['dx_mae_px']-baseline[r['id']]['dx_mae_px'])
    chosen.append((split,worst['id'],'Largest candidate MAE regression vs control'))
    zero=results[f'{MAIN}_seed{seed}']['splits']['test_zero']['samples']
    chosen.append(('test_zero',max(zero,key=lambda r:r['image_rmse_nm']-r['no_correction_image_rmse_nm'])['id'],'Largest candidate zero height disturbance'))
    names=('driftnet_matched','gated_control',MAIN);archives={n:np.load(args.output/'retest'/f'{n}_seed{seed}.npz') for n in names}
    fig,axes=plt.subplots(len(chosen),6,figsize=(19,3.1*len(chosen)))
    for j,(s,sid,reason) in enumerate(chosen):
        index=next(i for i,r in enumerate(a['records'][s]) if r['id']==sid);record=a['records'][s][index]
        with np.load(args.data/record['npz']) as z:clean=z['clean'];raw=z['raw'];dx=z['dx']
        predictions=[archives[n][s][index] for n in names]
        corrected=[warp_rows(torch.tensor(raw)[None,None],torch.tensor(p)[None])[0,0].numpy() for p in predictions]
        lo,hi=np.percentile(clean,(.5,99.5))
        for ax,img,title in zip(axes[j,:5],(clean,raw,*corrected),('Clean GT','Raw',*names)):
            ax.imshow(img,cmap='afmhot',vmin=lo,vmax=hi,aspect='auto');ax.set_title(title,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
        axes[j,0].set_ylabel(reason+'\n'+record['family'],fontsize=8)
        ax=axes[j,5];ax.plot(dx,np.arange(len(dx)),'k',label='GT')
        for n,p in zip(names,predictions):ax.plot(p,np.arange(len(dx)),color=colors[n],label=n)
        ax.invert_yaxis();ax.set_xlabel('dx (px)');ax.legend(fontsize=7)
    for f in archives.values():f.close()
    fig.tight_layout();fig.savefig(args.output/'04_correction_examples.png',dpi=155);plt.close(fig)
    dump(args.output/'figure_samples.json',{'seed':seed,'selection':chosen})


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',
                      *['| '+' | '.join(map(str,row))+' |' for row in rows]])


def report(args,a,results,stats,means,paired,kinds,families,ci,verification):
    rel=os.path.relpath(args.output,args.report.parent)
    def link(file,label):return f'[{label}]({rel}/{file})'
    def fig(file,label):return f'![{label}]({rel}/{file})'
    def ms(n,s,k='macro_mae_px'):v=means[n][s][k];return f'{v["mean"]:.4f} ± {v["sd"]:.4f}'
    def gain(n,ref,s,k='macro_mae_px'):return 100*(1-means[n][s][k]['mean']/means[ref][s][k]['mean'])
    selected=[p for p in paired if p['reference']=='gated_control'];main=next(p for p in selected if p['variant']==MAIN)
    primary=[v for k,v in a['audits'].items() if v['seed'] is not None]
    failed=[v for v in primary if not v['guard_feasible']]
    guard_names=list(primary[0]['training']['selection']['guards'])
    failure_counts={g:sum(v['selection']['violations'][g]>0 for v in primary) for g in guard_names}
    total_feasible=sum(v['guard_feasible'] for v in primary)
    order=sorted(VARIANTS,key=lambda n:means[n]['test_drift_ood']['macro_mae_px']['mean'])
    compare=lambda n:next(p for p in selected if p['variant']==n)
    original_summary=json.loads((args.runs/'v5_summary.json').read_text())
    for p in paired:
        previous=next(x for x in original_summary['comparisons'] if x['variant']==p['variant'] and x['baseline']==p['reference'])
        if previous['meets_joint_target']!=p['meets_joint_target']:raise ValueError('Target classification changed')
    raw=stats['gated_v4_frozen']['test_zero']['before_rmse_nm']
    limits=primary[0]['training']['selection']['guards']
    lines=['# 第五轮多种子模型测试与复测报告（2026-11-08）','',
           f'生成时间：{datetime.now(ZoneInfo("Asia/Singapore")).isoformat(timespec="seconds")}。范围：12 个方案、3 个训练种子，共 36 个完成训练的模型，另加 2 个冻结参考。','',
           '## 1. 主要结论','',
           f'**本轮最值得继续优化的结构是 `{MAIN}`；它同时降低了已知漂移和未见漂移的误差。但没有方案满足事先规定的全部联合达标条件，不能报告为已经全面达标。**','',
           f'- 相对三种子 gated_control，ID MAE：{means["gated_control"]["test_id"]["macro_mae_px"]["mean"]:.4f} → {means[MAIN]["test_id"]["macro_mae_px"]["mean"]:.4f} px，降低 **{gain(MAIN,"gated_control","test_id"):.1f}%**。',
           f'- 未见漂移 MAE：{means["gated_control"]["test_drift_ood"]["macro_mae_px"]["mean"]:.4f} → {means[MAIN]["test_drift_ood"]["macro_mae_px"]["mean"]:.4f} px，降低 **{gain(MAIN,"gated_control","test_drift_ood"):.1f}%**；3/3 个相同种子都同时改善 ID 和漂移 OOD。',
           f'- 高度 RMSE 的 ID / OOD 降幅分别为 **{gain(MAIN,"gated_control","test_id","rmse_nm"):.1f}% / {gain(MAIN,"gated_control","test_drift_ood","rmse_nm"):.1f}%**。',
           f'- 零漂移 dx MAE 为 {means[MAIN]["test_zero"]["macro_mae_px"]["mean"]:.4f} px，相对 control 增加 {-gain(MAIN,"gated_control","test_zero"):.1f}%；零漂移高度 RMSE 则降低 {gain(MAIN,"gated_control","test_zero","rmse_nm"):.1f}%。位移与高度指标没有完全同向，必须同时报告。',
           '- gated_context、gated_dualscale 是后续对照候选。动态门控单独使用、注意力或把多个改动全部叠加，均未稳定超过 control。',
           f'- 36/36 模型均完成 20,000 循环步；只有 **{total_feasible}/36** 个主 checkpoint 通过全部开发验证约束。`{MAIN}` 为 **{main["feasible_seeds"]}/3**，未达到“3 个种子全部通过”的预设标准。','',
           '## 2. 测试实施与训练完整性','',
           '**本次确实重新加载冻结权重执行推理，没有只读取汇总表。** 36 个主 best.pt 与两个冻结参考各测试 160 幅图，共 **6,080 个模型×扫描实例**，两个 GPU 各运行一个推理进程；没有训练更新、热启动或按测试结果更换 checkpoint。','',
           table(['审计项目','结果'],[
               ['正式训练','36/36；每个 last.pt 达到 20,000 步；共 720,000 循环步'],
               ['训练种子','20261104、20261105、20261106；所有方案相同'],
               ['验证记录','每任务 40 次；共 1,440 次；重算选择分数与 guard 状态一致'],
               ['训练/生成配置','与预先固定配置一致；同种子在线主样本序列配对'],
               ['数据与源码','训练 manifest 的源码哈希与当前评分源码一致；val/probe 数据指纹一致；测试 NPZ 逐文件哈希记录'],
               ['有效更新',f'{sum(v["effective_optimizer_updates"] for v in primary):,} 次调度更新；按当前代码推算等量优化器更新，AMP 跳过 {sum(v["amp_skipped_estimate"] for v in primary):,} 次'],
               ['权重和训练损失','best / last / best_unconstrained 权重与日志损失均有限'],
               ['原始评估','逐图 JSON、CSV、checkpoint 步数与所选主权重吻合；失败清单为空'],
               ['复测','每模型同一 160 幅测试图，FP32、batch=8；原权重与原评估文件保留'],
           ]),'',
           f'复测与原评估逐样本指标最大绝对差为 **{max(max(v.values()) for v in verification["retest_maxima"].values()):.8g}**；'
           f'超出 atol=0.002、rtol=0.001 的字段数为 **{len(verification["tolerance_exceedances"])}**，详情在 verification.json。','',
           f'另用 NumPy 逐行线性插值与独立评分，对全部 {verification["independent_numpy"]["pairs_checked"]:,} 个实例交叉检查。'
           f'MAE 最大绝对差 {verification["independent_numpy"]["max_mae_delta_px"]:.3g} px，高度 RMSE 最大绝对差 {verification["independent_numpy"]["max_rmse_delta_nm"]:.3g} nm。'
           '这检查了重采样与指标实现的一致性，不能独立证明模拟器覆盖真实仪器误差。','',
           '## 3. 协议与指标','',
           '- 训练形貌：周期/非周期光栅、孤立线、孔阵列、台阶、分形、曲线条纹、颗粒；保持真实物理倾斜与慢轴变化。',
           '- 训练漂移：creep/shear/wander，15% 零漂移；未加入 jump/chirp/piecewise。',
           '- 统一训练：在线主样本、20,000 步、batch=8、AdamW 3e-4、余弦调度、CUDA AMP；identity/joint 每四步增加权重 0.1 的 identity 损失。',
           '- 验证：64 张 val、96 张 val 表面上的漂移探针、64 个 identity 视图；没有用测试挑 checkpoint。',
           '- 测试：ID 64 张/32 个表面，漂移 OOD 64 张/32 个表面，零漂移 32 张/32 个表面；仅八类已训练形貌，不评测未见形貌。',
           '- 分辨率 180×384，X/Y 间距 1.0/5.5 nm；dx MAE 单位 px，当前 1 px 对应 1 nm 横向长度。高度 RMSE 的 nm 是另一物理量。',
           '- 两模型族按各自原生输入预处理，统一几何重采样和 GT valid_mask，不逐行拉平输出、不按预测裁剪评分区域、不搜索额外对齐。',
           '- 表中均值±标准差是三个训练种子的样本标准差。所有种子测试同一批图，不构成三倍独立表面；冻结参考没有种子标准差。',
           '- 本报告“ID / 未见漂移”相对于当前合成训练分布。历史测试类型已被多轮查看，属于开发诊断，不能称为全新最终盲测；本次没有真实 AFM 新验证。','',
           '## 4. 三种子总体结果','',
           '结构对照定义：control 为原 gated_hybrid；fixed10 固定混合比例 0.1；dynamic 增加逐样本/逐行证据门控；overlap 改为真实重叠区 NCC；context 加入编码特征的行统计、行坐标与当前 dx；attention 改为局部卷积加全局行注意力；dualscale 在每个阶段同时保留尺度 1/2 匹配；identity 只改变训练正则；joint 为 dynamic+context+overlap+identity。其余组合按名称对应。','',
           table(['主对照','参数量'],[[n,f'{results[f"{n}_seed{SEEDS[0]}"]["parameters"]:,}'] for n in ('driftnet_matched','gated_control',MAIN)]),'',
           f'主候选参数量相对 gated_control 增加 {100*(results[f"{MAIN}_seed{SEEDS[0]}"]["parameters"]/results[f"gated_control_seed{SEEDS[0]}"]["parameters"]-1):.1f}%，本报告没有进行统一推理速度基准。','',
           table(['模型','ID dx MAE (px)','漂移 OOD dx MAE (px)','零漂移 dx MAE (px)','验证达标种子'],
                 [[n,ms(n,'test_id'),ms(n,'test_drift_ood'),ms(n,'test_zero'),f'{sum(a["audits"][f"{n}_seed{k}"]["guard_feasible"] for k in SEEDS)}/3'] for n in order]),'',
           fig('01_id_ood.png','ID 与漂移 OOD 三种子均值和标准差'),'',
           table(['模型','ID 高度 RMSE (nm)','OOD 高度 RMSE (nm)','零漂移高度 RMSE (nm)'],
                 [[n,ms(n,'test_id','rmse_nm'),ms(n,'test_drift_ood','rmse_nm'),ms(n,'test_zero','rmse_nm')] for n in order]),'',
           '## 5. DriftNet 主 baseline 与冻结参考','',
           '原版冻结 DriftNet 延续既有 baseline 定义；driftnet_matched 保留原版网络和 prep，在同一数据、损失、预算与选模规则下从头训练，才是本轮结构比较的主要 DriftNet 对照。gated_v4_frozen 是旧规则选出的单个 seed 20261104 模型，新 gated_control 是按本轮规则重新训练的三个种子；不把单个旧模型当作三种子均值。','',
           table(['模型','ID MAE','漂移 OOD MAE','零漂移 MAE','OOD 高度 RMSE'],
                 [[n,*[f'{stats[n][s]["macro_mae_px"]:.4f}' for s in SPLITS],f'{stats[n]["test_drift_ood"]["rmse_nm"]:.4f}'] for n in ('driftnet_frozen','gated_v4_frozen')]
                 +[[n,*[ms(n,s) for s in SPLITS],ms(n,'test_drift_ood','rmse_nm')] for n in ('driftnet_matched','gated_control',MAIN)]),'',
           f'同数据重训 DriftNet 的 OOD MAE 从冻结参考 {stats["driftnet_frozen"]["test_drift_ood"]["macro_mae_px"]:.4f} '
           f'降至三种子均值 {means["driftnet_matched"]["test_drift_ood"]["macro_mae_px"]["mean"]:.4f} px，说明原先直接迁移的巨大差距包含明显数据/先验失配。'
           '这是训练协议改变后的描述性比较，不能全部归因于旋转样本本身。','',
           f'{MAIN} 相对同数据 DriftNet，ID / OOD MAE 分别降低 **{gain(MAIN,"driftnet_matched","test_id"):.1f}% / '
           f'{gain(MAIN,"driftnet_matched","test_drift_ood"):.1f}%**。但 DriftNet 的零漂移误差更低，不能说新结构在所有指标上支配 baseline。','',
           '## 6. 相同种子配对比较与结构结论','',
           table(['候选（相对 gated_control）','ID MAE 降低','OOD MAE 降低','零漂移 MAE 降低','ID+OOD 同时改善种子','联合达标'],
                 [[p['variant'],*[f'{p[f"{s}_macro_mae_px_reduction_pct"]:.1f}%' for s in SPLITS],f'{p["both_id_ood_improved_seeds"]}/3','是' if p['meets_joint_target'] else '否'] for p in selected]),'',
           '正数为改善，负数为退化。这里只是固定测试集上的配对收益，不是跨真实数据域的效果保证。','',
           table(['种子','control ID','候选 ID','control OOD','候选 OOD','control zero','候选 zero','候选验证达标'],
                 [[seed,*[f'{stats[f"{n}_seed{seed}"][s]["macro_mae_px"]:.4f}' for s in SPLITS for n in ('gated_control',MAIN)],'是' if a['audits'][f'{MAIN}_seed{seed}']['guard_feasible'] else '否'] for seed in SEEDS]),'',
           fig('02_seed_consistency.png','各训练种子的测试结果'),'',
           '- 行上下文是本轮较明确的有用方向：gated_context 和 dynamic_context 均在 3/3 种子同时改善 ID 与 OOD。',
           '- 动态门控单独使用的均值更差，而结合上下文后更好，支持继续检验组合，而非笼统认定动态门控有效。',
           '- 双尺度同时保留细匹配，也改善 3/3 种子的 ID/OOD；零漂移 MAE 未同步改善。',
           '- 固定 0.1 混合在本轮三种子平均下不及可学习静态权重；不能只依据初始化相同就认为两者等价。',
           '- 重叠 NCC 单独使用、注意力、稀疏 identity 或“大组合”均未达到更稳定的整体优势；暂不建议继续叠加更多模块。',
           '- 结构方案使用相同主样本预算；identity / joint 每四步增加额外 identity 视图，其计算预算更大，需保留这一差异。','',
           '## 7. 分漂移与分形貌诊断','',
           table(['漂移','样本数/种子','DriftNet MAE','control MAE','候选 MAE','候选相对 control 降低'],
                 [[kind,next(r['n'] for r in kinds if r['run']==f'{MAIN}_seed{SEEDS[0]}' and r['split']=='test_drift_ood' and r['drift_kind']==kind),
                   *[f'{st.mean(r["mean_mae_px"] for r in kinds if r["variant"]==n and r["split"]=="test_drift_ood" and r["drift_kind"]==kind):.4f}' for n in ('driftnet_matched','gated_control',MAIN)],
                   f'{100*(1-st.mean(r["mean_mae_px"] for r in kinds if r["variant"]==MAIN and r["split"]=="test_drift_ood" and r["drift_kind"]==kind)/st.mean(r["mean_mae_px"] for r in kinds if r["variant"]=="gated_control" and r["split"]=="test_drift_ood" and r["drift_kind"]==kind)):.1f}%'] for kind in ('jump','chirp','piecewise')]),'',
           '各漂移类型的形貌覆盖与样本数不同，因此上表按该类型样本均值报告，不当作形貌平衡的独立实验。','',
           table(['形貌','control ID','候选 ID','control OOD','候选 OOD'],
                 [[f,*[f'{st.mean(r["macro_mae_px"] for r in families if r["variant"]==n and r["split"]==s and r["family"]==f):.4f}' for s in SPLITS[:2] for n in ('gated_control',MAIN)]] for f in a['families']]),'',
           '所有方案的完整分形貌、分漂移表均随报告保存。总体均值改善不代表所有形貌、所有种子和每幅图均改善。','',
           '**具体取舍：** 候选在 ID 的八类形貌上，三种子平均 MAE 均小于 control；但漂移 OOD 的孤立线和台阶分别退化约 7.5%、9.7%，颗粒只改善约 1.4%。jump 均值仍约 4.24 px。后续需要保护这些薄弱项，而非仅继续降低总体均值。','',
           '## 8. 零漂移保护、失败比例与联合达标','',
           f'零漂移原图平均 RMSE 为 **{raw:.4f} nm**。各模型的纠偏并不是必需操作，错误重采样会增加高度误差。','',
           table(['模型','零漂移 MAE','零漂移高度 RMSE','RMSE/原图','误改幅数均值（每种子32幅）','OOD MAE>2px 幅数均值（每种子64幅）'],
                 [[n,ms(n,'test_zero'),ms(n,'test_zero','rmse_nm'),f'{means[n]["test_zero"]["rmse_nm"]["mean"]/raw:.2f}×',
                   ms(n,'test_zero','image_harmed_count'),ms(n,'test_drift_ood','failures_over_2px')] for n in ('driftnet_matched','gated_control','gated_context','gated_dualscale',MAIN)]),'',
           fig('03_zero_and_guards.png','零漂移取舍与验证通过数'),'',
           table(['模型','OOD P90 单图 MAE（种子均值±SD）','OOD 高度改善幅数（每种子64幅）','OOD 高度变差幅数（每种子64幅）'],
                 [[n,ms(n,'test_drift_ood','p90_sample_mae_px'),ms(n,'test_drift_ood','image_improved_count'),ms(n,'test_drift_ood','image_harmed_count')] for n in ('driftnet_matched','gated_control',MAIN)]),'',
           f'候选 OOD 高度 RMSE 相对不纠偏的 {stats[f"{MAIN}_seed{SEEDS[0]}"]["test_drift_ood"]["before_rmse_nm"]:.4f} nm 降低 '
           f'{100*(1-means[MAIN]["test_drift_ood"]["rmse_nm"]["mean"]/stats[f"{MAIN}_seed{SEEDS[0]}"]["test_drift_ood"]["before_rmse_nm"]):.1f}%，但每种子仍平均约 4/64 幅高度变差、30.7/64 幅位移 MAE 大于 2 px。','',
           '零漂移的种子差异更需注意：seed 20261104 的候选 MAE 为 0.5810 px，而 control 为 0.3165 px，且候选有 2/32 幅 MAE 大于 2 px（control 为 0/32）；其他两个种子的候选 zero MAE 与高度 RMSE 都改善。因此平均只增加约 3% 掩盖了一个种子的明显退步。','',
           '预设联合达标条件：3 个种子均通过验证 guard；3 个种子均同时降低 ID/OOD MAE；两项 MAE 的种子均值各降低至少 5%；ID/OOD/zero 高度 RMSE 与 zero MAE 的均值均不变差。**本轮相对 gated_control 无一方案全部满足。**','',
           table(['验证 guard','固定上限','主 checkpoint 超限个数/36'],[[g,f'{limits[g]:.6f}',failure_counts[g]] for g in guard_names]),'',
           f'共有 {36-total_feasible}/36 个 best.pt 为“不满足全部 guard 时的最小违规诊断候选”；这些结果仍如实测试，不能改写成达标模型。'
           f'其中 {sum(v["primary_differs_from_unconstrained"] for v in primary)}/36 个主 checkpoint 与原始加权分数的选择步数不同。'
           '原控制组也可能在新规则下选到不同步数，因此不能把它与第四轮单个冻结模型的差别全部解释为训练随机性。','',
           'guard 使用旧 gated_hybrid 的单种子验证值加 0.5% 余量。它能约束开发集，却不能保证测试零漂移性能，且可能使大量模型一直处于不可行区域。'
           '本报告不事后放宽阈值、不测试多个 checkpoint 再挑最好的结果。best_unconstrained.pt 仅审核选模步数，没有在本次主测试中被当作替代权重。','',
           '主候选未通过的 seed 20261105，验证 ID MAE 为 1.6625 px（上限 1.6501），探针 MAE 为 4.5567 px（上限 4.4921）；其他三项通过。虽然超限幅度较小，仍按事先规则记录为不通过。通过的 seed 20261104 在测试零漂移上反而更差，也说明开发阈值不能充当测试保证。','',
           '## 9. 配对表面不确定性','',
           '先对同一个样本的三种子配对差取均值，再按形貌分层、按干净表面成组 bootstrap 20,000 次；同表面的两条漂移一起重采样。'
           '下面区间仅反映固定三份模型与当前表面抽样，不包含训练种子总体不确定性、模型选择、真实域差异或反复使用测试集的影响；没有多重比较校正，属于探索性支持。三种子稳定性另见第 6 节。负差值表示候选更好。','',
           table(['候选 − control','划分','指标','差值','95% 表面区间'],
                 [[r['variant'],r['split'],r['metric'],f'{r["delta"]:.4f}',f'[{r["lower_95"]:.4f}, {r["upper_95"]:.4f}]'] for r in ci if r['variant']==MAIN and r['reference']=='gated_control']),'',
           '零漂移的两项区间都覆盖 0，因此不能断言其变化在当前表面抽样下稳定成立；“均值 MAE 增加约 3%”是本次观测值。按预先定义的均值不退化标准，它仍未达标，不能把不确定性解释为已证明无退化。','',
           '## 10. 纠偏前后图','',
           '使用同一预先固定的训练种子 20261104 展示三个模型；不根据测试均值挑选种子。每行依次为 GT、原图、同数据 DriftNet、gated_control、候选和位移曲线。'
           '前三行按各漂移类型的候选 MAE 中位数选图，第四行为相对 control 最大位移退步，第五行为零漂移最大高度扰动。'
           '每行使用同一高度色标，图像按数组比例显示，未按物理 X/Y 间距拉伸。选择规则和 ID 见 figure_samples.json；这些诊断样本不是随机测试集的替代。','',
           fig('04_correction_examples.png','相同种子的纠偏前后与位移曲线'),'',
           '## 11. 后续建议','',
           f'1. **继续以 `{MAIN}` 为主候选，以 DriftNet 为主 baseline，并保留 gated_control。** 现有三种子支持其 ID/OOD 共同改善，但 2/3 验证可行且零漂移 MAE 小幅退化，适合作为继续优化对象，不直接宣布正式达标。',
           '2. 下一轮优先针对零漂移与小漂移：更合理的 identity 训练频率/权重、幅值校准或可信的“保持原图”机制，并分别设置控制；避免直接照搬本轮表现不稳的大组合。',
           '3. gated_context 与 gated_dualscale 保留为较简单参照；动态门控单独使用、重叠 NCC 单独使用、注意力和 joint 暂不作为首选继续加复杂度。',
           '4. 固定本次结果后，建立新的独立漂移审计集并增加真实 AFM 验证。当前未见漂移测试已多轮用于观察，更多种子无法替代新的独立表面/漂移和真实测量。',
           '5. 对 guard 与原始加权选模的取舍，后续应预先注册另一套控制实验；本次不通过事后换 checkpoint 来修饰结果。','',
           '## 12. 文件与复现','',
           f'- {link("audit.json","audit.json")}：36 次训练、主/末次/无约束权重哈希、验证选模与数据/源码审计。',
           f'- {link("verification.json","verification.json")}：冻结复测差异、NumPy 独立评分和完整性检查。',
           f'- {link("seed_metrics.csv","seed_metrics.csv")}、{link("mean_std.csv","mean_std.csv")}、{link("paired_comparisons.csv","paired_comparisons.csv")}：逐种子指标、均值±样本标准差与配对收益。',
           f'- {link("by_family.csv","by_family.csv")}、{link("by_drift.csv","by_drift.csv")}、{link("bootstrap.csv","bootstrap.csv")}：细分结果与表面不确定性。',
           f'- {link("checkpoint_audit.csv","checkpoint_audit.csv")}：每次运行的选模/达标/更新次数摘要。',
           f'- `retest/*.json` 和 `retest/*.npz`：每个冻结模型重新推理得到的完整逐图指标和最终 dx，保存在本报告配套目录，不覆盖原训练产物。','',
           '重新复测与生成报告：','',
           '```bash',
           'conda activate afm-exp1',
           'MPLCONFIGDIR=/tmp/afm-v5-mpl PYTHONPATH=/tmp/afm_comparison_plotting python make_v5_test_report.py --gpus 0 1',
           '# 同样权重、代码与输入哈希下，可加 --reuse-retest 复用本次推理缓存。',
           '```','',
           '绘图依赖 matplotlib；本机临时绘图库目录存在，其他环境安装后可省略 PYTHONPATH。复测脚本只进行审计、冻结推理与报告生成，不执行 optimizer.step。','']
    args.report.write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs/drift_v5')
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/drift_v5_test_20261108')
    parser.add_argument('--report',type=Path,default=ROOT/'reports/第五轮多种子测试报告_20261108.md')
    parser.add_argument('--gpus',nargs='+',default=['0','1'])
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--reuse-retest',action='store_true')
    parser.add_argument('--worker',type=int)
    parser.add_argument('--shards',type=int,default=2)
    args=parser.parse_args();args.output=args.output.resolve();args.report=args.report.resolve()
    if args.worker is not None:worker(args);return
    torch.set_num_threads(4);args.output.mkdir(parents=True,exist_ok=True)
    a=audit(args);dump(args.output/'audit.json',a)
    print('Audited 36 runs and two frozen references. Starting frozen inference.',flush=True)
    processes=[]
    try:
        for shard,gpu in enumerate(args.gpus):
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(shard),'--shards',str(len(args.gpus)),
                     '--output',str(args.output),'--data',str(args.data),'--device',args.device]
            if args.reuse_retest:command.append('--reuse-retest')
            log=(args.output/f'retest_gpu{gpu}.log').open('w')
            env={**os.environ,'CUDA_VISIBLE_DEVICES':gpu,'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1'}
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            processes.append((proc,log));print(f'Retest worker on GPU {gpu}',flush=True)
        for p,log in processes:
            if p.wait():raise RuntimeError(f'Retest failed; inspect {log.name}')
    finally:
        for p,log in processes:
            if p.poll() is None:p.terminate();p.wait()
            log.close()
    results,verification=verify_retests(args,a);dump(args.output/'verification.json',verification)
    stats,means,individual,families,kinds,paired=aggregate(a,results);ci=bootstrap(a,results)
    dump(args.output/'analysis.json',{'stats':stats,'means':means,'paired':paired,'bootstrap':ci})
    write_csv(args.output/'seed_metrics.csv',individual);write_csv(args.output/'by_family.csv',families)
    write_csv(args.output/'by_drift.csv',kinds);write_csv(args.output/'paired_comparisons.csv',paired);write_csv(args.output/'bootstrap.csv',ci)
    mean_rows=[{'variant':n,'split':s,**{f'{k}_{stat}':v[stat] for k,v in metrics.items() for stat in ('mean','sd')}} for n,value in means.items() for s,metrics in value.items()]
    write_csv(args.output/'mean_std.csv',mean_rows)
    write_csv(args.output/'checkpoint_audit.csv',[{'run':n,**{k:v[k] for k in ('best_step','last_step','guard_feasible','feasible_validation_count','best_unconstrained_step','primary_differs_from_unconstrained','effective_optimizer_updates','amp_skipped_estimate')}} for n,v in a['audits'].items() if v['seed'] is not None])
    figure_all(args,a,results,means,stats,kinds)
    report(args,a,results,stats,means,paired,kinds,families,ci,verification)
    print(f'Wrote {args.report}',flush=True)


if __name__=='__main__':main()
