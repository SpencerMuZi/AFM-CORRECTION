"""Summarize seed variation and paired comparisons; never choose checkpoints by tests."""
import argparse
import csv
import json
from pathlib import Path
import statistics
from summarize_drift_v4 import summarize as summarize_runs
from prepare_drift_v5 import VARIANTS,SEEDS

ROOT=Path(__file__).resolve().parent
SPLITS=('test_id','test_drift_ood','test_zero')


def write(path,rows):
    if not rows:return
    with path.open('w',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)


def compact(report):
    samples=report['samples']
    return {'mae':report['macro_dx_mae_px'],'rmse':statistics.mean(r['image_rmse_nm'] for r in samples),
            'harmed':sum(r['image_rmse_nm']>r['no_correction_image_rmse_nm']+1e-6 for r in samples)}


def summarize(root,seeds):
    root.mkdir(exist_ok=True,parents=True)
    summarize_runs(root)
    runs={};individual=[];status=[]
    for name in VARIANTS:
        for seed in seeds:
            path=root/f'{name}_seed{seed}'
            result=path/'evaluation/all_metrics.json'
            if not result.exists():continue
            raw=json.loads(result.read_text())
            if set(raw['splits'])!=set(SPLITS):raise ValueError('Unexpected test scope')
            runs[name,seed]={s:compact(raw['splits'][s]) for s in SPLITS}
            status.append({'variant':name,'seed':seed,'guard_feasible':raw.get('guard_feasible',False),
                           'checkpoint_step':raw['step']})
            for s in SPLITS:individual.append({'variant':name,'seed':seed,'split':s,**runs[name,seed][s]})
    rows=[]
    for name in VARIANTS:
        for s in SPLITS:
            selected=[runs[name,seed][s] for seed in seeds if (name,seed) in runs]
            if not selected:continue
            row={'variant':name,'split':s,'completed_seeds':len(selected),'expected_seeds':len(seeds)}
            for metric in ('mae','rmse','harmed'):
                values=[r[metric] for r in selected]
                row[metric+'_mean']=statistics.mean(values)
                row[metric+'_sample_sd']=statistics.stdev(values) if len(values)>1 else ''
            rows.append(row)
    comparisons=[]
    for name in VARIANTS:
        for baseline in ('driftnet_matched','gated_control'):
            if name==baseline:continue
            paired=[seed for seed in seeds if (name,seed) in runs and (baseline,seed) in runs]
            if not paired:continue
            row={'variant':name,'baseline':baseline,'paired_seeds':len(paired),'complete':len(paired)==len(seeds)}
            for s in SPLITS:
                for metric in ('mae','rmse'):
                    before=statistics.mean(runs[baseline,k][s][metric] for k in paired)
                    after=statistics.mean(runs[name,k][s][metric] for k in paired)
                    deltas=[runs[name,k][s][metric]-runs[baseline,k][s][metric] for k in paired]
                    row[f'{s}_{metric}_reduction_pct']=100*(1-after/before)
                    row[f'{s}_{metric}_paired_delta_mean']=statistics.mean(deltas)
                    row[f'{s}_{metric}_paired_delta_sd']=statistics.stdev(deltas) if len(deltas)>1 else ''
            row['both_id_ood_mae_improved_seeds']=sum(all(runs[name,k][s]['mae']<runs[baseline,k][s]['mae'] for s in SPLITS[:2]) for k in paired)
            row['feasible_seeds']=sum(r['variant']==name and r['seed'] in paired and r['guard_feasible'] for r in status)
            row['meets_joint_target']=(row['complete'] and row['both_id_ood_mae_improved_seeds']==len(seeds)
                and row['feasible_seeds']==len(seeds)
                and all(row[f'{s}_mae_reduction_pct']>=5 for s in SPLITS[:2])
                and all(row[f'{s}_rmse_reduction_pct']>=0 for s in SPLITS)
                and row['test_zero_mae_reduction_pct']>=0)
            comparisons.append(row)
    refs=[]
    for path in sorted((ROOT/'reports/drift_v5_setup').glob('*/evaluation/all_metrics.json')):
        report=json.loads(path.read_text())
        for s in SPLITS:refs.append({'reference':path.parent.parent.name,'split':s,**compact(report['splits'][s])})
    for filename,values in [('v5_seed_metrics.csv',individual),('v5_mean_std.csv',rows),
                            ('v5_paired_comparisons.csv',comparisons),('v5_checkpoint_status.csv',status),('v5_frozen_references.csv',refs)]:
        write(root/filename,values)
    summary={'expected_variants':list(VARIANTS),'expected_seeds':list(seeds),'completed_runs':len(runs),
             'expected_runs':len(VARIANTS)*len(seeds),'selection':'Validation only; tests used for reporting target attainment, never checkpoint selection',
             'seed_statistics':'Sample SD across training seeds; frozen references are not replicated as independent seeds',
             'mean_std':rows,'comparisons':comparisons,'checkpoint_status':status,'frozen_references':refs}
    (root/'v5_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'runs/drift_v5')
    parser.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    args=parser.parse_args()
    if not args.root.is_dir():parser.error('Run directory does not exist yet')
    report=summarize(args.root,args.seeds)
    print(f'Completed {report["completed_runs"]}/{report["expected_runs"]} runs')
    for r in report['comparisons']:
        if r['baseline']=='gated_control':print(json.dumps(r,ensure_ascii=False))
