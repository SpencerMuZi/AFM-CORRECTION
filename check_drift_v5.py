"""Isolated preflights and tiny fixture training; never start formal training."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from afm_exp.factory import build_model
from afm_exp.synthesis import make_surface,make_sample
from prepare_drift_probes import prepare
from prepare_drift_v5 import VARIANTS

ROOT=Path(__file__).resolve().parent


def fixture(root):
    data=root/'fixture_data';data.mkdir();(data/'manifests').mkdir()
    gen=json.loads((ROOT/'data/generation_config.json').read_text())
    gen.update(rows=80,cols=128,drift_max_px=12,train_families=['periodic_grating','fractal'],heldout_families=[])
    (data/'generation_config.json').write_text(json.dumps(gen,indent=2))
    for n,split in enumerate(('train','val','test_id','test_drift_ood','test_zero')):
        records=[]
        for k,family in enumerate(gen['train_families']):
            clean,_=make_surface(family,gen,7000+100*n+k)
            arrays,info=make_sample(clean,gen,9000+100*n+k,mode='ood' if split=='test_drift_ood' else 'id',force_zero=split=='test_zero')
            name=f'{split}_{family}';np.savez_compressed(data/f'{name}.npz',**arrays)
            records.append({'id':name,'family':family,'surface_id':name,'npz':f'{name}.npz','drift_kind':info['drift_kind']})
        (data/'manifests'/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    probes=root/'fixture_probes';prepare(data,probes)
    return data,probes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--skip-fixture-training',action='store_true')
    args=parser.parse_args()
    output=(args.output or ROOT/'reports/drift_v5_checks'/datetime.now().strftime('%Y%m%d_%H%M%S')).resolve()
    output.mkdir(parents=True,exist_ok=False)
    profiles=[];started=time.monotonic();torch.set_num_threads(2)
    env={**os.environ,'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1'}
    def run(command,log):
        with log.open('w') as fh:
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=fh,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'Check failed; inspect {log}')
    for name in VARIANTS:
        cfg=ROOT/f'configs/drift_v5/{name}.json'
        command=[sys.executable,str(ROOT/'train.py'),'--config',str(cfg),'--device',args.device,
                 '--preflight','--output',str(output/name)]
        run(command,output/f'{name}_preflight.log')
        report=json.loads((output/name/'preflight.json').read_text());profiles.append({'variant':name,**report})
        print(f'{args.device} forward/backward passed: {name} ({report["parameter_count"]:,} parameters)',flush=True)
    fixtures=[]
    if not args.skip_fixture_training:
        data,probes=fixture(output)
        for name in ('driftnet_matched','gated_joint','gated_attention','gated_dualscale'):
            cfg=json.loads((ROOT/f'configs/drift_v5/{name}.json').read_text())
            cfg.update(steps=4,batch_size=2,workers=0,device=args.device,eval_every=2,log_every=1)
            cfg['selection'].pop('anchor');cfg['selection']['drift_probe']['root']=str(probes)
            config=output/f'{name}_fixture_config.json';config.write_text(json.dumps(cfg,indent=2))
            directory=output/'fixture_runs'/f'{name}_seed{cfg["seed"]}'
            run([sys.executable,str(ROOT/'train.py'),'--data',str(data),'--config',str(config),
                 '--output',str(directory),'--progress','never'],output/f'{name}_fixture_train.log')
            ck=torch.load(directory/'last.pt',map_location='cpu',weights_only=False)
            if ck['step']!=4 or not all(bool(torch.isfinite(v).all()) for v in ck['model'].values()):raise ValueError('Invalid fixture checkpoint')
            if not (directory/'best_unconstrained.pt').exists():raise ValueError('Missing diagnostic checkpoint')
            run([sys.executable,str(ROOT/'evaluate.py'),'--data',str(data),'--checkpoint',str(directory/'best.pt'),
                 '--output',str(directory/'evaluation'),'--device',args.device,'--batch-size','2','--preview-per-family','0',
                 '--splits','test_id','test_drift_ood','test_zero'],output/f'{name}_fixture_evaluate.log')
            metrics=json.loads((directory/'evaluation/all_metrics.json').read_text())
            if any(len(v['samples'])!=2 for v in metrics['splits'].values()):raise ValueError('Incomplete fixture evaluation')
            fixtures.append({'variant':name,'loop_steps':4,'effective_updates':ck['scheduler']['last_epoch'],
                             'checkpoint_roundtrip_and_evaluation':True})
            print(f'Fixture train/evaluate passed: {name}',flush=True)
        run([sys.executable,str(ROOT/'summarize_drift_v5.py'),'--root',str(output/'fixture_runs')],output/'fixture_summary.log')
    report={'passed':True,'device':args.device,'preflights':profiles,'fixture_training':fixtures,
            'wall_s':time.monotonic()-started,'formal_training_started':False,
            'purpose':'Preflights have zero optimizer updates; fixture tests update only isolated diagnostic weights on tiny independent data. This is not a six-way GPU load test.'}
    (output/'readiness.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Checks passed: {output}',flush=True)


if __name__=='__main__':main()
