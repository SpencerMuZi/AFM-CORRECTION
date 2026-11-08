"""Prepare immutable v5 references/guards; no training and no test-data access."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from afm_exp.factory import build_model
from prepare_drift_probes import prepare,verify_probe

ROOT=Path(__file__).resolve().parent
VARIANTS=('driftnet_matched','gated_control','gated_fixed10','gated_dynamic',
          'gated_overlap','gated_context','gated_attention','gated_dualscale',
          'gated_dynamic_context','gated_dynamic_overlap','gated_identity','gated_joint')
SEEDS=(20261104,20261105,20261106)
EXPECTED={'DriftNet/out/driftnet_x.pt':'86221a278b8fb23cd4d3c478258aedb7f461e81c1d2e22c87edb25ed1d69ab6c',
          'runs/drift_v4/gated_hybrid_seed20261104/best.pt':'1713515e2eb5ae2bb3df3afd0016ecbebc769012762a4c786e5c52d9d9e2d6c5'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def anchor():
    ck_path=ROOT/'runs/drift_v4/gated_hybrid_seed20261104/best.pt'
    for path,digest in EXPECTED.items():
        if sha(ROOT/path)!=digest:raise ValueError(f'The frozen reference changed: {path}')
    ck=torch.load(ck_path,map_location='cpu',weights_only=False)
    report_path=ck_path.parent/f'validation_step_{ck["step"]:06d}.json'
    report=json.loads(report_path.read_text())
    if report['selection_score']!=ck['best_selection_score']:raise ValueError('Anchor selection metadata differs')
    _,probe_fp=verify_probe(ROOT/'data/drift_validation_v4',ROOT/'data')
    from train import experiment_fingerprint
    fingerprint=hashlib.sha256((experiment_fingerprint(ROOT/'data',ck['generation'])+probe_fp).encode()).hexdigest()
    if fingerprint!=ck['data_fingerprint']:raise ValueError('Anchor source data/probe differs')
    values={'id_mae_max':report['macro_dx_mae_px'],
            'id_rmse_max':sum(r['image_rmse_nm'] for r in report['samples'])/len(report['samples']),
            'probe_mae_max':report['drift_probe']['macro_dx_mae_px'],
            'probe_rmse_max':sum(r['image_rmse_nm'] for r in report['drift_probe']['samples'])/len(report['drift_probe']['samples']),
            'identity_mae_max':report['identity_macro_dx_mae_px']}
    files=[ck_path,report_path,ROOT/'data/manifests/val.jsonl',ROOT/'data/generation_config.json',ROOT/'afm_exp/model.py']
    metadata={'description':'Frozen v4 gated_hybrid val-only anchor; 0.5% numerical tolerance, not a test threshold',
              'relative_tolerance':.005,'original_values':values,
              'files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}}
    return {k:v*1.005 for k,v in values.items()},metadata


def configurations():
    guards,metadata=anchor()
    base=json.loads((ROOT/'configs/drift_v4/gated_hybrid.json').read_text())
    base['selection'].update(guards=guards,anchor=metadata)
    edits={
        'driftnet_matched':{'architecture':'driftnet'},
        'gated_control':{},
        'gated_fixed10':{'architecture':'gated_v5','gate_mode':'fixed'},
        'gated_dynamic':{'architecture':'gated_v5','gate_mode':'dynamic'},
        'gated_overlap':{'architecture':'gated_v5','correlation_normalization':'overlap'},
        'gated_context':{'architecture':'gated_v5','row_context':True},
        'gated_attention':{'architecture':'gated_v5','attention_head':True},
        'gated_dualscale':{'architecture':'gated_v5','cost_scales':[1,2]},
        'gated_dynamic_context':{'architecture':'gated_v5','gate_mode':'dynamic','row_context':True},
        'gated_dynamic_overlap':{'architecture':'gated_v5','gate_mode':'dynamic','correlation_normalization':'overlap'},
        'gated_identity':{},
        'gated_joint':{'architecture':'gated_v5','gate_mode':'dynamic','row_context':True,'correlation_normalization':'overlap'},
    }
    result={}
    for name in VARIANTS:
        cfg=json.loads(json.dumps(base))
        cfg['model']=edits[name] if name=='driftnet_matched' else {**cfg['model'],**edits[name]}
        if name in ('gated_identity','gated_joint'):
            cfg['regularization']={'identity':.1,'every':4}
        result[name]=cfg
    return result


def export_reference(output,name,source,generation,model_config,prefix=''):
    path=output/'frozen_checkpoints'/f'{name}.pt'
    ck=torch.load(source,map_location='cpu',weights_only=False)
    state={prefix+k:v for k,v in ck['model'].items()}
    model=build_model(model_config);model.load_state_dict(state,strict=True)
    metadata={'source_checkpoint':str(source.relative_to(ROOT)),'source_sha256':sha(source)}
    if path.exists():
        old=torch.load(path,map_location='cpu',weights_only=False)
        if old.get('reference')!=metadata or old['model_config']!=model_config or old['generation']!=generation:
            raise ValueError(f'Existing reference differs: {path}')
        for k,v in state.items():torch.testing.assert_close(old['model'][k],v,rtol=0,atol=0)
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        torch.save({'schema_version':1,'model':state,'model_config':model_config,
                    'generation':generation,'step':ck['step'],'reference':metadata},path)
    return {'checkpoint':str(path.relative_to(ROOT)),**metadata}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--create-configs',action='store_true',help='Create new configs; refuse to overwrite differing files')
    args=parser.parse_args()
    prepare(ROOT/'data',ROOT/'data/drift_validation_v4')
    cfgs=configurations();directory=ROOT/'configs/drift_v5'
    if args.create_configs:directory.mkdir(exist_ok=True,parents=True)
    for name,cfg in cfgs.items():
        path=directory/f'{name}.json'
        if path.exists():
            if json.loads(path.read_text())!=cfg:raise ValueError(f'Config differs from fixed v5 design: {path}')
        elif args.create_configs:path.write_text(json.dumps(cfg,indent=2)+'\n')
        else:raise FileNotFoundError(f'Missing {path}; run --create-configs when setting up this design')
    generation=json.loads((ROOT/'data/generation_config.json').read_text())
    output=ROOT/'reports/drift_v5_setup';output.mkdir(exist_ok=True,parents=True)
    refs={}
    refs['driftnet_frozen']=export_reference(output,'driftnet_frozen',ROOT/'DriftNet/out/driftnet_x.pt',generation,{'architecture':'driftnet'},'native.')
    source=ROOT/'runs/drift_v4/gated_hybrid_seed20261104/best.pt'
    ck=torch.load(source,map_location='cpu',weights_only=False)
    refs['gated_v4_frozen']=export_reference(output,'gated_v4_frozen',source,generation,ck['model_config'])
    report={'variants':list(VARIANTS),'seeds':list(SEEDS),'training_runs':len(VARIANTS)*len(SEEDS),
            'gpus':[0,1],'jobs_per_gpu':3,'references':refs,'selection':cfgs['gated_control']['selection'],
            'operation':'Preparation only; no optimizer updates or test-data access'}
    (output/'preparation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
