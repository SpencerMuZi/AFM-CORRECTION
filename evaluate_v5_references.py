"""Score the two frozen references once, separately from the multi-seed runs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from afm_exp.dataset import read_manifest

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    args=parser.parse_args()
    setup=ROOT/'reports/drift_v5_setup'
    spec=json.loads((setup/'preparation.json').read_text())
    families=json.loads((ROOT/'data/generation_config.json').read_text())['train_families']
    splits=('test_id','test_drift_ood','test_zero')
    sources=[ROOT/'evaluate.py',ROOT/'DriftNet/scripts/model.py',*sorted((ROOT/'afm_exp').glob('*.py')),
             *[ROOT/f'data/manifests/{s}.jsonl' for s in splits],
             *[ROOT/'data'/r['npz'] for s in splits for r in read_manifest(ROOT/'data',s) if r['family'] in families]]
    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    for name,ref in spec['references'].items():
        checkpoint=ROOT/ref['checkpoint']
        signature={'source_sha256':source_hashes,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   'device':args.device,'families':families,'splits':list(splits)}
        output=setup/name/'evaluation';stamp=output/'reference_signature.json'
        if (output/'all_metrics.json').exists() and stamp.exists():
            if json.loads(stamp.read_text())!=signature:raise ValueError(f'Reference inputs changed: {output}; preserve old output and use a fresh setup')
            print(f'Frozen reference already complete: {name}',flush=True);continue
        if output.exists() and any(output.iterdir()):
            output.rename(output.with_name(f'evaluation_interrupted_{time.time_ns()}'))
        command=[sys.executable,str(ROOT/'evaluate.py'),'--checkpoint',str(checkpoint),'--output',str(output),
                 '--device',args.device,'--batch-size','8','--preview-per-family','0','--splits',*splits,'--families',*families]
        subprocess.run(command,check=True)
        stamp.write_text(json.dumps(signature,indent=2)+'\n')


if __name__=='__main__':main()
