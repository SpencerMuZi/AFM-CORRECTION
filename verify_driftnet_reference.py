"""Reproduce the six original DriftNet demo errors to verify weight adaptation.

This is a compatibility check, not a statistical benchmark. Uses the supplied
demo's exact drift function without importing its optional plotting stack.
"""
import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    torch.set_num_threads(2)
    model_code = module(ROOT/'DriftNet/scripts/model.py', 'reference_model')
    synth = module(ROOT/'DriftNet/scripts/synthesis.py', 'reference_synthesis')
    tree = ast.parse((ROOT/'DriftNet/demo.py').read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'demo_drift')
    namespace = {'np': np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'DriftNet/demo.py', 'exec'), namespace)
    ck = torch.load(ROOT/'DriftNet/out/driftnet_x.pt', map_location='cpu', weights_only=False)
    net = model_code.DriftNet(**ck.get('cfg', {})).eval()
    net.load_state_dict(ck['model'], strict=True)
    generators = {
        'grating': lambda r,c,g: synth.grating(r,c,g,False),
        'aperiodic': lambda r,c,g: synth.grating(r,c,g,True),
        'isolated': synth.isolated, 'holes': synth.holes,
        'steps': synth.steps, 'fractal': synth.fractal,
    }
    expected = dict(zip(generators, (.63, .54, .19, .70, .16, .61)))
    rng = np.random.default_rng(0)
    rows = []
    with torch.inference_mode():
        for name, generator in generators.items():
            clean = generator(180, 512, rng)
            clean -= clean.mean(1, keepdims=True)
            dx = namespace['demo_drift'](180, rng)
            raw = synth.add_artifacts(clean, dx, rng)
            pred = net(model_code.prep(torch.tensor(raw).float()[None]))[0][-1][0].numpy()
            error = float(np.abs(pred-dx).mean())
            rows.append({'family': name, 'dx_mae_px': error,
                         'readme_rounded_expected_px': expected[name],
                         'matches_readme_within_0_015px': abs(error-expected[name]) < .015})
            print(rows[-1], flush=True)
    result = {'purpose': 'original seed-0 demo compatibility check only; not a statistical comparison',
              'rows': rows, 'all_passed': all(r['matches_readme_within_0_015px'] for r in rows)}
    output = ROOT/'reports/gated_hybrid_vs_driftnet_20261107/driftnet_reference_check.json'
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(result, indent=2)+'\n')
    if not result['all_passed']:
        raise AssertionError('Supplied weights/code did not reproduce the README demo')


if __name__ == '__main__':
    main()
