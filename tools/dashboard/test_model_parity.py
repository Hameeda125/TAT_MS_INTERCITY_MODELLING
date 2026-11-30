"""Compare browser predictions against the original PyTorch checkpoints."""
import json
import subprocess
from pathlib import Path
import numpy as np
import torch
from export_models import find_state_dict

ROOT = Path(__file__).resolve().parents[2]
models = json.loads((ROOT / 'build/dl_models.json').read_text())['scopes']
cases = []
expected = []
for scope, model in models.items():
    for shift in [-1.0, 0.0, 0.5, 1.0]:
        values = np.array(model['x']['mean']) + shift * np.array(model['x']['scale'])
        cases.append({'scope': scope, 'inputs': dict(zip(model['inputs'], values.tolist()))})
        predictions = []
        for path in sorted((ROOT / f'models/{scope}/DL/Full_Model/Selected_Final').glob('Full_DNN_seed_*.pt')):
            state = find_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            layers = sorted([key for key in state if key.endswith('.weight')], key=lambda k: int(k.split('.')[1]))
            value = torch.tensor((values - model['x']['mean']) / model['x']['scale'], dtype=torch.float32)
            for index, key in enumerate(layers):
                value = torch.nn.functional.linear(value, state[key], state[key.replace('.weight','.bias')])
                if index < len(layers)-1:
                    value = torch.relu(value)
            predictions.append(value.numpy())
        raw = np.mean(predictions, axis=0) * model['y']['scale'] + model['y']['mean']
        expected.append(np.maximum(0, raw))

script = """
const fs=require('fs');
global.TAT_BUNDLE={primary_method:'FULL_DL',dl:JSON.parse(fs.readFileSync('build/dl_models.json'))};
const T=require('./dashboard/tat_estimator.js');
const cases=JSON.parse(fs.readFileSync(0,'utf8'));
console.log(JSON.stringify(cases.map(c=>T.predictModelInputs(c.scope,c.inputs))));
"""
result = subprocess.check_output(['node', '-e', script], input=json.dumps(cases), text=True, cwd=ROOT)
actual = json.loads(result)
error = 0
for case, want, got in zip(cases, expected, actual):
    values = [got[name] for name in models[case['scope']]['targets']]
    np.testing.assert_allclose(values, want, rtol=1e-5, atol=1e-3)
    error = max(error, float(np.max(np.abs(np.array(values)-want))))
print(f'PASS: {len(cases)} inputs across all scopes, 15 outputs each; maximum PyTorch/browser difference {error:.7f}')
