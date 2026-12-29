"""Local evaluation of the eight frozen reference views per object."""
import hashlib
import json
import numpy as np

from score_surface_trial import ROOT, measure


def score(source, output):
    info = json.loads((output/'fit.json').read_text())
    ba = json.loads((output/'ba.json').read_text())
    setup = json.loads((source/'diagnosis.json').read_text())
    report = {'gpu': info['gpu'], 'matches_sha256': hashlib.sha256((output/'matches.npz').read_bytes()).hexdigest()}
    for name in ('box', 'flower'):
        methods = ('control', 'bundle', 'optimized', 'detail')
        metrics = measure(output/name, source/name/'refs', ids=setup[name]['reserved'], methods=methods)
        for method in methods:
            print(name, method, metrics[method]['mean'], flush=True)
            if method == 'control':
                continue
            payload = (output/(name+'_'+method+'.splat')).read_bytes()
            if len(payload) != 32 * info[name][method]['points'] or not payload:
                raise ValueError('Incomplete model')
            geo = np.frombuffer(payload, dtype='<f4').reshape(-1, 8)[:, :6]
            if not np.isfinite(geo).all() or np.any(geo[:, 3:] <= 0):
                raise ValueError('Invalid model geometry')
            info[name][method]['sha256'] = hashlib.sha256(payload).hexdigest()
        report[name] = dict(solver=ba[name], fit=info[name], metrics=metrics)
    return report


if __name__ == '__main__':
    result = score(ROOT/'results/focal_trial', ROOT/'results/bundle')
    (ROOT/'evidence/bundle_trial.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
