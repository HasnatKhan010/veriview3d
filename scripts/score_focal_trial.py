"""Score camera-prior trials against local reserved references and record model identity."""
import hashlib
import json
from pathlib import Path

import numpy as np
from score_surface_trial import measure, ROOT


def score(folder):
    report = json.loads((folder / 'diagnosis.json').read_text())
    fit = json.loads((folder / 'fit.json').read_text())
    for case, setup in report.items():
        output = folder / case
        metrics = measure(output, output / 'refs', ids=setup['reserved'],
                          methods=('baseline', 'estimated', 'exif', 'carved', 'clean'))
        for name, scores in metrics.items():
            print(case, name, scores['mean'], flush=True)
        hashes = {}
        for variant in ('exif', 'carved', 'clean'):
            asset = (folder / f'{case}_{variant}.splat').read_bytes()
            count = fit[case][variant]['count']
            if len(asset) != 32 * count or not count:
                raise ValueError('Incomplete model')
            geo = np.frombuffer(asset, dtype='<f4').reshape(-1, 8)[:, :6]
            if not np.isfinite(geo).all() or not (geo[:, 3:] > 0).all():
                raise ValueError('Invalid splat geometry')
            hashes[variant] = hashlib.sha256(asset).hexdigest()
        setup.update(fit=fit[case], gpu=fit['gpu'], metrics=metrics, model_sha256=hashes)
    return report


if __name__ == '__main__':
    report = score(ROOT / 'results/focal_trial')
    (ROOT / 'evidence/focal_trial.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
