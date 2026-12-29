"""Score the same eight reserved box cameras locally, without uploading reference pixels."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from veriview3d.evaluation import evaluate_premultiplied_directory


def measure(directory, references, *, ids=None, methods=('baseline', 'surface', 'resampled', 'split', 'regularized')):
    if ids is None:
        ids = json.loads((ROOT / 'benchmarks/photo_only_reserved_v1.json').read_text())['heldout_ids']
    if len(ids) != 8 or len(set(ids)) != 8:
        raise ValueError('Expected eight distinct reserved views')
    names = {f'r_{i:03}.png' for i in ids}
    if {p.name for p in references.glob('*.png')} != names:
        raise ValueError('Expected exactly the eight reserved reference views')
    results = {}
    rows = []
    for method in methods:
        if {p.name for p in (directory / method).glob('*.png')} != names:
            raise ValueError(f'Unexpected view set for {method}')
        results[method] = evaluate_premultiplied_directory(references, directory / method)
    for n, name in enumerate(sorted(names)):
        ref = np.asarray(Image.open(references / name), dtype=np.float32) / 255
        mask = ref[:, :, 3] > .5
        inner = cv2.erode(mask.astype('uint8'), np.ones((5, 5), np.uint8)).astype(bool)
        if not inner.any():
            raise ValueError('Empty interior')
        target = ref[:, :, :3] * ref[:, :, 3:] + 1 - ref[:, :, 3:]
        images = [target]
        for method in methods:
            rgba = np.asarray(Image.open(directory / method / name), dtype=np.float32) / 255
            pred = (rgba[:, :, :3] + 1 - rgba[:, :, 3:]).clip(0, 1)
            images.append(pred)
            score = np.mean([np.abs(np.diff(pred - target, axis=d)[:511, :511])[inner[:511, :511]].mean()
                             for d in (0, 1)])
            results[method]['per_view'][n]['gradient_mae'] = float(score)
        y, x = np.where(mask)
        a, b = max(0, x.min() - 20), max(0, y.min() - 20)
        row = np.hstack([im[b:y.max()+21, a:x.max()+21] for im in images])
        rows.append(Image.fromarray(np.rint(row * 255).astype('uint8')))
    for metrics in results.values():
        metrics['mean']['gradient_mae'] = float(np.mean([v['gradient_mae'] for v in metrics['per_view']]))
    sheet = Image.new('RGB', (max(r.width for r in rows), sum(r.height for r in rows)), 'white')
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height
    sheet.save(directory / 'reserved.png')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--references', type=Path,
                        default=ROOT / 'results/navi_third/photo_only_reserved_evaluation_v1/references')
    args = parser.parse_args()
    result = measure(args.directory, args.references)
    (args.directory / 'reserved.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print({method: scores['mean'] for method, scores in result.items()})
