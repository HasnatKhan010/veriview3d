"""Score reserved images on the local machine, separate from training."""
import json
import cv2
import numpy as np
from score_surface_trial import ROOT, measure


def contrast(predictions, references, rows):
    """Mean interior RGB finite difference relative to reference. Noise also raises it."""
    for row in rows:
        target = cv2.imread(str(references/row['image']), cv2.IMREAD_UNCHANGED)/255.
        pred = cv2.imread(str(predictions/row['image']), cv2.IMREAD_UNCHANGED)/255.
        inside = cv2.erode((target[:, :, 3] > .5).astype('uint8'), np.ones((5, 5), 'uint8')).astype(bool)

        def magnitude(rgb):
            return sum(np.abs(np.diff(rgb, axis=d)[:inside.shape[0]-1, :inside.shape[1]-1])
                       [inside[:-1, :-1]].mean() for d in (0, 1))

        value = magnitude(pred[:, :, :3]+1-pred[:, :, 3:]) / magnitude(target[:, :, :3])
        row['contrast_ratio'] = float(value)
    return float(np.mean([r['contrast_ratio'] for r in rows]))


if __name__ == '__main__':
    directory = ROOT / 'results/detail_trial'
    refs = ROOT / 'results/focal_trial'
    report = json.loads((directory / 'fit.json').read_text())
    setup = json.loads((refs / 'diagnosis.json').read_text())
    for case in ('box', 'flower'):
        methods = list(report[case])
        metrics = measure(directory/case, refs/case/'refs', ids=setup[case]['reserved'], methods=methods)
        for name in methods:
            metrics[name]['mean']['contrast_ratio'] = contrast(
                directory/case/name, refs/case/'refs', metrics[name]['per_view'])
            report[case][name]['metrics'] = metrics[name]
            print(case, name, metrics[name]['mean'])
    (ROOT/'evidence/detail_trial.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
