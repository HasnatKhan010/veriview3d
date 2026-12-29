"""Solve capture-only bundles for the archived LoFTR match tables."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from veriview3d.bundle import adjust, select_pairs


def solve(source, output):
    arrays, report = {}, {}
    with np.load(output/'matches.npz') as tables, np.load(source/'depths.npz') as depths:
        for name in ('box', 'flower'):
            with np.load(source/(name+'.npz')) as capture:
                views, ks = capture['views'], capture['prior']
                pairs = select_pairs(tables[name], views, ks, depths[name])
                cameras, anchors, info = adjust(views, ks, pairs)
                arrays[name+'_views'] = cameras
                arrays[name+'_anchors'] = anchors
                report[name] = info
    np.savez(output/'bundle.npz', **arrays)
    (output/'ba.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    solve(ROOT/'results/focal_trial', ROOT/'results/bundle')
