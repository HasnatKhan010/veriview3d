"""End-to-end refinement of one capture prepacked by prepare_refinement.py."""
from pathlib import Path
import json
import numpy as np
from bundle import adjust, select_pairs
from bundle_trial import reconstruct
from match_views import load_model, match


def refine(package, destination):
    with np.load(package, allow_pickle=False) as data:
        views, ks, raw = data['views'], data['prior'], data['depth']
        if len(views) not in (4, 5) or raw.shape != (len(views), 512, 512):
            raise ValueError('Expected a four- or five-photo refinement package')
        matches = match(load_model(), data['rgb'], data['masks'])
        pairs = select_pairs(matches, views, ks, raw)
        cameras, anchors, info = adjust(views, ks, pairs)
        print(info, flush=True)
        destination.mkdir(exist_ok=False)
        for method, records, support in reconstruct(data, raw, cameras, anchors, ['control','optimized','compact']):
            records.tofile(destination / (method+'.splat'))
            info[method] = dict(points=len(records), support=support)
        (destination/'summary.json').write_text(json.dumps(info, indent=2))
        print(info, flush=True)


if __name__ == '__main__':
    refine(Path('refine.npz'), Path('matched_capture'))
