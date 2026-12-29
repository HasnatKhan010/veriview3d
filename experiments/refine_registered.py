"""Opt-in alternative after packing a capture with prepare_refinement.py."""
import json
from pathlib import Path

import numpy as np
from band_trial import adjust as adjust_colors, bands
from bundle_trial import reconstruct
from registration import register


def export(data, raw, cameras, anchors, destination):
    registered, trace = register(cameras, data['prior'], raw, data['masks'], data['rgb'])
    destination.mkdir(exist_ok=False, parents=True)
    for _, records, support in reconstruct(data, raw, registered, anchors, ['optimized']):
        records.tofile(destination/'registered.splat')
        adjust_colors(records, bands(records), .28)
        records.tofile(destination/'registered_detail.splat')
        trace.update(points=len(records), supported=support)
    (destination/'registration.json').write_text(json.dumps(trace, indent=2, allow_nan=False))
    return trace


if __name__ == '__main__':
    from bundle import adjust, select_pairs
    from match_views import load_model, match

    with np.load('refine.npz', allow_pickle=False) as package:
        views, ks, raw = package['views'], package['prior'], package['depth']
        if len(views) not in (4, 5) or raw.shape != (len(views), 512, 512):
            raise ValueError('Expected four or five views')
        matches = match(load_model(), package['rgb'], package['masks'])
        cameras, anchors, solver = adjust(views, ks, select_pairs(matches, views, ks, raw))
        print(solver, flush=True)
        print(export(package, raw, cameras, anchors, Path('registered_capture')), flush=True)
