"""Compare validated development jobs at common resolution; no unseen-view claim."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from veriview3d.capture_initialization import capture_letterbox
from veriview3d.capture_input import load_capture
from veriview3d.evaluation import compare_premultiplied_rgba, json_safe_metrics
from validate_capture_reconstruction import validate


def compare(baseline, candidate, destination):
    baseline, candidate, destination = map(Path, (baseline, candidate, destination))
    reports = []
    for directory in (baseline, candidate):
        validate(directory / 'capture.zip', directory / 'output', directory / 'protocol.json',
                 directory / 'approved-masks.zip')
        reports.append(json.loads((directory / 'output/capture_reconstruction_report.json').read_text()))
    if any(reports[0][key] != reports[1][key] for key in ('inputs', 'input_manifest_sha256', 'approved_masks_manifest_sha256')):
        raise ValueError('Comparison photos or approved mask manifest differ')
    left, right = reports[0]['protocol'].copy(), reports[1]['protocol'].copy()
    left.pop('training_resolution', None); right.pop('training_resolution', None)
    if left != right:
        raise ValueError('Other protocol settings changed; not a resolution comparison')
    arrays = {}
    for filename in ('depth_camera.npz', 'initialization.npz'):
        with np.load(baseline / 'output' / filename, allow_pickle=False) as a, np.load(candidate / 'output' / filename, allow_pickle=False) as b:
            if set(a.files) != set(b.files):
                raise ValueError('Saved array inventory differs')
            arrays[filename] = {key: bool(np.array_equal(a[key], b[key])) for key in a.files}
    controlled = all(equal for values in arrays.values() for equal in values.values())
    resolutions = [report['protocol'].get('training_resolution', 512) for report in reports]
    destination.mkdir(parents=True, exist_ok=True)
    _, photos = load_capture(baseline / 'capture.zip')
    panel = Image.new('RGB', (1536, len(photos) * 550), 'white')
    draw = ImageDraw.Draw(panel)
    metrics = []
    for index, photo in enumerate(photos, 1):
        mask = np.asarray(Image.open(baseline / f'output/photo_{index}_mask.png')) > 127
        rgb, foreground = capture_letterbox(photo, mask)
        target = np.dstack((rgb, foreground.astype(np.uint8) * 255))
        reference = destination / f'input_{index}_reference.png'
        Image.fromarray(target).save(reference)
        composites = [np.where(foreground[..., None], rgb, 255)]
        row = {'input_index': index}
        for name, directory in (('baseline', baseline), ('candidate', candidate)):
            path = directory / f'output/input_{index}_render.png'
            row[name] = compare_premultiplied_rgba(reference, path)
            rgba = np.asarray(Image.open(path), dtype=np.float32) / 255
            # gsplat RGB is premultiplied; do not multiply by alpha a second time.
            composites.append(np.rint(np.clip(rgba[..., :3] + 1 - rgba[..., 3:4], 0, 1) * 255).astype(np.uint8))
        metrics.append(row)
        for column, pixels in enumerate(composites):
            panel.paste(Image.fromarray(pixels), (column * 512, (index - 1) * 550 + 30))
            draw.text((column * 512 + 8, (index - 1) * 550 + 8), f'Input {index}: ' + ('reference', f'baseline {resolutions[0]}', f'candidate {resolutions[1]}')[column], fill='black')
    panel.save(destination / 'common_resolution_comparison.png')
    result = {'scope': 'Training-input fit on development photos, not unseen-view or geometry accuracy',
              'saved_array_identity': arrays, 'camera_and_initialization_exactly_equal': controlled,
              'training_resolutions': resolutions,
              'resolution_only_attribution_supported': controlled and resolutions[0] != resolutions[1], 'views': metrics,
              'visual_quality_status': 'requires actual viewer and panel inspection'}
    (destination / 'comparison.json').write_text(json.dumps(json_safe_metrics(result), indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path); parser.add_argument('candidate', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.candidate, args.destination)
