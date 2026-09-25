"""Controlled replacement of input masks; cameras and evaluation stay frozen."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate_navi_hull import carve, project


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--box-prompts', action='store_true')
    args = parser.parse_args()
    spec = json.loads((ROOT / 'benchmarks/navi_predicted_mask_hull_v1.json').read_text())
    prediction_root = ROOT / ('results/navi_foreground_box/gpu_v1' if args.box_prompts else 'results/navi_foreground/gpu_v1')
    run = json.loads((prediction_root / 'foreground_report.json').read_text())
    if run['status'] != 'ok' or run['reference_masks_used'] or run['heldout_images_used']:
        raise ValueError('Segmentation job failed or used reference data')
    # The foreground scorer checks source/prompt/model provenance before this job.
    segmentation = json.loads((ROOT / ('results/navi_foreground_box/evaluation.json' if args.box_prompts else 'results/navi_foreground/evaluation.json')).read_text())
    if segmentation['gpu_report_sha256'] != hashlib.sha256((prediction_root / 'foreground_report.json').read_bytes()).hexdigest():
        raise ValueError('Mask report changed after segmentation scoring')
    predictions = {(row['scene'], row['frame_id']): row for row in run['frames']}
    axis = np.linspace(*spec['grid_bounds_each_axis'], spec['grid_resolution'], dtype=np.float32)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1).reshape(-1, 3)
    if segmentation.get('prompt_mode', 'center') != ('box' if args.box_prompts else 'center'):
        raise ValueError('Scored prompt mode differs')
    output = ROOT / ('results/navi_foreground_box/hull_v1' if args.box_prompts else 'results/navi_foreground/hull_v1')
    output.mkdir(parents=True, exist_ok=True)
    report = {'protocol': 'benchmarks/navi_predicted_mask_hull_v1.json',
              'prompt_mode': 'box' if args.box_prompts else 'center', 'scenes': {}, 'scope': spec['scope']}
    size = spec['prepared_size']
    for scene, config in spec['scenes'].items():
        prepared = ROOT / config['prepared_directory']
        manifest = json.loads((prepared / 'manifest.json').read_text())
        if manifest['input_ids'] != config['input_ids'] or manifest['heldout_ids'] != config['heldout_ids']:
            raise ValueError('Prepared split differs')
        by_id = {row['frame_id']: row for row in manifest['frames']}

        def camera(frame):
            row = by_id[frame]
            view = np.asarray(row['world_to_camera_opencv'], dtype=np.float64).copy()
            view[:3, 3] /= spec['camera_translation_divisor']
            return view, np.asarray(row['intrinsic_px'], dtype=np.float64)

        def reference_mask(frame):
            with Image.open(prepared / 'mask' / f'{frame:03}.png') as image:
                if image.size != (size, size):
                    raise ValueError('Prepared mask dimensions differ')
                return np.asarray(image) > 127

        variants = {}
        predicted_key = 'sam2_box_masks' if args.box_prompts else 'sam2_center_masks'
        for variant in ('annotated_masks', predicted_key):
            inputs = []
            for frame in config['input_ids']:
                if variant == 'annotated_masks':
                    mask = reference_mask(frame)
                else:
                    prediction = predictions[scene, frame]
                    path = prediction_root / prediction['mask_file']
                    if hashlib.sha256(path.read_bytes()).hexdigest() != prediction['mask_sha256']:
                        raise ValueError('Predicted mask changed')
                    left, top, side = by_id[frame]['crop_left_top_side']
                    with Image.open(path) as image:
                        mask_image = image.resize(tuple(prediction['original_size']), Image.Resampling.NEAREST)
                        mask = np.asarray(mask_image.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.NEAREST)) > 127
                view, intrinsic = camera(frame)
                inputs.append((view, intrinsic, mask))
            hull = carve(grid, inputs, None)
            rows = []
            for frame in config['heldout_ids']:
                view, intrinsic = camera(frame)
                x, y, valid = project(hull, view, intrinsic, size)
                rendered = np.zeros((size, size), dtype=np.uint8)
                rendered[y[valid], x[valid]] = 255
                rendered = cv2.dilate(rendered, np.ones((5, 5), dtype=np.uint8)) > 0
                reference = reference_mask(frame)
                union = int(np.count_nonzero(reference | rendered))
                iou = np.count_nonzero(reference & rendered) / union if union else 1.0
                rows.append({'frame_id': frame, 'silhouette_iou': round(float(iou), 5)})
            variants[variant] = {'surviving_voxels': len(hull), 'empty_hull': not len(hull),
                                 'mean_iou': round(float(np.mean([row['silhouette_iou'] for row in rows])), 5), 'per_view': rows}
        if abs(variants['annotated_masks']['mean_iou'] - config['control_mean_iou']) > 1e-5:
            raise ValueError(f'Annotated control did not reproduce: {scene}')
        variants['predicted_minus_annotated_mean_iou'] = round(variants[predicted_key]['mean_iou'] - variants['annotated_masks']['mean_iou'], 5)
        report['scenes'][scene] = variants
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
