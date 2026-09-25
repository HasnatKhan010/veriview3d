"""Score every frozen center-prompt mask locally; never tune or select by GT."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GPU = ROOT / 'results/navi_foreground/gpu_v1'
OUTPUT = ROOT / 'results/navi_foreground'


def main() -> None:
    spec = json.loads((ROOT / 'benchmarks/navi_foreground_v1.json').read_text())
    run = json.loads((GPU / 'foreground_report.json').read_text())
    manifest = json.loads((ROOT / 'data/navi_foreground_upload/foreground_manifest.json').read_text())
    if (run['status'] != 'ok' or run['sam2_source_commit'] != spec['sam2_source_commit'] or
            run['checkpoint_url'] != spec['checkpoint_url'] or run['model_config'] != spec['model_config'] or
            run['precision'] != 'float32' or run['seed'] != spec['seed'] or
            any(run[key] is not False for key in ('reference_masks_used', 'cameras_used', 'heldout_images_used'))):
        raise ValueError('GPU run differs from frozen foreground protocol')
    expected = [(scene, frame) for scene, config in spec['scenes'].items() for frame in config['input_ids']]
    if [(row['scene'], row['frame_id']) for row in run['frames']] != expected:
        raise ValueError('Missing, duplicate or reordered inference frame')
    rows = []
    for actual, packaged in zip(run['frames'], manifest['frames'], strict=True):
        if any(actual[key] != value for key, value in packaged.items()):
            raise ValueError('GPU image metadata differs from local package')
        scene, frame = actual['scene'], actual['frame_id']
        width, height = actual['size']
        if (actual['positive_point_xy'] != [(width - 1) / 2, (height - 1) / 2] or
                actual['chosen_candidate'] != int(np.argmax(actual['candidate_scores'])) or
                actual['predicted_iou_score'] != actual['candidate_scores'][actual['chosen_candidate']]):
            raise ValueError('Frozen prompt or mask selection differs')
        image_path = ROOT / 'data/navi_foreground_upload' / actual['file']
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != actual['sha256']:
            raise ValueError('Packaged image checksum differs')
        source = ROOT / spec['scenes'][scene]['directory']
        if hashlib.sha256((source / 'images' / f'{frame:03}.jpg').read_bytes()).hexdigest() != actual['source_sha256']:
            raise ValueError('Original photo checksum differs')
        mask_path = GPU / actual['mask_file']
        if hashlib.sha256(mask_path.read_bytes()).hexdigest() != actual['mask_sha256']:
            raise ValueError('Prediction checksum differs')
        with Image.open(mask_path) as image:
            if image.mode != 'L' or image.size != (width, height):
                raise ValueError('Invalid prediction mask mode/size')
            prediction = np.asarray(image) > 127
        reference_path = source / 'masks' / f'{frame:03}.png'
        with Image.open(reference_path) as image:
            if list(image.size) != actual['original_size']:
                raise ValueError('Reference mask size differs from oriented photograph')
            binary = Image.fromarray((np.asarray(image) > 0).astype(np.uint8) * 255)
            reference = np.asarray(binary.resize((width, height), Image.Resampling.NEAREST)) > 127
        intersection = int(np.count_nonzero(prediction & reference))
        union = int(np.count_nonzero(prediction | reference))
        pred_count, ref_count = int(prediction.sum()), int(reference.sum())
        if ref_count == 0:
            raise ValueError('Empty official reference mask')
        iou = intersection / union
        rows.append({'scene': scene, 'frame_id': frame, 'iou': round(iou, 6),
                     'precision': round(intersection / pred_count, 6) if pred_count else 0.0,
                     'recall': round(intersection / ref_count, 6),
                     'predicted_iou_score': actual['predicted_iou_score'],
                     'predicted_area_fraction': round(pred_count / prediction.size, 6),
                     'center_inside_reference': bool(reference[int((height - 1) / 2), int((width - 1) / 2)]),
                     'reference_mask_sha256': hashlib.sha256(reference_path.read_bytes()).hexdigest()})
        with Image.open(image_path) as image:
            rgb = np.asarray(image.convert('RGB'))
        difference = np.zeros_like(rgb)
        difference[reference & prediction] = [70, 190, 100]
        difference[reference & ~prediction] = [245, 85, 70]
        difference[prediction & ~reference] = [70, 130, 245]
        montage = Image.fromarray(np.concatenate([rgb, difference], axis=1))
        OUTPUT.mkdir(parents=True, exist_ok=True)
        montage.save(OUTPUT / f'{scene}_{frame:03}_comparison.png')
    mean = float(np.mean([row['iou'] for row in rows]))
    minimum = min(row['iou'] for row in rows)
    gate = spec['provisional_acceptance_gate']
    report = {'protocol': 'benchmarks/navi_foreground_v1.json',
              'gpu_report_sha256': hashlib.sha256((GPU / 'foreground_report.json').read_bytes()).hexdigest(),
              'checkpoint_sha256': run['checkpoint_sha256'], 'frames': rows,
              'mean_iou': round(mean, 6), 'minimum_iou': minimum,
              'per_scene_mean_iou': {scene: round(float(np.mean([row['iou'] for row in rows if row['scene'] == scene])), 6) for scene in spec['scenes']},
              'gate_passed': mean >= gate['mean_iou_at_least'] and minimum >= gate['every_image_iou_at_least'],
              'gpu': run['gpu'], 'total_seconds': run['total_seconds'],
              'peak_pytorch_allocated_vram_gb': run['peak_pytorch_allocated_vram_gb'],
              'scope': spec['scope']}
    (OUTPUT / 'evaluation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
