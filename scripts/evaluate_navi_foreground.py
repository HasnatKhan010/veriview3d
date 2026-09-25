"""Score every frozen center or box prompt locally; never select by GT."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GPU = ROOT / 'results/navi_foreground/gpu_v1'
OUTPUT = ROOT / 'results/navi_foreground'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--box-prompts', action='store_true')
    args = parser.parse_args()
    gpu = ROOT / ('results/navi_foreground_box/gpu_v1' if args.box_prompts else 'results/navi_foreground/gpu_v1')
    output = ROOT / ('results/navi_foreground_box' if args.box_prompts else 'results/navi_foreground')
    package = ROOT / ('data/navi_foreground_box_upload' if args.box_prompts else 'data/navi_foreground_upload')
    spec = json.loads((ROOT / 'benchmarks/navi_foreground_v1.json').read_text())
    box_spec = json.loads((ROOT / 'benchmarks/navi_foreground_boxes_v1.json').read_text()) if args.box_prompts else None
    run = json.loads((gpu / 'foreground_report.json').read_text())
    manifest = json.loads((package / 'foreground_manifest.json').read_text())
    if (run['status'] != 'ok' or run['sam2_source_commit'] != spec['sam2_source_commit'] or
            run['checkpoint_url'] != spec['checkpoint_url'] or run['model_config'] != spec['model_config'] or
            run['precision'] != 'float32' or run['seed'] != spec['seed'] or
            any(run[key] is not False for key in ('reference_masks_used', 'cameras_used', 'heldout_images_used'))):
        raise ValueError('GPU run differs from frozen foreground protocol')
    if args.box_prompts and (run.get('prompt_mode') != 'box' or manifest.get('prompt_mode') != 'box' or
                            run['checkpoint_sha256'] != box_spec['checkpoint_sha256']):
        raise ValueError('GPU run differs from frozen box prompt protocol')
    if not args.box_prompts and run.get('prompt_mode', 'center') != 'center':
        raise ValueError('Expected original center prompt run')
    expected = [(scene, frame) for scene, config in spec['scenes'].items() for frame in config['input_ids']]
    if [(row['scene'], row['frame_id']) for row in run['frames']] != expected:
        raise ValueError('Missing, duplicate or reordered inference frame')
    rows = []
    for actual, packaged in zip(run['frames'], manifest['frames'], strict=True):
        if any(actual[key] != value for key, value in packaged.items()):
            raise ValueError('GPU image metadata differs from local package')
        scene, frame = actual['scene'], actual['frame_id']
        width, height = actual['size']
        if (not args.box_prompts and actual['positive_point_xy'] != [(width - 1) / 2, (height - 1) / 2]) or (
                args.box_prompts and (actual.get('box_xyxy') != box_spec['boxes'][Path(actual['file']).stem] or
                                       actual['positive_point_xy'] is not None or len(actual['candidate_scores']) != 1)) or (
                actual['chosen_candidate'] != int(np.argmax(actual['candidate_scores'])) or
                actual['predicted_iou_score'] != actual['candidate_scores'][actual['chosen_candidate']]):
            raise ValueError('Frozen prompt or mask selection differs')
        image_path = package / actual['file']
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != actual['sha256']:
            raise ValueError('Packaged image checksum differs')
        source = ROOT / spec['scenes'][scene]['directory']
        if hashlib.sha256((source / 'images' / f'{frame:03}.jpg').read_bytes()).hexdigest() != actual['source_sha256']:
            raise ValueError('Original photo checksum differs')
        mask_path = gpu / actual['mask_file']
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
        output.mkdir(parents=True, exist_ok=True)
        montage.save(output / f'{scene}_{frame:03}_comparison.png')
    mean = float(np.mean([row['iou'] for row in rows]))
    minimum = min(row['iou'] for row in rows)
    gate = spec['provisional_acceptance_gate']
    report = {'protocol': 'benchmarks/navi_foreground_boxes_v1.json' if args.box_prompts else 'benchmarks/navi_foreground_v1.json',
              'prompt_mode': 'box' if args.box_prompts else 'center',
              'gpu_report_sha256': hashlib.sha256((gpu / 'foreground_report.json').read_bytes()).hexdigest(),
              'checkpoint_sha256': run['checkpoint_sha256'], 'frames': rows,
              'mean_iou': round(mean, 6), 'minimum_iou': minimum,
              'per_scene_mean_iou': {scene: round(float(np.mean([row['iou'] for row in rows if row['scene'] == scene])), 6) for scene in spec['scenes']},
              'gate_passed': mean >= gate['mean_iou_at_least'] and minimum >= gate['every_image_iou_at_least'],
              'gpu': run['gpu'], 'total_seconds': run['total_seconds'],
              'peak_pytorch_allocated_vram_gb': run['peak_pytorch_allocated_vram_gb'],
              'scope': box_spec['scope'] if args.box_prompts else spec['scope']}
    (output / 'evaluation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
