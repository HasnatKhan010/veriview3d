"""Audit saved benchmark arithmetic and independently rescore Gaussian pixels.

Reads local ignored artifacts; never trains, selects views, or overwrites results.
Missing artifacts and mismatches fail. Passing is not proof of generalization.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(actual: float, expected: float, label: str, tolerance: float = 1.1e-5) -> None:
    require(math.isfinite(actual) and math.isfinite(expected), f"Nonfinite {label}")
    require(abs(actual - expected) <= tolerance, f"{label}: {actual} != {expected}")


def independent_pixel_metrics(reference: Path, prediction: Path) -> dict:
    """Separate PIL/NumPy implementation; no project evaluation imports."""
    with Image.open(reference) as image:
        ref = np.asarray(image.convert("RGBA"), dtype=np.float64) / 255
    with Image.open(prediction) as image:
        require(image.mode == "RGBA", f"Missing prediction alpha: {prediction.name}")
        pred = np.asarray(image, dtype=np.float64) / 255
    require(ref.shape == pred.shape, "Reference and prediction dimensions differ")
    require(bool(np.all(pred[..., :3] <= pred[..., 3:] + 2 / 255)), "Invalid premultiplied RGB")
    ref_white = ref[..., :3] * ref[..., 3:] + 1 - ref[..., 3:]
    pred_white = np.clip(pred[..., :3] + 1 - pred[..., 3:], 0, 1)
    squared = np.square(ref_white - pred_white)
    foreground = ref[..., 3] > 127 / 255
    predicted = pred[..., 3] > 127 / 255
    require(bool(foreground.any()), "Empty reference foreground")
    union = np.count_nonzero(foreground | predicted)
    return {
        "psnr_db": -10 * math.log10(float(squared.mean())),
        "foreground_psnr_db": -10 * math.log10(float(squared[foreground].mean())),
        "silhouette_iou": np.count_nonzero(foreground & predicted) / union,
    }


class Audit:
    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self.means: dict[str, float] = {}
        self.pairs = 0
        self.pixel_digest = hashlib.sha256()

    def read(self, relative: str) -> dict:
        path = ROOT / relative
        data = path.read_bytes()
        self.files[relative] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    def mean(self, label: str, values: list[float], recorded: float) -> None:
        require(bool(values), f"Empty metric series: {label}")
        close(statistics.mean(values), recorded, label)
        self.means[label] = recorded

    def split(self, inputs: list[int], heldout: list[int], label: str) -> None:
        require(len(inputs) in (4, 5) and len(set(inputs)) == len(inputs), f"Invalid inputs: {label}")
        require(len(heldout) == 8 and len(set(heldout)) == 8, f"Invalid heldout: {label}")
        require(not set(inputs) & set(heldout), f"Input/heldout overlap: {label}")

    def pixels(self, reference: Path, prediction: Path, recorded: dict) -> None:
        for path in (reference, prediction):
            self.pixel_digest.update(path.relative_to(ROOT).as_posix().encode())
            self.pixel_digest.update(hashlib.sha256(path.read_bytes()).digest())
        measured = independent_pixel_metrics(reference, prediction)
        for key, value in measured.items():
            close(value, recorded[key], f"{prediction.name}/{key}", 5.1e-5 if 'psnr' in key else 5.1e-6)
        self.pairs += 1

    def synthetic_hulls(self) -> None:
        folders = [
            "synthetic_camera_transfer/estimated_hull_v1", "synthetic_camera_extension/estimated_hull_v1",
            "synthetic_fifth_camera/estimated_hull_v1", "synthetic_background_camera/hull_black",
            "synthetic_background_camera/hull_white", "synthetic_background_camera/hull_white_gt_focal",
            *[f"synthetic_materials_camera/{name}" for name in (
                "hull_raw", "hull_white", "hull_raw_gt_focal", "hull_white_gt_focal",
                "hull_white_gt_focal_0p9", "hull_white_gt_focal_1p1")],
        ]
        for folder in folders:
            report = self.read(f"results/{folder}/report.json")
            spec = self.read(report['protocol'].replace('\\', '/'))
            require(set(report['scenes']) == set(spec['scenes']), f'Scene drift: {folder}')
            require(report['heldout_images_used_for_fitting'] is False, f"Heldout fitting flag: {folder}")
            for scene, row in report['scenes'].items():
                require(row['input_ids'] == spec['scenes'][scene], f'Input drift: {folder}/{scene}')
                for variant in ('annotated', 'estimated'):
                    values = row[variant]['heldout_iou']
                    require(list(map(int, values)) == spec['heldout_ids'], f'Heldout drift: {folder}/{scene}')
                    self.split(row['input_ids'], list(map(int, values)), folder)
                    require(all(0 <= value <= 1 for value in values.values()), f"Invalid IoU: {folder}")
                    self.mean(f'{folder}/{scene}/{variant}/iou', list(values.values()), row[variant]['mean_iou'])
                require(row['annotated']['heldout_iou'].keys() == row['estimated']['heldout_iou'].keys(), 'Unpaired views')
                close(row['estimated']['mean_iou'] - row['annotated']['mean_iou'],
                      row['estimated_minus_annotated_mean_iou'], f'{folder}/{scene}/delta')

    def paperweight(self) -> None:
        spec = self.read('benchmarks/navi_second_v1.json')
        for folder in ('hull_v1', 'hull_oracle_focal_0p9', 'hull_oracle_focal_1', 'hull_oracle_focal_1p1'):
            report = self.read(f'results/navi_second/{folder}/report.json')
            self.split(report['input_ids'], report['heldout_ids'], folder)
            require(report['input_ids'] == spec['input_ids'] and report['heldout_ids'] == spec['heldout_ids'], 'Paperweight split drift')
            require(report['heldout_images_used_for_fitting'] is False, 'Paperweight heldout fitting flag')
            for variant in ('annotated', 'estimated'):
                rows = report[variant]['per_view']
                require([row['frame_id'] for row in rows] == spec['heldout_ids'], 'Missing paperweight view')
                self.mean(f'paperweight/{folder}/{variant}/iou', [row['silhouette_iou'] for row in rows], report[variant]['mean_silhouette_iou'])

    def appearance(self) -> None:
        base = 'results/synthetic_appearance_transfer/gpu_v1'
        report = self.read(f'{base}/evaluation.json')
        spec = self.read('benchmarks/synthetic_appearance_transfer_v1.json')
        run = self.read(f'{base}/appearance_transfer_report.json')
        require(run['spec'] == spec and run['overall_status'] == 'ok', 'Synthetic run protocol differs')
        require(run['heldout_images_mounted'] is False, 'Synthetic mounted-heldout flag')
        for scene, inputs in spec['scenes'].items():
            self.split(inputs, spec['heldout_ids'], scene)
            for variant in spec['variants']:
                result = report['scenes'][scene][variant]
                require([row['frame_id'] for row in result['per_view']] == spec['heldout_ids'], 'Missing synthetic render')
                for row in result['per_view']:
                    frame = row['frame_id']
                    self.pixels(ROOT / f'data/nerf_synthetic_policy/{scene}/train/r_{frame}.png',
                                ROOT / f'{base}/renders/{scene}_{variant}_r_{frame:03}.png', row)
                for key, recorded in result['mean'].items():
                    self.mean(f'appearance/{scene}/{variant}/{key}', [row[key] for row in result['per_view']], recorded)
        for folder in ('gsplat_kaggle', 'estimated_gsplat_kaggle', 'densify_kaggle'):
            base = f'results/navi_rhino/{folder}'
            report = self.read(f'{base}/evaluation.json')
            manifest = self.read('data/navi_rhino/processed_v1/manifest.json')
            require(report['input_ids'] == manifest['input_ids'] and report['heldout_ids'] == manifest['heldout_ids'], 'Rhino split drift')
            self.split(report['input_ids'], report['heldout_ids'], folder)
            for step, checkpoint in report['checkpoints'].items():
                metrics = checkpoint['metrics']
                expected = [f'r_{i:03}.png' for i in sorted(report['heldout_ids'])]
                require([row['image'] for row in metrics['per_view']] == expected, 'Missing rhino render')
                for row in metrics['per_view']:
                    frame = int(Path(row['image']).stem.removeprefix('r_'))
                    self.pixels(ROOT / f'data/navi_rhino/processed_v1/rgba/{frame:03}.png',
                                ROOT / base / f'step_{int(step):04}' / row['image'], row)
                for key, recorded in metrics['mean'].items():
                    self.mean(f'rhino/{folder}/{step}/{key}', [row[key] for row in metrics['per_view']], recorded)

    def scan_geometry(self) -> None:
        """Repeat the existing seeded CPU computation without replacing its report."""
        sys.path.insert(0, str(ROOT / 'scripts'))
        import evaluate_navi_scan_geometry as evaluator
        original = self.read('results/navi_rhino/scan_geometry_v1/report.json')
        previous_output = evaluator.OUTPUT
        evaluator.OUTPUT = ROOT / 'results/evidence_audit/scan_geometry_recomputed.json'
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                evaluator.main()
            recomputed = self.read(evaluator.OUTPUT.relative_to(ROOT).as_posix())
        finally:
            evaluator.OUTPUT = previous_output
        require(original == recomputed, 'Seeded scan geometry did not reproduce exactly')
        require(recomputed['scan_frame_sanity_passed'] is True, 'Scan frame sanity failed')
        metrics = recomputed['surface_metrics']
        self.means['scan/bidirectional_normalized_distance'] = metrics['bidirectional_mean_normalized']
        for key, row in metrics['thresholds'].items():
            precision, recall = row['precision_generated_to_scan'], row['recall_scan_to_generated']
            close(2 * precision * recall / (precision + recall), row['fscore'], f'scan/{key}/fscore')

    def third_appearance(self) -> None:
        report = self.read('results/navi_third/appearance_evaluation_v1/report.json')
        spec = self.read('benchmarks/navi_third_appearance_v1.json')
        run = self.read('results/navi_third/appearance_gpu_v1/navi_third_appearance_report.json')
        self.split(report['input_ids'], report['heldout_ids'], 'third appearance')
        require(report['input_ids'] == spec['four_input_ids'] and report['heldout_ids'] == spec['eight_heldout_ids'], 'Third split drift')
        require(run['overall_status'] == 'ok' and run['heldout_rgb_masks_packaged'] is False, 'Third GPU status or heldout flag')
        require(report['diagnostic_step_selected_as_primary'] is False and report['primary_step'] == spec['steps'], 'Third checkpoint selection differs')
        require(run['branches']['annotated_shared_init']['initialization_sha256'] ==
                run['branches']['estimated_shared_init']['initialization_sha256'], 'Third initialization differs')
        expected = [f'r_{frame_id:03}.png' for frame_id in sorted(report['heldout_ids'])]
        for branch in spec['branches']:
            for step in (spec['diagnostic_checkpoint'], spec['steps']):
                metrics = report['results'][branch][str(step)]
                require([row['image'] for row in metrics['per_view']] == expected, 'Third missing reserved view')
                for row in metrics['per_view']:
                    self.pixels(ROOT / 'results/navi_third/appearance_evaluation_v1/references' / row['image'],
                                ROOT / 'results/navi_third/appearance_gpu_v1' / branch / f'step_{step:04}' / row['image'], row)
                for key, recorded in metrics['mean'].items():
                    self.mean(f'third/{branch}/{step}/{key}', [row[key] for row in metrics['per_view']], recorded)
        control = report['results']['annotated_shared_init'][str(spec['steps'])]
        for branch in ('estimated_shared_init', 'estimated_own_init'):
            result = report['results'][branch][str(spec['steps'])]
            contrast = report['final_step_contrasts'][branch + '_minus_annotated']
            for key, delta in contrast['mean_delta'].items():
                close(result['mean'][key] - control['mean'][key], delta, f'third/{branch}/{key}/delta')
                improved = sum(b[key] > a[key] for a, b in zip(control['per_view'], result['per_view']))
                require(improved == contrast['views_improved'][key], f'Third improved view count differs: {key}')

    def earlier_baselines(self) -> None:
        for folder in ('visual_hull_baseline', 'visual_hull_oracle_518',
                       'visual_hull_vggt_fixed_grid', 'visual_hull_vggt_gt_focal'):
            report = self.read(f'results/{folder}/report.json')
            self.split(report['input_ids'], report['heldout_ids'], folder)
            require([row['frame_id'] for row in report['per_view']] == report['heldout_ids'], 'Missing Lego hull view')
            self.mean(f'lego/{folder}/iou', [row['silhouette_iou'] for row in report['per_view']], report['mean_silhouette_iou'])
        for folder in ('point_splat_baseline', 'gsplat_lego_trial'):
            report = self.read(f'results/{folder}/' + ('report.json' if folder == 'point_splat_baseline' else 'evaluation.json'))
            metrics = report.get('metrics', report)
            require(len(metrics['per_view']) == metrics['view_count'] == 8, 'Lego metric view count')
            for key, recorded in metrics['mean'].items():
                self.mean(f'lego/{folder}/{key}', [row[key] for row in metrics['per_view']], recorded)
            if folder == 'gsplat_lego_trial':
                for row in metrics['per_view']:
                    self.pixels(ROOT / 'data/nerf_lego/heldout' / row['image'],
                                ROOT / f'results/{folder}' / row['image'], row)
        apple = self.read('results/co3d_apple_eight_view/report.json')
        self.split(apple['input_ids'], apple['heldout_ids'], 'apple')
        require([row['frame_id'] for row in apple['frame_results']] == apple['heldout_ids'], 'Missing apple view')
        self.mean('apple/heuristic_iou', [row['heuristic_silhouette_iou'] for row in apple['frame_results']], apple['mean_heuristic_silhouette_iou'])
        policy = self.read('results/view_guidance_policy/report.json')
        for scene, variants in policy['scenes'].items():
            for variant, row in variants.items():
                self.split(row['selected_ids'], policy['heldout_ids'], f'{scene}/{variant}')
                require(list(map(int, row['heldout_iou'])) == policy['heldout_ids'], 'Missing policy view')
                self.mean(f'policy/{scene}/{variant}/iou', list(row['heldout_iou'].values()), row['mean_iou'])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/evidence_audit/report.json')
    parser.add_argument('--third-appearance-only', action='store_true', help='Audit only the new third-object appearance experiment')
    args = parser.parse_args()
    audit = Audit()
    failures = []
    stages = ((audit.third_appearance,) if args.third_appearance_only else
              (audit.synthetic_hulls, audit.paperweight, audit.appearance, audit.scan_geometry, audit.earlier_baselines, audit.third_appearance))
    for stage in stages:
        try:
            stage()
            print(f'PASS {stage.__name__}', flush=True)
        except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
            failures.append(f'{stage.__name__}: {error}')
            print(f'FAIL {failures[-1]}', flush=True)
    payload = {
        'status': 'pass' if not failures else 'fail',
        'scope': ('Third NAVI appearance split, checkpoints, shared initialization, all metric means and paired contrasts; independent PIL/NumPy PSNR, foreground PSNR and alpha IoU over 48 saved renders; SSIM arithmetic only.' if args.third_appearance_only else 'Saved hull, viewpoint-policy, Lego point and apple proxy arithmetic; split consistency where IDs are recorded; independent PIL/NumPy PSNR, foreground PSNR and alpha IoU from synthetic, Lego and NAVI Gaussian PNGs including the third-object appearance test; SSIM arithmetic only; repeated seeded CPU scan geometry with frozen mesh/alignment hash checks.'),
        'limitations': 'No GPU retraining, no independent camera estimation, no proof of absence of historical data leakage, no physical phone capture or generalization claim. A false flag in a run report is a recorded assertion, not a forensic proof.',
        'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'auditor_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'report_sha256': audit.files, 'verified_means': audit.means,
        'independently_rescored_render_pairs': audit.pairs,
        'ordered_pixel_sources_sha256': audit.pixel_digest.hexdigest(), 'failures': failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'{payload["status"]}: {len(audit.means)} means, {audit.pairs} render pairs; {args.output}')
    if failures:
        sys.exit(1)


if __name__ == '__main__':
    main()
