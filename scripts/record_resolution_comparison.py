"""Record a completed local development comparison; never submits cloud work."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(job_root, comparison_directory):
    baseline = job_root / '7b9e08e9a6c349d091b6d77d29c90e80'
    candidate = job_root / '3d977112a3924219aa6ac7443de0c063'
    result = json.loads((comparison_directory / 'comparison.json').read_text())
    reports = [json.loads((job / 'output/capture_reconstruction_report.json').read_text())
               for job in (baseline, candidate)]
    packages = {}
    for name in ('capture.zip', 'approved-masks.zip'):
        with zipfile.ZipFile(baseline / name) as left, zipfile.ZipFile(candidate / name) as right:
            assert set(left.namelist()) == set(right.namelist())
            members = {member: left.read(member) == right.read(member) for member in left.namelist()}
            assert all(members.values())
        packages[name] = {'baseline_sha256': sha(baseline / name),
                          'candidate_sha256': sha(candidate / name),
                          'all_member_bytes_equal': True, 'members': members}
    # A second check independent of the comparison helper: include dtype/shape,
    # and the bytes of every saved camera, depth, confidence and initial array.
    arrays = {}
    for name in ('depth_camera.npz', 'initialization.npz'):
        with np.load(baseline / 'output' / name, allow_pickle=False) as left, np.load(candidate / 'output' / name, allow_pickle=False) as right:
            assert set(left.files) == set(right.files)
            arrays[name] = {}
            for key in left.files:
                a, b = left[key], right[key]
                assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
                arrays[name][key] = {'shape': list(a.shape), 'dtype': str(a.dtype),
                                     'both_raw_array_sha256': hashlib.sha256(a.tobytes()).hexdigest()}
    means = {}
    for name in ('baseline', 'candidate'):
        means[name] = {metric: float(np.mean([row[name][metric] for row in result['views']]))
                       for metric in ('psnr_db', 'foreground_psnr_db', 'ssim', 'silhouette_iou')}
    evidence = {
        'scope': result['scope'], 'baseline_job_id': baseline.name, 'candidate_job_id': candidate.name,
        'candidate_job': json.loads((candidate / 'job.json').read_text()),
        'candidate_validation': json.loads((candidate / 'validation.json').read_text()),
        'input_package_check': packages, 'independent_raw_array_check': arrays,
        'comparison': result, 'mean_training_view_metrics': means,
        'runtime': {'gpu': [report['gpu'] for report in reports],
                    'total_script_seconds': [report['total_seconds'] for report in reports],
                    'training_seconds': [report['stages']['gaussian_training']['seconds'] for report in reports],
                    'excludes': 'queue, upload and base environment startup'},
        'visual_inspection': {
            'method': 'Actual local WebGL .splat viewer through browser, plus all five common-512 render rows',
            'baseline': 'Initial view and same 125-pixel horizontal / 40-pixel vertical mouse drag',
            'candidate': 'Initial view and two successive mouse drags revealing side and rear directions',
            'observations': ['No convincing overall detail improvement in five paired training views',
                             'Flower and lettering edges remain smeared in both native assets',
                             'Candidate side/rear rotation exposes stretched, overlapping translucent surfaces',
                             'Baseline same side rotation exposes similar blur and distorted geometry'],
            'quality_gate': 'failed', 'heldout_or_scan_quality_test': False,
            'rater': 'AI-assisted development inspection; independent student assessment remains required'},
        'decision': {'default_training_resolution': 512, 'adopt_1024_as_quality_improvement': False,
                     'reason': 'No convincing visual improvement; four of five foreground PSNR values decline'},
        'limitations': ['One reused public development object, one seed and assisted approximate masks',
                        'Training-view metrics cannot establish unseen geometry or independent phone performance',
                        'Exact starting arrays control this comparison, but do not establish their physical accuracy'],
        'figure_sha256': sha(comparison_directory / 'common_resolution_comparison.png')}
    target = ROOT / 'evidence/training_resolution_comparison_2026-09-27.json'
    target.write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'means': means, 'runtime': evidence['runtime'], 'evidence': str(target)}))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job_root', type=Path)
    parser.add_argument('comparison_directory', type=Path)
    args = parser.parse_args()
    record(args.job_root, args.comparison_directory)
