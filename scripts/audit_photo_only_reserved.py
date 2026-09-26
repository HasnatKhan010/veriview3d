"""Independently rescore eight saved photo-only predictions with PIL/NumPy."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

from audit_evidence import close, require, independent_pixel_metrics
from package_navi_third_appearance import protocol_sha

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-workspace', type=Path, required=True)
    args = parser.parse_args()
    evaluation = args.source_workspace / 'results/navi_third/photo_only_reserved_evaluation_v1'
    gpu = args.source_workspace / 'results/navi_third/photo_only_reserved_gpu_v1'
    path = evaluation / 'report.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    spec_path = ROOT / 'benchmarks/photo_only_reserved_v1.json'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    require(report['protocol_sha256'] == protocol_sha(spec_path), 'Protocol differs')
    require(report['checkpoint_sha256'] == spec['checkpoint_sha256'] and report['checkpoint_modified'] is False and
            report['training_performed'] is False, 'Frozen checkpoint contract differs')
    require(report['input_ids'] == spec['input_ids'] and report['heldout_ids'] == spec['heldout_ids'] and
            not set(report['input_ids']) & set(report['heldout_ids']), 'Split differs')
    require(report['alignment']['fit_input_ids'] == spec['input_ids'] and report['alignment']['heldout_used_for_fit'] is False,
            'Alignment fit IDs differ')
    metrics = report['metrics']
    require([r['image'] for r in metrics['per_view']] == [f'r_{i:03}.png' for i in sorted(spec['heldout_ids'])], 'Reserved views differ')
    digest = hashlib.sha256()
    for row in metrics['per_view']:
        reference, prediction = evaluation / 'references' / row['image'], gpu / 'renders' / row['image']
        for pixel_path in (reference, prediction):
            digest.update(pixel_path.relative_to(args.source_workspace).as_posix().encode())
            digest.update(hashlib.sha256(pixel_path.read_bytes()).digest())
        for key, value in independent_pixel_metrics(reference, prediction).items():
            close(value, row[key], row['image'] + '/' + key, 5.1e-5 if 'psnr' in key else 5.1e-6)
    for key, value in metrics['mean'].items():
        close(statistics.mean(r[key] for r in metrics['per_view']), value, 'mean/' + key)
    payload = {'status': 'pass', 'independently_rescored_render_pairs': 8, 'verified_means': metrics['mean'],
               'ordered_pixel_sources_sha256': digest.hexdigest(), 'evaluation_report_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
               'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
               'auditor_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'pixel_metric_source_sha256': hashlib.sha256((ROOT / 'scripts/audit_evidence.py').read_bytes()).hexdigest(),
               'scope': 'Independent saved-image PSNR, foreground PSNR and IoU; SSIM arithmetic. Evaluation-only annotated input-center alignment.',
               'limitations': 'No independent inference rerun, blind benchmark, human ratings, hidden-surface geometry validation or real-phone gate pass.'}
    (evaluation / 'independent_audit.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('PASS: 8 independent saved-render rescores and 4 means')


if __name__ == '__main__':
    main()
