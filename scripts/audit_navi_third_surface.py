"""Independent saved-pixel rescore and paired arithmetic for surface initialization."""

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
    source = args.source_workspace
    evaluation = source / 'results/navi_third/surface_evaluation_v1'
    gpu = source / 'results/navi_third/surface_gpu_v1'
    report_path = evaluation / 'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    spec_path = ROOT / 'benchmarks/navi_third_surface_v1.json'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    run = json.loads((gpu / 'navi_third_surface_report.json').read_text(encoding='utf-8'))
    require(run['overall_status'] == 'ok' and run['heldout_rgb_masks_packaged'] is False and
            run['heldout_rgb_masks_used_for_training'] is False, 'Run status or leakage flags differ')
    require(report['primary_step'] == 3000 and report['diagnostic_step_selected_as_primary'] is False, 'Checkpoint differs')
    require(report['input_ids'] == spec['four_input_ids'] and report['heldout_ids'] == spec['eight_heldout_ids'] and
            not set(report['input_ids']) & set(report['heldout_ids']), 'Split differs')
    require(report['protocol_addendum']['parent_protocol_sha256'] == protocol_sha(spec_path), 'Addendum parent differs')
    require(report['protocol_addendum_normalized_sha256'] == protocol_sha(ROOT / 'benchmarks/navi_third_surface_protocol_addendum_v1.json'), 'Addendum changed')
    expected = [f'r_{i:03}.png' for i in sorted(report['heldout_ids'])]
    means, pairs, digest = {}, 0, hashlib.sha256()
    for branch in spec['branches']:
        for step in (500, 3000):
            metrics = report['results'][branch][str(step)]
            require([row['image'] for row in metrics['per_view']] == expected, 'Missing reserved view')
            for row in metrics['per_view']:
                reference = evaluation / 'references' / row['image']
                prediction = gpu / branch / f'step_{step:04}' / row['image']
                for path in (reference, prediction):
                    digest.update(path.relative_to(source).as_posix().encode())
                    digest.update(hashlib.sha256(path.read_bytes()).digest())
                for key, value in independent_pixel_metrics(reference, prediction).items():
                    close(value, row[key], f'{branch}/{step}/{row["image"]}/{key}', 5.1e-5 if 'psnr' in key else 5.1e-6)
                pairs += 1
            for key, recorded in metrics['mean'].items():
                close(statistics.mean(row[key] for row in metrics['per_view']), recorded, f'{branch}/{step}/{key}')
                means[f'{branch}/{step}/{key}'] = recorded
    for name, control_name in (('surface_average', 'volume_average'), ('surface_visible', 'surface_average'), ('surface_visible', 'volume_average')):
        actual, control = [report['results'][n]['3000'] for n in (name, control_name)]
        contrast = report['final_step_contrasts'][name + '_minus_' + control_name]
        for key, delta in contrast['mean_delta'].items():
            close(actual['mean'][key] - control['mean'][key], delta, f'{name}/{control_name}/{key}')
            require(sum(b[key] > a[key] for a, b in zip(control['per_view'], actual['per_view'])) == contrast['views_improved'][key], 'Improvement count differs')
            for a, b, d in zip(control['per_view'], actual['per_view'], contrast['per_view_delta']):
                require(a['image'] == b['image'] == d['image'], 'Paired order differs')
                close(b[key] - a[key], d[key], 'Per-view delta')
    payload = {'status': 'pass', 'verified_means': means, 'independently_rescored_render_pairs': pairs,
               'ordered_pixel_sources_sha256': digest.hexdigest(), 'evaluation_report_sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(),
               'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
               'auditor_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'pixel_metric_source_sha256': hashlib.sha256((ROOT / 'scripts/audit_evidence.py').read_bytes()).hexdigest(),
               'scope': 'Independent PIL/NumPy PSNR, foreground PSNR and IoU over 48 renders; SSIM arithmetic; frozen split, checkpoint and corrected contrasts.',
               'limitations': 'No retraining, independent camera recovery, hidden-geometry validation, forensic leakage proof or real-phone/generalization claim.'}
    (evaluation / 'independent_audit.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'PASS: {len(means)} means, {pairs} independent render-pair rescores')


if __name__ == '__main__':
    main()
