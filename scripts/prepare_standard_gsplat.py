"""Freeze a self-contained private notebook, without submitting or spending GPU."""
import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_preflight(directory, training_source):
    directory = Path(directory)
    record = json.loads((directory / 'submission.json').read_text(encoding='utf-8'))
    cpu_source = (directory / 'kernel/run.py').read_text(encoding='utf-8')
    if (re.fullmatch(r'hasnatkhan010/veriview3d-standard-train-preflight-v[23]', record['requested_ref']) is None
            or record['mode'] != 'preflight' or record['state'] != 'complete'
            or not record.get('remote_source_private_compute_verified')
            or not record.get('output_downloaded')
            or hashlib.sha256(cpu_source.encode()).hexdigest() != record['runner_normalized_text_sha256']):
        raise ValueError('A verified completed CPU preflight is required')
    if (training_source.count('PREFLIGHT_ONLY = False') != 1
            or training_source.replace('PREFLIGHT_ONLY = False', 'PREFLIGHT_ONLY = True') != cpu_source):
        raise ValueError('GPU source differs from the tested CPU source')
    report_path = directory / 'output/standard_gsplat_report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if (report['state'] != 'preflight_passed' or report['training_started'] is not False
            or report['cuda_training_verified'] is not False or report['image_count'] != 301
            or report['sfm_point_count'] != 182686
            or len(report['train_names']) != 263 or len(report['heldout_names']) != 38
            or set(report['train_names']) & set(report['heldout_names'])):
        raise ValueError('CPU preflight did not pass its data/import gate')
    return {'directory': str(directory.resolve()), 'kernel_ref': record['kernel_ref'],
            'runner_source_sha256': record['runner_normalized_text_sha256'],
            'report_sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(),
            'scope': 'CPU imports and all input loading; not CUDA/training/quality validation'}


def prepare(destination, mode='train', revision=3, preflight=None):
    if mode not in ('train', 'preflight') or revision not in (2, 3):
        raise ValueError('Unsupported benchmark mode/revision')
    destination = Path(destination)
    path = destination.parent / 'submission.json'
    if path.exists():
        raise ValueError('An existing submission record must be recovered, not overwritten')
    helpers = {name: (ROOT / f'src/veriview3d/{name}.py').read_text(encoding='utf-8')
               for name in ('remote_archive', 'standard_gaussian')}
    source = (ROOT / 'kaggle/standard_gsplat_train/run.py').read_text(encoding='utf-8')
    marker = 'HELPERS = {}  # populated by the submission builder'
    if source.count(marker) != 1:
        raise ValueError('Expected one source insertion point')
    source = source.replace(marker, 'HELPERS = ' + repr(helpers))
    mode_marker = 'PREFLIGHT_ONLY = False  # populated by the submission builder'
    if source.count(mode_marker) != 1:
        raise ValueError('Expected one preflight insertion point')
    source = source.replace(mode_marker, 'PREFLIGHT_ONLY = ' + repr(mode == 'preflight'))
    ast.parse(source)
    gate = None
    if mode == 'train' and revision >= 2:
        if preflight is None:
            raise ValueError('GPU source requires a completed matching CPU preflight')
        gate = check_preflight(preflight, source)
        if gate['kernel_ref'] != f'hasnatkhan010/veriview3d-standard-train-preflight-v{revision}':
            raise ValueError('Preflight revision differs from the GPU revision')
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'run.py').write_text(source, encoding='utf-8', newline='\n')
    suffix = ('-preflight' if mode == 'preflight' else '') + f'-v{revision}'
    metadata = {'id': 'hasnatkhan010/veriview3d-standard-train' + suffix,
                'title': 'VeriView3D Standard Train' + (' Preflight' if mode == 'preflight' else '') + f' v{revision}',
                'code_file': 'run.py', 'language': 'python', 'kernel_type': 'script',
                'is_private': 'true', 'enable_gpu': 'true' if mode == 'train' else 'false', 'enable_internet': 'true',
                'dataset_sources': [],
                'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
    if mode == 'train':
        metadata['machine_shape'] = 'NvidiaTeslaT4'
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    frozen = {'requested_ref': metadata['id'], 'state': 'prepared', 'mode': mode,
              'runner_normalized_text_sha256': hashlib.sha256(source.encode()).hexdigest(),
              'helper_sha256': {name: hashlib.sha256(value.encode()).hexdigest() for name, value in helpers.items()},
              'quality_status': 'unverified',
              'do_not_resubmit': 'Once submission is attempted, recover this exact identity and source; do not blindly push again.'}
    if gate is not None:
        frozen['preflight'] = gate
    path.write_text(json.dumps(frozen, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(frozen, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--mode', choices=('train', 'preflight'), default='train')
    parser.add_argument('--revision', type=int, choices=(2, 3), default=3)
    parser.add_argument('--preflight', type=Path)
    args = parser.parse_args()
    prepare(args.destination, args.mode, args.revision, args.preflight)
