"""Freeze a self-contained private notebook, without submitting or spending GPU."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare(destination):
    destination = Path(destination)
    path = destination.parent / 'submission.json'
    if path.exists():
        raise ValueError('An existing submission record must be recovered, not overwritten')
    destination.mkdir(parents=True, exist_ok=True)
    helpers = {name: (ROOT / f'src/veriview3d/{name}.py').read_text(encoding='utf-8')
               for name in ('remote_archive', 'standard_gaussian')}
    source = (ROOT / 'kaggle/standard_gsplat_train/run.py').read_text(encoding='utf-8')
    marker = 'HELPERS = {}  # populated by the submission builder'
    if source.count(marker) != 1:
        raise ValueError('Expected one source insertion point')
    source = source.replace(marker, 'HELPERS = ' + repr(helpers))
    ast.parse(source)
    (destination / 'run.py').write_text(source, encoding='utf-8', newline='\n')
    metadata = {'id': 'hasnatkhan010/veriview3d-standard-train-v1',
                'title': 'VeriView3D Standard Train v1',
                'code_file': 'run.py', 'language': 'python', 'kernel_type': 'script',
                'is_private': 'true', 'enable_gpu': 'true', 'enable_internet': 'true',
                'machine_shape': 'NvidiaTeslaT4', 'dataset_sources': [],
                'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    frozen = {'requested_ref': metadata['id'], 'state': 'prepared',
              'runner_normalized_text_sha256': hashlib.sha256(source.encode()).hexdigest(),
              'helper_sha256': {name: hashlib.sha256(value.encode()).hexdigest() for name, value in helpers.items()},
              'quality_status': 'unverified',
              'do_not_resubmit': 'Once submission is attempted, recover this exact identity and source; do not blindly push again.'}
    path.write_text(json.dumps(frozen, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(frozen, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    prepare(parser.parse_args().destination)
