"""Freeze an oracle intrinsic-matrix contrast; never package held-out RGB."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

from package_navi_third_appearance import protocol_sha

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_contrast(branches):
    names = ['annotated_shared_init', 'estimated_shared_init', 'estimated_oracle_intrinsics']
    if list(branches) != names:
        raise ValueError('Unexpected branch order')
    reference, estimated, oracle = [branches[name] for name in names]
    if any(row['initialization'] != 'shared_init.npz' for row in branches.values()):
        raise ValueError('All arms must share the exact initialization')
    if oracle['views'] != estimated['views'] or oracle['intrinsics'] != reference['intrinsics']:
        raise ValueError('Oracle arm must change only intrinsics')
    if oracle['intrinsics'] == estimated['intrinsics']:
        raise ValueError('No intrinsic-matrix contrast')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-workspace', type=Path, required=True)
    args = parser.parse_args()
    source = args.source_workspace / 'data/navi_third_appearance_upload'
    output = args.source_workspace / 'data/navi_third_intrinsics_upload'
    spec_path = ROOT / 'benchmarks/navi_third_intrinsics_v1.json'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    if sha(source / 'manifest.json') != spec['source_package_manifest_sha256']:
        raise ValueError('Frozen original package differs')
    original = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in original['file_sha256'].items():
        if sha(source / name) != expected:
            raise ValueError(f'Frozen original file differs: {name}')
    branches = {name: copy.deepcopy(original['branches'][name]) for name in spec['branches'][:2]}
    branches['estimated_oracle_intrinsics'] = copy.deepcopy(branches['estimated_shared_init'])
    branches['estimated_oracle_intrinsics']['intrinsics'] = copy.deepcopy(branches['annotated_shared_init']['intrinsics'])
    validate_contrast(branches)
    output.mkdir(parents=True, exist_ok=True)
    filenames = ['shared_init.npz'] + [f'input_{frame:03}.png' for frame in original['input_ids']]
    for name in filenames:
        shutil.copyfile(source / name, output / name)
    manifest = {'protocol': spec, 'protocol_sha256': protocol_sha(spec_path),
                'input_ids': original['input_ids'], 'heldout_ids': original['heldout_ids'],
                'heldout_rgb_masks_packaged': False, 'heldout_render_cameras': original['heldout_render_cameras'],
                'branches': branches, 'file_sha256': {name: sha(output / name) for name in filenames}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    dataset_id = 'hasnatkhan010/veriview3d-navi-third-intrinsics-v1'
    (output / 'dataset-metadata.json').write_text(json.dumps({'title': 'VeriView3D NAVI Third Intrinsics V1', 'id': dataset_id, 'licenses': [{'name': 'other'}]}, indent=2), encoding='utf-8')
    package = {'dataset_id': dataset_id, 'manifest_sha256': sha(output / 'manifest.json'),
               'protocol_sha256': protocol_sha(spec_path), 'file_sha256': manifest['file_sha256']}
    (ROOT / 'benchmarks/navi_third_intrinsics_package_v1.json').write_text(json.dumps(package, indent=2) + '\n', encoding='utf-8')
    runner = (ROOT / 'kaggle/navi_third_appearance/run.py').read_text(encoding='utf-8')
    runner = runner.replace('Frozen three-arm Gaussian appearance diagnostic; no held-out RGBs or masks.',
                            'Frozen oracle-intrinsics diagnostic; no held-out RGBs or masks.')
    runner = runner.replace(spec['source_package_manifest_sha256'], package['manifest_sha256'])
    first = runner.index('if (branches != ')
    last = runner.index('if not torch.cuda.is_available():', first)
    # Include the same structural checks used before packaging, without imports.
    check = 'def validate_contrast(branches):' + Path(__file__).read_text(encoding='utf-8').split('def validate_contrast(branches):', 1)[1].split('\n\ndef main():', 1)[0]
    runner = runner[:first] + check + '\n\nvalidate_contrast(manifest["branches"])\n' + runner[last:]
    runner = runner.replace('annotated input-center alignment; annotated hull in shared initialization; held-out cameras for rendering only',
                            'annotated input-center alignment and shared hull; annotated input intrinsics in oracle arm; held-out cameras for rendering only')
    runner = runner.replace('navi_third_appearance_report.json', 'navi_third_intrinsics_report.json')
    directory = ROOT / 'kaggle/navi_third_intrinsics'
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'run.py').write_text(runner, encoding='utf-8')
    metadata = json.loads((ROOT / 'kaggle/navi_third_appearance/kernel-metadata.json').read_text(encoding='utf-8'))
    metadata.update(id='hasnatkhan010/veriview3d-navi-third-intrinsics', title='VeriView3D NAVI Third Intrinsics', dataset_sources=[dataset_id])
    (directory / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(package, indent=2))


if __name__ == '__main__':
    main()
