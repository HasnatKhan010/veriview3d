"""Prepare frozen surface ablation from private input-only appearance package."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from veriview3d.hull_surface import boundary_voxels, visible_input_colors
from evaluate_navi_hull import carve
from package_navi_third_appearance import sample_initialization, protocol_sha


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-workspace', type=Path, required=True)
    args = parser.parse_args()
    source = args.source_workspace / 'data/navi_third_appearance_upload'
    output = args.source_workspace / 'data/navi_third_surface_upload'
    spec_path = ROOT / 'benchmarks/navi_third_surface_v1.json'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    if sha(source / 'manifest.json') != spec['source_package_manifest_sha256']:
        raise ValueError('Frozen source appearance package differs')
    original = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in original['file_sha256'].items():
        if sha(source / name) != expected:
            raise ValueError(f'Frozen package file differs: {name}')
    branch = original['branches']['annotated_shared_init']
    cameras = [(np.asarray(v), np.asarray(k)) for v, k in zip(branch['views'], branch['intrinsics'])]
    images = [np.asarray(Image.open(source / f'input_{i:03}.png').convert('RGBA')) for i in original['input_ids']]
    resolution = spec['grid_resolution']
    axis = np.linspace(-1.5, 1.5, resolution, dtype=np.float32)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1).reshape(-1, 3)
    hull = carve(grid, [(v, k, image[..., 3] > 127) for (v, k), image in zip(cameras, images)], None)
    spacing = 3 / (resolution - 1)
    indices = np.rint((hull + 1.5) / spacing).astype(int)
    occupied = np.zeros((resolution,) * 3, dtype=bool)
    occupied[tuple(indices.T)] = True
    surface = grid[boundary_voxels(occupied).ravel()]
    if len(hull) != spec['hull_voxels'] or len(surface) != spec['six_neighbor_boundary_voxels']:
        raise ValueError('Frozen volume or boundary count differs')
    xyz, average = sample_initialization(surface, cameras, images, spec['gaussian_count'], spec['seed'])
    visible, visibility_report = visible_input_colors(xyz, hull, cameras, images, 2 * np.sqrt(3) * spacing)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / 'shared_init.npz', output / 'volume_init.npz')
    np.savez(output / 'surface_average_init.npz', means=xyz, colors=average)
    np.savez(output / 'surface_visible_init.npz', means=xyz, colors=visible)
    names = ['volume_init.npz', 'surface_average_init.npz', 'surface_visible_init.npz']
    for frame in original['input_ids']:
        filename = f'input_{frame:03}.png'
        shutil.copyfile(source / filename, output / filename)
        names.append(filename)
    manifest = {'protocol': spec, 'protocol_sha256': protocol_sha(spec_path), 'input_ids': original['input_ids'],
                'heldout_ids': original['heldout_ids'], 'heldout_rgb_masks_packaged': False,
                'heldout_render_cameras': original['heldout_render_cameras'],
                'branches': {name: {'initialization': init, 'views': branch['views'], 'intrinsics': branch['intrinsics']}
                             for name, init in zip(spec['branches'], names[:3])},
                'visibility_color_diagnostic': visibility_report,
                'surface_positions_sha256': hashlib.sha256(xyz.tobytes()).hexdigest(),
                'file_sha256': {name: sha(output / name) for name in names}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    dataset_id = 'hasnatkhan010/veriview3d-navi-third-surface-v1'
    (output / 'dataset-metadata.json').write_text(json.dumps({'title': 'VeriView3D NAVI Third Surface V1', 'id': dataset_id,
                                                           'licenses': [{'name': 'other'}]}, indent=2), encoding='utf-8')
    manifest_hash = sha(output / 'manifest.json')
    package = {'dataset_id': dataset_id, 'manifest_sha256': manifest_hash, 'protocol_sha256': protocol_sha(spec_path),
               'file_sha256': manifest['file_sha256'], 'visibility_color_diagnostic': visibility_report,
               'surface_positions_sha256': manifest['surface_positions_sha256']}
    (ROOT / 'benchmarks/navi_third_surface_package_v1.json').write_text(json.dumps(package, indent=2) + '\n', encoding='utf-8')
    # Reuse the frozen optimizer/rendering implementation with explicit changed experiment checks.
    runner = (ROOT / 'kaggle/navi_third_appearance/run.py').read_text(encoding='utf-8')
    runner = runner.replace('Frozen three-arm Gaussian appearance diagnostic; no held-out RGBs or masks.',
                            'Frozen volume/surface/visibility initialization diagnostic; oracle cameras, no held-out RGBs or masks.')
    runner = runner.replace('83cc4c3e15d8eaa9be9cb11902cc20457554cc3f34955507a8dce474b1206a8d', manifest_hash)
    first = runner.index('if (branches != ')
    last = runner.index('if not torch.cuda.is_available():', first)
    runner = runner[:first] + '''if branches != ["volume_average", "surface_average", "surface_visible"]:
    raise ValueError("Frozen surface comparisons differ")
if any(manifest["branches"][name][key] != manifest["branches"][branches[0]][key]
       for name in branches for key in ("views", "intrinsics")):
    raise ValueError("Surface ablation cameras differ")
with np.load(DATA / "surface_average_init.npz", allow_pickle=False) as a, np.load(DATA / "surface_visible_init.npz", allow_pickle=False) as b:
    if not np.array_equal(a["means"], b["means"]):
        raise ValueError("Color-only contrast surface positions differ")
''' + runner[last:]
    runner = runner.replace('annotated input-center alignment; annotated hull in shared initialization; held-out cameras for rendering only',
                            'annotated input cameras and hull bounds; held-out annotated cameras for rendering only')
    runner = runner.replace('navi_third_appearance_report.json', 'navi_third_surface_report.json')
    directory = ROOT / 'kaggle/navi_third_surface'
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'run.py').write_text(runner, encoding='utf-8')
    metadata = json.loads((ROOT / 'kaggle/navi_third_appearance/kernel-metadata.json').read_text(encoding='utf-8'))
    metadata.update(id='hasnatkhan010/veriview3d-navi-third-surface', title='VeriView3D NAVI Third Surface', dataset_sources=[dataset_id])
    (directory / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(package, indent=2))


if __name__ == '__main__':
    main()
