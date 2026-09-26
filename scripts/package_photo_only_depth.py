"""Freeze input-only depth initialization arms and rendering-only evaluation cameras."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from veriview3d.depth_initialization import sample_foreground_depth, projected_average_colors, DepthSamplingError
from evaluate_navi_third_mask_hull import letterbox_mask
from package_navi_third_appearance import protocol_sha


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-workspace', type=Path, required=True)
    parser.add_argument('--version', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    source = args.source_workspace / 'results/navi_third/photo_only_gpu_v1'
    evaluation = args.source_workspace / 'data/photo_only_reserved_upload/manifest.json'
    output = args.source_workspace / ('data/photo_only_depth_upload' if args.version == 1 else 'data/photo_only_depth_upload_v2')
    spec_path = ROOT / f'benchmarks/photo_only_depth_v{args.version}.json'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    if (sha(source / 'capture_reconstruction_report.json') != spec['source_inference_report_sha256'] or
            sha(evaluation) != spec['source_evaluation_manifest_sha256']):
        raise ValueError('Frozen inference or evaluation package differs')
    run = json.loads((source / 'capture_reconstruction_report.json').read_text(encoding='utf-8'))
    eval_manifest = json.loads(evaluation.read_text(encoding='utf-8'))
    if (run['status'] != 'artifact_produced' or run['oracle_masks_or_cameras_used'] or run['heldout_photos_masks_cameras_used'] or
            len(run['inputs']) != 4 or eval_manifest['reserved_rgb_masks_packaged'] is not False or
            eval_manifest['alignment']['heldout_used_for_fit'] is not False or
            eval_manifest['alignment']['fit_input_ids'] != spec['four_input_ids'] or
            [row['frame_id'] for row in eval_manifest['render_cameras']] != spec['eight_heldout_ids']):
        raise ValueError('Frozen inference-only or evaluation-only contract differs')
    for name, expected in run['output_file_sha256'].items():
        if sha(source / name) != expected:
            raise ValueError(f'Frozen inference artifact differs: {name}')
    views = np.asarray(run['cameras']['normalized_world_to_camera'])
    intrinsics = np.asarray(run['cameras']['intrinsics_512'])
    rgb = np.stack([np.asarray(Image.open(source / f'input_{i}_rgb512.png').convert('RGB')) for i in range(1, 5)])
    masks = np.stack([letterbox_mask(source / f'photo_{i}_mask.png', (row['width'], row['height'])) for i, row in enumerate(run['inputs'], 1)])
    with np.load(source / 'depth_camera.npz', allow_pickle=False) as prediction:
        if (not np.array_equal(prediction['views'], np.asarray(run['cameras']['raw_world_to_camera'])) or
                not np.array_equal(prediction['intrinsics'], np.asarray(run['cameras']['raw_intrinsics_518']))):
            raise ValueError('Saved depth cameras differ from frozen report')
        try:
            xyz, average, direct, sampling = sample_foreground_depth(prediction['depth'], prediction['confidence'], prediction['views'],
                                                                   prediction['intrinsics'], views, intrinsics, masks, rgb, run['normalization'],
                                                                   count=spec['gaussian_count'], seed=spec['seed'],
                                                                   confidence_rule=spec.get('depth_confidence_rule', 'frozen_pooled_median'))
        except DepthSamplingError as error:
            failure = {'status': 'failed_input_preflight', 'gpu_submitted': False, 'protocol': f'benchmarks/photo_only_depth_v{args.version}.json',
                       'protocol_sha256': protocol_sha(spec_path), 'source_inference_report_sha256': spec['source_inference_report_sha256'],
                       'diagnostic': error.diagnostic, 'error': str(error),
                       'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                       'scope': 'Input-only eligibility failure under declared confidence rule. No candidate held-out scores observed and no fallback applied.'}
            destination = args.source_workspace / f'results/navi_third/photo_only_depth_preflight_v{args.version}.json'
            destination.write_text(json.dumps(failure, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            print(json.dumps(failure, indent=2))
            raise
    # Verify the geometry contrast retains the original color rule exactly.
    with np.load(source / 'initialization.npz', allow_pickle=False) as original:
        if not np.array_equal(projected_average_colors(original['means'], views, intrinsics, masks, rgb), original['colors']):
            raise ValueError('Original hull color averaging did not reproduce exactly')
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / 'initialization.npz', output / 'hull_init.npz')
    np.savez(output / 'depth_average_init.npz', means=xyz, colors=average)
    np.savez(output / 'depth_source_init.npz', means=xyz, colors=direct)
    filenames = ['hull_init.npz', 'depth_average_init.npz', 'depth_source_init.npz']
    for index, frame in enumerate(spec['four_input_ids']):
        name = f'input_{frame:03}.png'
        Image.fromarray(np.dstack((rgb[index], masks[index].astype(np.uint8) * 255))).save(output / name)
        filenames.append(name)
    manifest = {'protocol': spec, 'protocol_sha256': protocol_sha(spec_path), 'input_ids': spec['four_input_ids'],
                'heldout_ids': spec['eight_heldout_ids'], 'heldout_rgb_masks_packaged': False,
                'heldout_render_cameras': eval_manifest['render_cameras'], 'evaluation_only_alignment': eval_manifest['alignment'],
                'branches': {name: {'initialization': init, 'views': views.tolist(), 'intrinsics': intrinsics.tolist()}
                             for name, init in zip(spec['branches'], filenames[:3])},
                'depth_sampling': sampling, 'depth_positions_sha256': hashlib.sha256(xyz.tobytes()).hexdigest(),
                'file_sha256': {name: sha(output / name) for name in filenames}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    dataset_id = f'hasnatkhan010/veriview3d-photo-only-depth-v{args.version}'
    (output / 'dataset-metadata.json').write_text(json.dumps({'title': f'VeriView3D Photo Only Depth V{args.version}', 'id': dataset_id,
                                                           'licenses': [{'name': 'other'}],
                                                           'description': 'Private research-only derived NAVI input package. No reserved RGB or masks; no redistribution rights asserted.'}, indent=2), encoding='utf-8')
    expected_files = set(filenames) | {'manifest.json', 'dataset-metadata.json'}
    if {p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()} != expected_files:
        raise ValueError('Unexpected GPU input files')
    package = {'dataset_id': dataset_id, 'manifest_sha256': sha(output / 'manifest.json'), 'protocol_sha256': protocol_sha(spec_path),
               'file_sha256': manifest['file_sha256'], 'depth_sampling': sampling, 'depth_positions_sha256': manifest['depth_positions_sha256']}
    (ROOT / f'benchmarks/photo_only_depth_package_v{args.version}.json').write_text(json.dumps(package, indent=2) + '\n', encoding='utf-8')
    runner = (ROOT / 'kaggle/navi_third_appearance/run.py').read_text(encoding='utf-8')
    runner = runner.replace('Frozen three-arm Gaussian appearance diagnostic; no held-out RGBs or masks.',
                            'Frozen input-only depth initialization comparison; evaluation cameras only, no reserved RGB/masks.')
    runner = runner.replace('83cc4c3e15d8eaa9be9cb11902cc20457554cc3f34955507a8dce474b1206a8d', package['manifest_sha256'])
    first = runner.index('if (branches != ')
    last = runner.index('if not torch.cuda.is_available():', first)
    runner = runner[:first] + '''if branches != ["hull_average", "depth_average", "depth_source"]:
    raise ValueError("Frozen depth comparisons differ")
if spec["oracle_geometry_masks_cameras_used_for_initialization_or_training"] is not False:
    raise ValueError("Oracle inference inputs forbidden")
if any(manifest["branches"][name][key] != manifest["branches"][branches[0]][key]
       for name in branches for key in ("views", "intrinsics")):
    raise ValueError("Depth ablation training cameras differ")
with np.load(DATA / "depth_average_init.npz", allow_pickle=False) as a, np.load(DATA / "depth_source_init.npz", allow_pickle=False) as b:
    if not np.array_equal(a["means"], b["means"]):
        raise ValueError("Color-only contrast depth positions differ")
''' + runner[last:]
    runner = runner.replace('annotated input-center alignment; annotated hull in shared initialization; held-out cameras for rendering only',
                            'evaluation-only input-center Sim(3) to transform reserved render cameras; no annotated geometry, masks or cameras for initialization/training')
    runner = runner.replace('"oracle_assistance":', '"initialization_training_oracle_inputs_used": False, "evaluation_only_alignment": manifest["evaluation_only_alignment"], "oracle_assistance":')
    runner = runner.replace('navi_third_appearance_report.json', 'photo_only_depth_report.json')
    directory = ROOT / ('kaggle/photo_only_depth' if args.version == 1 else 'kaggle/photo_only_depth_v2')
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'run.py').write_text(runner, encoding='utf-8')
    metadata = json.loads((ROOT / 'kaggle/navi_third_appearance/kernel-metadata.json').read_text(encoding='utf-8'))
    metadata.update(id=f'hasnatkhan010/veriview3d-depth-initialization-trial-v{args.version}', title=f'VeriView3D Depth Initialization Trial V{args.version}', dataset_sources=[dataset_id])
    (directory / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(package, indent=2))


if __name__ == '__main__':
    main()
