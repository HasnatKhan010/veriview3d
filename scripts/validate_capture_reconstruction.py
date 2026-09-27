"""Validate photo-only GPU artifacts; report input fit without a quality-pass claim."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from veriview3d.capture_input import load_capture, capture_manifest_hash
from veriview3d.capture_initialization import capture_letterbox, unproject_capture_depth, normalized_capture_bounds, initialize_capture_hull, capture_training_inputs
from veriview3d.capture_reconstruction import file_sha
from veriview3d.approved_masks import load_approved_masks


def validate(capture, output, protocol_path=None, approved_masks_path=None):
    output = Path(output)
    manifest, photos = load_capture(capture)
    report_path = output / 'capture_reconstruction_report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    spec = json.loads((Path(protocol_path) if protocol_path else ROOT / 'benchmarks/capture_reconstruction_v1.json').read_text(encoding='utf-8'))
    if ((spec.get('input_manifest_sha256') and capture_manifest_hash(capture) != spec['input_manifest_sha256']) or report['status'] != 'artifact_produced' or report['quality_status'] != 'unverified' or report['protocol'] != spec or
            report['oracle_masks_or_cameras_used'] is not False or report['heldout_photos_masks_cameras_used'] is not False or
            report['inputs'] != manifest['photos'] or report['input_manifest_sha256'] != capture_manifest_hash(capture) or
            report['verified_vggt_weight_sha256'] != spec['vggt_weight_sha256']):
        raise ValueError('GPU status, protocol or input provenance differs')
    expected = {'checkpoint.pt', 'preview.splat', 'depth_camera.npz', 'initialization.npz'}
    for i in range(1, len(photos) + 1):
        expected |= {f'photo_{i}_mask.png', f'input_{i}_rgb512.png', f'input_{i}_render.png'}
    if set(report['output_file_sha256']) != expected:
        raise ValueError('Output inventory differs')
    for filename, checksum in report['output_file_sha256'].items():
        if file_sha(output / filename) != checksum:
            raise ValueError(f'Output checksum differs: {filename}')
    masks = [np.asarray(Image.open(output / f'photo_{i}_mask.png').convert('L')) > 127 for i in range(1, len(photos) + 1)]
    if spec.get('approved_masks_manifest_sha256'):
        if approved_masks_path is None or report.get('user_approved_masks_used') is not True or report.get('approved_masks_manifest_sha256') != spec['approved_masks_manifest_sha256']:
            raise ValueError('Approved mask provenance missing')
        _, approved = load_approved_masks(approved_masks_path, manifest, capture_manifest_hash(capture), spec['approved_masks_manifest_sha256'])
        for actual, expected_mask in zip(masks, approved): np.testing.assert_array_equal(actual, expected_mask)
    elif approved_masks_path is not None: raise ValueError('Protocol does not declare approved masks')
    boxed = [capture_letterbox(photo, mask) for photo, mask in zip(photos, masks)]
    rgb = np.stack([row[0] for row in boxed])
    masks512 = np.stack([row[1] for row in boxed])
    for i, image in enumerate(rgb, 1):
        np.testing.assert_array_equal(np.asarray(Image.open(output / f'input_{i}_rgb512.png')), image)
    with np.load(output / 'depth_camera.npz', allow_pickle=False) as data:
        depth, confidence, views, k = [data[name].copy() for name in ('depth', 'confidence', 'views', 'intrinsics')]
    np.testing.assert_allclose(views, report['cameras']['raw_world_to_camera'], atol=1e-7)
    np.testing.assert_allclose(k, report['cameras']['raw_intrinsics_518'], atol=1e-7)
    points = unproject_capture_depth(depth, views, k)
    masks518 = np.stack([np.asarray(Image.fromarray(m.astype(np.uint8)).resize((518, 518), Image.Resampling.NEAREST)) > 0 for m in masks512])
    lower, upper, normalized, normalization = normalized_capture_bounds(points, depth, confidence, masks518, views)
    if normalization != report['normalization']:
        raise ValueError('Depth bounds/normalization differs')
    np.testing.assert_allclose(normalized, report['cameras']['normalized_world_to_camera'], atol=1e-7)
    k512 = k.copy()
    k512[:, :2] *= 512 / 518
    np.testing.assert_allclose(k512, report['cameras']['intrinsics_512'], atol=1e-7)
    if 'training_resolution' in spec:
        import hashlib
        training_rgb, training_masks, training_k = capture_training_inputs(photos, masks, k512, spec['training_resolution'])
        if report.get('training_resolution') != spec['training_resolution'] or report.get('saved_render_resolution') != 512:
            raise ValueError('Training or saved-render resolution differs')
        np.testing.assert_array_equal(training_k, report['training_intrinsics'])
        expected_training = [{'rgb': hashlib.sha256(rgb.tobytes()).hexdigest(),
                              'mask': hashlib.sha256(mask.tobytes()).hexdigest()}
                             for rgb, mask in zip(training_rgb, training_masks)]
        if report.get('training_input_sha256') != expected_training:
            raise ValueError('Original-pixel training inputs differ')

    xyz, colors, voxels = initialize_capture_hull(lower, upper, normalized, k512, masks512, rgb,
                                                 resolution=spec['grid_resolution'], seed=spec['seed'])
    if voxels != report['hull_voxels'] or report['gaussian_count'] != 20000:
        raise ValueError('Hull count differs')
    with np.load(output / 'initialization.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(xyz, data['means'])
        np.testing.assert_array_equal(colors, data['colors'])
    import torch
    from veriview3d.capture_reconstruction import export_capture_splat
    saved = torch.load(output / 'checkpoint.pt', map_location='cpu', weights_only=True)
    expected_shapes = {'means': (20000, 3), 'quats': (20000, 4), 'log_scales': (20000, 3),
                       'opacity_logits': (20000,), 'color_logits': (20000, 3)}
    if set(saved) != set(expected_shapes) or any(tuple(saved[name].shape) != shape for name, shape in expected_shapes.items()):
        raise ValueError('Checkpoint tensor shapes differ')
    import tempfile
    with tempfile.TemporaryDirectory() as temporary:
        exported = Path(temporary) / 'check.splat'
        export_capture_splat(saved, exported)
        exact_export = file_sha(exported) == file_sha(output / 'preview.splat')
        dtype = np.dtype([('xyz', '<f4', (3,)), ('scale', '<f4', (3,)), ('rgba', 'u1', (4,)), ('rotation', 'u1', (4,))])
        original = np.sort(np.fromfile(output / 'preview.splat', dtype=dtype), order='xyz')
        recreated = np.sort(np.fromfile(exported, dtype=dtype), order='xyz')
        if len(original) != 20000 or len(recreated) != 20000:
            raise ValueError('Splat record count differs')
        # Record ordering uses scale*opacity and can differ at tied float priorities.
        # Torch 2.10 (GPU host) versus 2.14 (local CPU) exp differed by one float32 ULP.
        # Require exact geometry/color/rotation and bound only that numerical operation.
        for name in ('xyz', 'rgba', 'rotation'):
            np.testing.assert_array_equal(original[name], recreated[name])
        np.testing.assert_array_max_ulp(original['scale'], recreated['scale'], maxulp=2)
        max_scale_ulps = int(np.max(np.abs(original['scale'].copy().view(np.uint32).astype(np.int64) - recreated['scale'].copy().view(np.uint32).astype(np.int64))))
    input_fit = []
    for i, (image, mask) in enumerate(zip(rgb, masks512), 1):
        rgba = np.asarray(Image.open(output / f'input_{i}_render.png').convert('RGBA'), dtype=np.float64) / 255
        if rgba.shape != (512, 512, 4):
            raise ValueError('Unexpected input render dimensions')
        prediction = np.clip(rgba[..., :3] + 1 - rgba[..., 3:4], 0, 1)
        target = image.astype(np.float64) / 255 * mask[..., None] + (~mask)[..., None]
        mse = float(np.mean((prediction - target) ** 2))
        union = np.count_nonzero(mask | (rgba[..., 3] >= .5))
        input_fit.append({'input_index': i, 'training_view_psnr_db': float(-10 * np.log10(max(mse, 1e-12))),
                          'training_view_silhouette_iou': float(np.count_nonzero(mask & (rgba[..., 3] >= .5)) / union)})
    return {'status': 'verified_saved_artifacts', 'quality_status': 'unverified', 'input_manifest_sha256': capture_manifest_hash(capture),
            'gpu_report_sha256': file_sha(report_path), 'files_checked': len(expected), 'hull_voxels': voxels,
            'gaussian_count': 20000, 'training_input_fit': input_fit,
            'splat_validation': {'original_bytes_match_gpu_hash': True, 'local_reexport_byte_identical': exact_export,
                                 'canonical_centers_colors_rotations_exact': True, 'max_scale_float32_ulps': max_scale_ulps,
                                 'scale_tolerance_ulps': 2, 'gpu_torch_version': report['torch_version'], 'local_torch_version': torch.__version__},
            'caveat': 'Recomputed normalization/initialization with the same CPU helpers; not an independent algorithm audit. Input fit is not unseen-view quality.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--approved-masks', type=Path)
    args = parser.parse_args()
    result = validate(args.capture, args.output, args.protocol, args.approved_masks)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2, allow_nan=False))
