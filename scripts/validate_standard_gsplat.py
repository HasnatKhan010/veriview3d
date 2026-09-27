"""Independently check source files, checkpoint exports, and every reserved render."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import numpy as np
from PIL import Image


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_camera_model(path):
    models = {}
    with path.open('rb') as stream:
        count, = struct.unpack('<Q', stream.read(8))
        for _ in range(count):
            cid, kind, width, height = struct.unpack('<iiQQ', stream.read(24))
            if kind not in (0, 1):
                raise ValueError('This independent checker requires undistorted pinhole cameras')
            parameters = struct.unpack('<'+'d'*(3 if kind == 0 else 4), stream.read(24 if kind == 0 else 32))
            fx, fy, cx, cy = (parameters[0], *parameters) if kind == 0 else parameters
            models[cid] = (width, height, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]))
    return models


def read_camera_poses(path):
    result = {}
    with path.open('rb') as stream:
        count, = struct.unpack('<Q', stream.read(8))
        for _ in range(count):
            values = struct.unpack('<i7di', stream.read(64))
            _, w, x, y, z, tx, ty, tz, cid = values
            norm = np.linalg.norm([w, x, y, z])
            if abs(norm-1) > 1e-5:
                raise ValueError('Invalid COLMAP pose quaternion')
            rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                                 [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                                 [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
            name = bytearray()
            while True:
                byte = stream.read(1)
                if not byte:
                    raise ValueError('Truncated COLMAP name')
                if byte == b'\0':
                    break
                name.extend(byte)
            points, = struct.unpack('<Q', stream.read(8))
            stream.seek(points*24, 1)
            camera = np.eye(4)
            camera[:3, :3] = rotation.T
            camera[:3, 3] = -rotation.T @ [tx, ty, tz]
            result[name.decode()] = (cid, camera)
    return result


def read_initial_points(path):
    positions, colors = [], []
    with path.open('rb') as stream:
        count, = struct.unpack('<Q', stream.read(8))
        for _ in range(count):
            values = struct.unpack('<Q3d3Bd', stream.read(43))
            positions.append(values[1:4])
            colors.append(values[4:7])
            observations, = struct.unpack('<Q', stream.read(8))
            stream.seek(observations*8, 1)
    return np.asarray(positions, np.float32), np.asarray(colors, np.uint8)


def validate(output, source, report_path):
    output, source = Path(output), Path(source)
    record = json.loads((output/'standard_gsplat_report.json').read_text())
    if record['state'] != 'completed':
        raise ValueError('Remote training did not complete; inspect its failure report/log')
    for relative, expected in record['artifacts'].items():
        path = output/relative
        if path.stat().st_size != expected['bytes'] or sha(path) != expected['sha256']:
            raise ValueError(f'Saved artifact differs: {relative}')
    for relative, expected in record['input_files'].items():
        path = source/relative
        if path.stat().st_size != expected['bytes'] or sha(path) != expected['sha256']:
            raise ValueError(f'Independent official source differs: {relative}')
    names = sorted(path.name for path in (source/'images').glob('*.jpg'))
    train = [name for index, name in enumerate(names) if index%8 != 0]
    heldout = [name for index, name in enumerate(names) if index%8 == 0]
    if names != sorted(record['train_names'] + record['heldout_names']) or len(names) != 301:
        raise ValueError('Capture membership differs')
    if train != record['train_names'] or heldout != record['heldout_names']:
        raise ValueError('Supervision split differs')
    saved = np.load(output/'cameras_initialization.npz', allow_pickle=False)
    if saved['image_names'].tolist() != names:
        raise ValueError('Saved camera names differ')
    np.testing.assert_array_equal(saved['train_indices'], [i for i in range(301) if i % 8])
    np.testing.assert_array_equal(saved['heldout_indices'], list(range(0, 301, 8)))
    models = read_camera_model(source/'sparse/0/cameras.bin')
    poses = read_camera_poses(source/'sparse/0/images.bin')
    normalization = saved['normalization']
    for index, name in enumerate(names):
        cid, camera = poses[name]
        if saved['camera_ids'][index] != cid:
            raise ValueError('Saved camera identity differs')
        normalized = normalization @ camera
        normalized[:3, :3] /= np.linalg.norm(normalized[0, :3])
        np.testing.assert_allclose(normalized, saved['camtoworlds'][index], atol=2e-5, rtol=2e-5)
        width, height, intrinsic = models[cid]
        intrinsic = intrinsic.copy()
        actual = Image.open(source/'images'/name).size
        intrinsic[0] *= actual[0]/width
        intrinsic[1] *= actual[1]/height
        np.testing.assert_allclose(intrinsic, saved['Ks'][index], atol=1e-5, rtol=1e-5)
    original_points, original_colors = read_initial_points(source/'sparse/0/points3D.bin')
    expected_points = original_points @ normalization[:3,:3].T + normalization[:3,3]
    np.testing.assert_allclose(expected_points, saved['points'], atol=2e-5, rtol=2e-5)
    np.testing.assert_array_equal(original_colors, saved['points_rgb'])
    # Do not rely solely on the export manifest. Check all native PLY coefficients
    # directly against the saved checkpoint, using the original channel order.
    import torch
    checkpoint = torch.load(output/'fit/ckpts/ckpt_29999_rank0.pt', map_location='cpu', weights_only=True)
    values = {key: tensor.numpy() for key, tensor in checkpoint['splats'].items()}
    count = len(values['means'])
    if checkpoint['step'] != 29999:
        raise ValueError('Checkpoint step differs')
    native = output/'assets/model-sh3.ply'
    with native.open('rb') as stream:
        header = []
        for _ in range(100):
            line = stream.readline()
            header.append(line)
            if line == b'end_header\n':
                break
        else:
            raise ValueError('Native PLY header malformed')
        if f'element vertex {count}\n'.encode() not in header:
            raise ValueError('Native PLY vertex count differs')
        rows = np.frombuffer(stream.read(), dtype='<f4').reshape(count, 62)
    np.testing.assert_array_equal(rows[:, :3], values['means'])
    np.testing.assert_array_equal(rows[:, 6:9], values['sh0'][:, 0])
    np.testing.assert_array_equal(rows[:, 9:54], values['shN'].transpose(0, 2, 1).reshape(count, 45))
    np.testing.assert_array_equal(rows[:, 54], values['opacities'])
    np.testing.assert_array_equal(rows[:, 55:58], values['scales'])
    np.testing.assert_allclose(rows[:, 58:62], values['quats']/np.linalg.norm(values['quats'], axis=1, keepdims=True), atol=1e-6)
    scores = []
    for index, name in enumerate(heldout):
        image = np.asarray(Image.open(output/f'fit/renders/verified_{index:04d}.png').convert('RGB'))
        expected = np.asarray(Image.open(source/'images'/name).convert('RGB'))
        h, w = expected.shape[:2]
        if image.shape != (h, 2*w, 3):
            raise ValueError('Reserved comparison dimensions differ')
        if np.abs(image[:, :w].astype(int)-expected.astype(int)).max() > 1:
            raise ValueError(f'Reserved reference pixels differ: {name}')
        mse = np.mean((image[:, w:].astype(np.float64)/255-expected.astype(np.float64)/255)**2)
        psnr = -10*math.log10(max(mse, 1e-20))
        scores.append({'name': name, 'psnr_uint8_db': psnr})
    mean = float(np.mean([row['psnr_uint8_db'] for row in scores]))
    official = record['metrics_exact_checkpoint']['psnr']
    if abs(mean-official) > .15:
        raise ValueError('Independent PSNR differs beyond PNG quantization tolerance')
    result = {'artifact_integrity': 'passed', 'source_files_checked': len(record['input_files']),
              'reserved_rgb_views_checked': len(scores), 'saved_cameras_checked': len(names),
              'initial_sfm_points_checked': len(original_points),
              'native_sh_checkpoint_match': True, 'gaussian_count': count,
              'mean_uint8_psnr_db': mean, 'trainer_float_psnr_db': official,
              'per_view': scores, 'quality_status': 'unverified_pending_actual_viewer_and_visual_review',
              'limits': record['limitations']}
    Path(report_path).write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in result.items() if key != 'per_view'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    validate(args.output, args.source, args.report)
