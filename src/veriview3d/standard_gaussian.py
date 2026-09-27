"""Export the established gsplat trainer's schema without discarding native SH."""
from pathlib import Path
import hashlib
import numpy as np

SH_C0 = 0.28209479177387814
SPLAT_DTYPE = np.dtype([
    ('xyz', '<f4', (3,)), ('scale', '<f4', (3,)),
    ('rgba', 'u1', (4,)), ('rotation_wxyz', 'u1', (4,)),
])


def validate_splats(values):
    required = ('means', 'scales', 'quats', 'opacities', 'sh0', 'shN')
    if set(values) != set(required):
        raise ValueError('Expected the standard gsplat SH parameter schema')
    arrays = {key: np.asarray(values[key], dtype=np.float32) for key in required}
    count = len(arrays['means'])
    if count == 0:
        raise ValueError('Empty Gaussian model')
    shapes = {'means': (count, 3), 'scales': (count, 3), 'quats': (count, 4),
              'opacities': (count,), 'sh0': (count, 1, 3)}
    for key, shape in shapes.items():
        if arrays[key].shape != shape:
            raise ValueError(f'Unexpected {key} shape')
    if arrays['shN'].shape != (count, 15, 3):
        raise ValueError('This exporter requires degree-three spherical harmonics')
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError('Nonfinite Gaussian parameters')
    with np.errstate(over='ignore', under='ignore'):
        scales = np.exp(arrays['scales'])
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError('Unrepresentable Gaussian scales')
    norms = np.linalg.norm(arrays['quats'], axis=1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError('Zero Gaussian quaternion')
    return arrays, scales, arrays['quats'] / norms


def export_splats(values, destination):
    """Native SH PLY plus a separately labelled DC-only 32-byte viewer preview."""
    arrays, scales, rotation = validate_splats(values)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    count = len(arrays['means'])
    properties = (['x', 'y', 'z', 'nx', 'ny', 'nz'] +
                  [f'f_dc_{i}' for i in range(3)] +
                  [f'f_rest_{i}' for i in range(45)] + ['opacity'] +
                  [f'scale_{i}' for i in range(3)] + [f'rot_{i}' for i in range(4)])
    # Original 3DGS PLY convention: channel-major SH coefficients, log scales,
    # opacity logits, and normalized WXYZ quaternion.
    rows = np.column_stack((arrays['means'], np.zeros((count, 3), np.float32),
                            arrays['sh0'][:, 0],
                            arrays['shN'].transpose(0, 2, 1).reshape(count, 45),
                            arrays['opacities'], arrays['scales'], rotation))
    native = destination / 'model-sh3.ply'
    header = ('ply\nformat binary_little_endian 1.0\n' +
              f'element vertex {count}\n' +
              ''.join(f'property float {name}\n' for name in properties) + 'end_header\n')
    with native.open('wb') as stream:
        stream.write(header.encode('ascii'))
        stream.write(rows.astype('<f4').tobytes())
    opacity = 1 / (1 + np.exp(-np.clip(arrays['opacities'], -80, 80)))
    colors = np.clip(SH_C0 * arrays['sh0'][:, 0] + 0.5, 0, 1)
    priority = np.prod(scales.astype(np.float64), axis=1) * opacity
    indices = np.argsort(priority, kind='stable')[::-1]
    records = np.empty(count, dtype=SPLAT_DTYPE)
    records['xyz'] = arrays['means'][indices]
    records['scale'] = scales[indices]
    records['rgba'] = np.rint(np.column_stack((colors[indices], opacity[indices])) * 255).astype('u1')
    records['rotation_wxyz'] = np.clip(rotation[indices] * 128 + 128, 0, 255).astype('u1')
    preview = destination / 'preview-dc.splat'
    records.tofile(preview)
    if preview.stat().st_size != count * 32:
        raise ValueError('Splat record byte count differs')
    return {'gaussian_count': count, 'native_sh_degree': 3,
            'native_format': '3DGS binary PLY, full degree-three SH',
            'preview_limitation': 'DC colour only; the antimatter15 viewer does not display higher SH terms',
            'files': {p.name: {'bytes': p.stat().st_size,
                             'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                      for p in (native, preview)}}
