"""Package the trained snapshot in standard 3DGS PLY layout for SPZ conversion."""
import hashlib
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def export():
    with np.load('model.npz') as model:
        n = len(model['means'])
        xyz = model['means']
        sh = model['shN'].transpose(0, 2, 1).reshape(n, 24)
        rot = model['quats']
        rot /= np.linalg.norm(rot, axis=1, keepdims=True)
        columns = [xyz, np.zeros_like(xyz), model['sh0'][:, 0], sh,
                   model['opacities'][:, None], model['scales'], rot]
        values = np.ascontiguousarray(np.column_stack(columns), dtype='<f4')
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite model')
    fields = ['x','y','z','nx','ny','nz']
    for key, count in [('f_dc',3), ('f_rest',24), ('opacity',1), ('scale',3), ('rot',4)]:
        fields.extend([f'{key}_{j}' if count > 1 else key for j in range(count)])
    vertices = values.view([(s, '<f4') for s in fields]).ravel()
    PlyData([PlyElement.describe(vertices, 'vertex')], byte_order='<').write('bonsai.ply')
    print(n, hashlib.sha256(Path('bonsai.ply').read_bytes()).hexdigest())


if __name__ == '__main__':
    export()
