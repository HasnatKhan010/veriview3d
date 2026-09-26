"""Render the unchanged photo-only checkpoint at evaluation-only aligned cameras."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ['MAX_JOBS'] = '1'
os.environ['TORCH_CUDA_ARCH_LIST'] = '7.5'
import numpy as np
from PIL import Image
import torch

started = time.perf_counter()
expected_manifest = 'e7754b130c03dd9763362251de7d15aaf5e068e1097b7d5503e336615e8bf324'
paths = list(Path('/kaggle/input').rglob('manifest.json'))
if len(paths) != 1 or hashlib.sha256(paths[0].read_bytes()).hexdigest() != expected_manifest:
    raise ValueError('Frozen render manifest differs')
data = paths[0].parent
manifest = json.loads(paths[0].read_bytes())
spec = manifest['protocol']
files = {p.relative_to(data).as_posix() for p in data.rglob('*') if p.is_file()}
if files not in ({'manifest.json', 'checkpoint.pt'}, {'manifest.json', 'checkpoint.pt', 'dataset-metadata.json'}):
    raise ValueError('Unexpected render input files')
if (manifest['reserved_rgb_masks_packaged'] is not False or spec['checkpoint_modified'] is not False or
        [row['frame_id'] for row in manifest['render_cameras']] != spec['heldout_ids'] or
        manifest['alignment']['heldout_used_for_fit'] is not False):
    raise ValueError('Evaluation contract differs')
checkpoint_hash = hashlib.sha256((data / 'checkpoint.pt').read_bytes()).hexdigest()
if checkpoint_hash != spec['checkpoint_sha256'] or checkpoint_hash != manifest['file_sha256']['checkpoint.pt']:
    raise ValueError('Checkpoint differs')
if not torch.cuda.is_available():
    raise RuntimeError('CUDA required')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gsplat==1.3.0'], check=True)
from gsplat import rasterization
saved = torch.load(data / 'checkpoint.pt', map_location='cpu', weights_only=True)
shapes = {'means': (20000, 3), 'quats': (20000, 4), 'log_scales': (20000, 3), 'opacity_logits': (20000,), 'color_logits': (20000, 3)}
if set(saved) != set(shapes) or any(tuple(saved[k].shape) != shape or not torch.isfinite(saved[k]).all() for k, shape in shapes.items()):
    raise ValueError('Invalid frozen checkpoint')
parameters = {k: v.cuda() for k, v in saved.items()}
output = Path('/kaggle/working')
render_dir = output / 'renders'
render_dir.mkdir(exist_ok=True)
hashes = {}
with torch.inference_mode():
    for row in manifest['render_cameras']:
        view, k = np.asarray(row['view']), np.asarray(row['intrinsic'])
        if view.shape != (4, 4) or k.shape != (3, 3) or not np.isfinite(view).all() or not np.isfinite(k).all():
            raise ValueError('Invalid reserved camera')
        rgb, alpha, _ = rasterization(means=parameters['means'], quats=parameters['quats'], scales=parameters['log_scales'].exp(),
                                     opacities=parameters['opacity_logits'].sigmoid(), colors=parameters['color_logits'].sigmoid(),
                                     viewmats=torch.tensor(view[None], dtype=torch.float32, device='cuda'),
                                     Ks=torch.tensor(k[None], dtype=torch.float32, device='cuda'), width=512, height=512, packed=True)
        rgba = torch.cat((rgb[0], alpha[0]), -1).cpu().numpy()
        if not np.isfinite(rgba).all():
            raise ValueError('Nonfinite reserved render')
        path = render_dir / f'r_{row["frame_id"]:03}.png'
        Image.fromarray(np.rint(np.clip(rgba, 0, 1) * 255).astype(np.uint8)).save(path)
        hashes[path.relative_to(output).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
if hashlib.sha256((data / 'checkpoint.pt').read_bytes()).hexdigest() != checkpoint_hash:
    raise ValueError('Checkpoint changed during evaluation')
report = {'status': 'ok', 'manifest_sha256': expected_manifest, 'protocol_sha256': manifest['protocol_sha256'],
          'checkpoint_sha256': checkpoint_hash, 'checkpoint_modified': False, 'training_performed': False,
          'reserved_rgb_masks_packaged': False, 'heldout_ids': spec['heldout_ids'], 'alignment': manifest['alignment'],
          'output_file_sha256': hashes, 'gpu': torch.cuda.get_device_name(0), 'torch_version': torch.__version__,
          'gsplat_version': '1.3.0', 'seconds': round(time.perf_counter() - started, 3)}
(output / 'photo_only_reserved_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2))
