"""Fixed center-point SAM 2.1 tiny pilot, without reference masks or cameras."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlretrieve
import zipfile

import numpy as np
from PIL import Image
import torch

COMMIT = '2b90b9f5ceec907a1c18123530e92e794ad901a4'
CHECKPOINT = 'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt'
CONFIG = 'configs/sam2.1/sam2.1_hiera_t.yaml'
WORK = Path('/kaggle/working')
TEMP = Path('/kaggle/temp/veriview3d_sam2')
TEMP.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
matches = list(Path('/kaggle/input').rglob('foreground_manifest.json'))
if len(matches) != 1:
    raise ValueError('Expected exactly one foreground input package')
DATA = matches[0].parent
manifest = json.loads(matches[0].read_text())
prompt_mode = manifest.get('prompt_mode', 'center')
if prompt_mode not in ('center', 'box'):
    raise ValueError('Unknown prompt mode')
expected_ids = [('rhino', i) for i in (6, 13, 14, 22)] + [('paperweight', i) for i in (0, 11, 15, 13)]
if (manifest['schema'] != 'veriview3d.foreground.v1' or
        [(row['scene'], row['frame_id']) for row in manifest['frames']] != expected_ids or
        any(manifest[key] is not False for key in ('reference_masks_packaged', 'cameras_packaged', 'heldout_images_packaged'))):
    raise ValueError('Input package differs from frozen pilot')
expected_files = {row['file'] for row in manifest['frames']} | {'foreground_manifest.json'}
if {path.relative_to(DATA).as_posix() for path in DATA.rglob('*') if path.is_file()} != expected_files:
    raise ValueError('Extra files in GPU input package')
for row in manifest['frames']:
    if hashlib.sha256((DATA / row['file']).read_bytes()).hexdigest() != row['sha256']:
        raise ValueError('Input image checksum mismatch')
if not torch.cuda.is_available():
    raise RuntimeError('CUDA GPU required')
torch.manual_seed(2026)
np.random.seed(2026)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'hydra-core==1.3.2', 'iopath==0.1.10'], check=True)
archive_path = TEMP / 'sam2.zip'
urlretrieve(f'https://github.com/facebookresearch/sam2/archive/{COMMIT}.zip', archive_path)
with zipfile.ZipFile(archive_path) as archive:
    archive.extractall(TEMP)
sys.path.insert(0, str(TEMP / f'sam2-{COMMIT}'))
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

checkpoint = TEMP / 'sam2.1_hiera_tiny.pt'
urlretrieve(CHECKPOINT, checkpoint)
if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != '7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69':
    raise ValueError('Checkpoint differs from first frozen pilot')
predictor = SAM2ImagePredictor(build_sam2(CONFIG, str(checkpoint), device='cuda', apply_postprocessing=False),
                               max_hole_area=0, max_sprinkle_area=0)
torch.cuda.reset_peak_memory_stats(0)
rows = []
for row in manifest['frames']:
    with Image.open(DATA / row['file']) as image:
        rgb = np.asarray(image.convert('RGB'))
    height, width = rgb.shape[:2]
    if [width, height] != row['size'] or max(width, height) > 1024:
        raise ValueError('Input dimensions differ')
    point = np.array([[(width - 1) / 2, (height - 1) / 2]], dtype=np.float32)
    beginning = time.perf_counter()
    with torch.inference_mode():
        predictor.set_image(rgb)
        if prompt_mode == 'center':
            masks, scores, _ = predictor.predict(point_coords=point, point_labels=np.array([1]), multimask_output=True)
        else:
            box = np.asarray(row['box_xyxy'], dtype=np.float32)
            if box.shape != (4,) or not np.isfinite(box).all() or not (0 <= box[0] < box[2] < width and 0 <= box[1] < box[3] < height):
                raise ValueError('Invalid box prompt')
            masks, scores, _ = predictor.predict(box=box, multimask_output=False)
    torch.cuda.synchronize()
    if not np.isfinite(scores).all() or masks.shape[1:] != (height, width):
        raise ValueError('Invalid predicted mask or score')
    chosen = int(np.argmax(scores))
    mask = masks[chosen].astype(bool)
    output_name = f"{row['scene']}_{row['frame_id']:03}_mask.png"
    Image.fromarray(mask.astype(np.uint8) * 255).save(WORK / output_name)
    rows.append({**row, 'mask_file': output_name,
                 'mask_sha256': hashlib.sha256((WORK / output_name).read_bytes()).hexdigest(),
                 'positive_point_xy': point[0].tolist() if prompt_mode == 'center' else None, 'candidate_scores': scores.tolist(),
                 'chosen_candidate': chosen, 'predicted_iou_score': float(scores[chosen]),
                 'foreground_fraction': float(mask.mean()), 'inference_seconds': round(time.perf_counter() - beginning, 3)})
    print(json.dumps({'scene': row['scene'], 'frame': row['frame_id'], 'predicted_iou': float(scores[chosen])}), flush=True)
report = {'status': 'ok', 'prompt_mode': prompt_mode, 'sam2_source_commit': COMMIT, 'checkpoint_url': CHECKPOINT,
          'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
          'model_config': CONFIG, 'precision': 'float32', 'reference_masks_used': False,
          'cameras_used': False, 'heldout_images_used': False, 'seed': 2026,
          'gpu': torch.cuda.get_device_name(0), 'torch_version': torch.__version__,
          'total_seconds': round(time.perf_counter() - started, 3),
          'peak_pytorch_allocated_vram_gb': round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
          'frames': rows}
(WORK / 'foreground_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print(json.dumps({key: value for key, value in report.items() if key != 'frames'}, indent=2), flush=True)
