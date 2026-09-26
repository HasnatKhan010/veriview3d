"""Package a frozen checkpoint with evaluation-only aligned reserved cameras."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from veriview3d.evaluation_alignment import camera_in_source_coordinates
from evaluate_navi_points import camera_centers, fit_similarity
from evaluate_navi_third_mask_hull import camera
from package_navi_third_appearance import protocol_sha


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-workspace', type=Path, required=True)
    args = parser.parse_args()
    spec_path = ROOT / 'benchmarks/photo_only_reserved_v1.json'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    split = json.loads((ROOT / spec['split']).read_text(encoding='utf-8'))
    source = args.source_workspace / 'results/navi_third/photo_only_gpu_v1'
    run_path = source / 'capture_reconstruction_report.json'
    if sha(run_path) != spec['inference_report_sha256'] or sha(source / 'checkpoint.pt') != spec['checkpoint_sha256']:
        raise ValueError('Frozen inference report or checkpoint differs')
    run = json.loads(run_path.read_text(encoding='utf-8'))
    if (run['status'] != 'artifact_produced' or run['oracle_masks_or_cameras_used'] or
            run['heldout_photos_masks_cameras_used'] or run['gaussian_count'] != spec['gaussian_count'] or
            split['input_ids'] != spec['input_ids'] or split['heldout_ids'] != spec['heldout_ids']):
        raise ValueError('Inference or split contract differs')
    annotations = args.source_workspace / 'data/navi_third' / split['object_id'] / split['scene'] / 'annotations.json'
    if sha(annotations) != split['annotation_sha256']:
        raise ValueError('Frozen source annotations differ')
    rows = {int(Path(row['filename']).stem): row for row in json.loads(annotations.read_text(encoding='utf-8'))}
    predicted = camera_centers(np.asarray(run['cameras']['normalized_world_to_camera']))
    annotated = camera_centers(np.stack([camera(rows[i])[0] for i in spec['input_ids']]))
    if predicted.shape != (4, 3) or np.linalg.matrix_rank(predicted - predicted.mean(0)) < 2:
        raise ValueError('Degenerate four-input camera alignment')
    scale, rotation, p, t = fit_similarity(predicted, annotated)
    aligned = scale * (predicted - p) @ rotation + t
    alignment = {'scale': scale, 'row_rotation': rotation.tolist(), 'source_mean': p.tolist(),
                 'target_mean': t.tolist(), 'input_center_rms': float(np.sqrt(np.mean(np.sum((aligned - annotated) ** 2, axis=1)))),
                 'fit_input_ids': spec['input_ids'], 'heldout_used_for_fit': False}
    cameras = []
    for i in spec['heldout_ids']:
        view, k = camera(rows[i])
        cameras.append({'frame_id': i, 'view': camera_in_source_coordinates(view, scale, rotation, p, t).tolist(), 'intrinsic': k.tolist()})
    output = args.source_workspace / 'data/photo_only_reserved_upload'
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / 'checkpoint.pt', output / 'checkpoint.pt')
    manifest = {'protocol': spec, 'protocol_sha256': protocol_sha(spec_path), 'alignment': alignment,
                'render_cameras': cameras, 'reserved_rgb_masks_packaged': False,
                'file_sha256': {'checkpoint.pt': sha(output / 'checkpoint.pt')}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    dataset = 'hasnatkhan010/veriview3d-photo-only-reserved-v1'
    (output / 'dataset-metadata.json').write_text(json.dumps({'title': 'VeriView3D Photo Only Reserved V1', 'id': dataset, 'licenses': [{'name': 'other'}]}, indent=2), encoding='utf-8')
    package = {'dataset_id': dataset, 'manifest_sha256': sha(output / 'manifest.json'), 'protocol_sha256': protocol_sha(spec_path),
               'checkpoint_sha256': spec['checkpoint_sha256'], 'alignment': alignment}
    (ROOT / 'benchmarks/photo_only_reserved_package_v1.json').write_text(json.dumps(package, indent=2) + '\n', encoding='utf-8')
    directory = ROOT / 'kaggle/photo_only_reserved'
    directory.mkdir(parents=True, exist_ok=True)
    template = (directory / 'run_template.py').read_text(encoding='utf-8')
    (directory / 'run.py').write_text(template.replace('MANIFEST_HASH_PLACEHOLDER', package['manifest_sha256']), encoding='utf-8')
    metadata = json.loads((ROOT / 'kaggle/navi_third_appearance/kernel-metadata.json').read_text(encoding='utf-8'))
    metadata.update(id='hasnatkhan010/veriview3d-photo-only-reserved', title='VeriView3D Photo Only Reserved', dataset_sources=[dataset])
    (directory / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(package, indent=2))


if __name__ == '__main__':
    main()
