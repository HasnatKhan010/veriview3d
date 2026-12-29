"""Prepare a two-object camera experiment. Reference images remain local."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from veriview3d.evaluation_alignment import camera_in_source_coordinates
from veriview3d.focal_prior import long_edge_intrinsics
from evaluate_navi_points import camera_centers, fit_similarity
from evaluate_navi_third_mask_hull import camera, letterbox_mask

OUT = ROOT / 'results/focal_trial'
CASES = {'box': ('navi_third_split_v1', 'navi_third'),
         'flower': ('five_photo_paperweight_selection_v1', 'navi_second')}


def load_image(path):
    with Image.open(path) as im:
        photo = ImageOps.exif_transpose(im).convert('RGB')
        focal = im.getexif().get_ifd(34665).get(41989)
    scale = 512 / max(photo.size)
    small = photo.resize(tuple(round(s * scale) for s in photo.size), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', (512, 512), (127, 127, 127))
    canvas.paste(small, ((512 - small.width) // 2, (512 - small.height) // 2))
    return np.asarray(canvas), photo.size, focal


def prepare(name):
    spec, dataset = CASES[name]
    split = json.loads((ROOT / 'benchmarks' / (spec + '.json')).read_text())
    inputs = split['input_ids']
    held = split.get('heldout_ids', split.get('reserved_ids'))
    if set(inputs) & set(held) or len(set(held)) != 8:
        raise ValueError('Invalid split')
    source = ROOT / 'data' / dataset / split.get('object_id', split.get('object')) / split['scene']
    raw = (source / 'annotations.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != split['annotation_sha256']:
        raise ValueError('Annotations changed')
    rows = {int(Path(row['filename']).stem): row for row in json.loads(raw)}
    base = np.load(ROOT / 'results' / (name + '.npz'), allow_pickle=False)
    priors, focal_tags = [], []
    for i, frame in enumerate(inputs):
        rgb, wh, tag = load_image(source / f'images/{frame:03}.jpg')
        if not np.array_equal(rgb, base['rgb'][i]):
            raise ValueError(f'Input pixels differ for {name} {frame}')
        if not tag:
            raise ValueError('Missing equivalent focal')
        priors.append(long_edge_intrinsics(*wh, tag))
        focal_tags.append(tag)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / (name + '.npz'), **dict(base), prior=priors)

    # Evaluation only. No held-out pixel or annotated training camera enters the fit.
    predicted = camera_centers(base['views'].astype(float))
    truth, true_k = map(np.stack, zip(*(camera(rows[i]) for i in inputs)))
    annotated = camera_centers(truth)
    scale, rotation, p, t = fit_similarity(predicted, annotated)
    aligned = scale * (predicted - p) @ rotation + t
    aligned_r = base['views'][:, :, :3] @ rotation
    angles = Rotation.from_matrix(aligned_r @ truth[:, :3, :3].transpose(0, 2, 1)).magnitude()
    info = dict(inputs=inputs, reserved=held, equivalent_mm=focal_tags,
                model_fx=base['k'][:, 0, 0].tolist(), prior_fx=np.stack(priors)[:, 0, 0].tolist(),
                reference_fx=true_k[:, 0, 0].tolist(), rotation_error_deg=np.degrees(angles).tolist(),
                center_error_over_orbit_radius=(np.linalg.norm(aligned - annotated, axis=1) /
                                                np.linalg.norm(annotated - t, axis=1).mean()).tolist())
    refs = OUT / name / 'refs'
    refs.mkdir(parents=True, exist_ok=True)
    views = []
    for frame in held:
        v, k = camera(rows[frame])
        views.append(dict(frame_id=frame, view=camera_in_source_coordinates(v, scale, rotation, p, t).tolist(),
                          intrinsic=k.tolist()))
        rgb, wh, _ = load_image(source / f'images/{frame:03}.jpg')
        mask = letterbox_mask(source / f'masks/{frame:03}.png', wh)
        Image.fromarray(np.dstack((rgb, mask.astype(np.uint8)*255))).save(refs / f'r_{frame:03}.png')
    (OUT / (name + '_views.json')).write_text(json.dumps(views))
    return info


if __name__ == '__main__':
    report = {name: prepare(name) for name in CASES}
    (OUT / 'diagnosis.json').write_text(json.dumps(report, indent=2))
    print(report)
