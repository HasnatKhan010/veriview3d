"""Package eight full-frame RGB inputs, with no masks/cameras, for segmentation."""
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'data/navi_foreground_upload'


def main() -> None:
    spec = json.loads((ROOT / 'benchmarks/navi_foreground_v1.json').read_text())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene, config in spec['scenes'].items():
        for frame in config['input_ids']:
            source = ROOT / config['directory'] / 'images' / f'{frame:03}.jpg'
            with Image.open(source) as original:
                image = ImageOps.exif_transpose(original).convert('RGB')
                size = image.size
                image.thumbnail((spec['max_side'], spec['max_side']), Image.Resampling.LANCZOS)
                name = f'{scene}_{frame:03}.png'
                image.save(OUTPUT / name)
            rows.append({'scene': scene, 'frame_id': frame, 'file': name,
                         'sha256': hashlib.sha256((OUTPUT / name).read_bytes()).hexdigest(),
                         'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                         'original_size': list(size), 'size': list(image.size)})
    # No source directory, camera, reference mask, or reserved photo enters the upload.
    manifest = {'schema': 'veriview3d.foreground.v1', 'frames': rows,
                'max_side': spec['max_side'], 'reference_masks_packaged': False,
                'cameras_packaged': False, 'heldout_images_packaged': False}
    (OUTPUT / 'foreground_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (OUTPUT / 'dataset-metadata.json').write_text(json.dumps({
        'title': 'VeriView3D Private NAVI Fullframe Foreground Inputs',
        'id': 'hasnatkhan010/veriview3d-navi-foreground-inputs-v1',
        'licenses': [{'name': 'unknown'}],
        'description': 'Private academic pilot: eight full-frame NAVI input photographs, no masks, cameras or reserved photos. Source https://github.com/google/navi. No redistribution rights asserted.',
    }, indent=2) + '\n')
    expected = {row['file'] for row in rows} | {'foreground_manifest.json', 'dataset-metadata.json'}
    actual = {path.relative_to(OUTPUT).as_posix() for path in OUTPUT.rglob('*') if path.is_file()}
    if actual != expected:
        raise ValueError(f'Unexpected packaged files: {sorted(actual ^ expected)}')
    print(json.dumps({'photos': len(rows), 'reference_masks_packaged': False, 'output': str(OUTPUT)}))


if __name__ == '__main__':
    main()
