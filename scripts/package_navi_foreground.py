"""Package eight full-frame RGB inputs, with no masks/cameras, for segmentation."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'data/navi_foreground_upload'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--box-prompts', action='store_true')
    args = parser.parse_args()
    output = ROOT / 'data/navi_foreground_box_upload' if args.box_prompts else OUTPUT
    box_spec = json.loads((ROOT / 'benchmarks/navi_foreground_boxes_v1.json').read_text()) if args.box_prompts else None
    spec = json.loads((ROOT / 'benchmarks/navi_foreground_v1.json').read_text())
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene, config in spec['scenes'].items():
        for frame in config['input_ids']:
            source = ROOT / config['directory'] / 'images' / f'{frame:03}.jpg'
            with Image.open(source) as original:
                image = ImageOps.exif_transpose(original).convert('RGB')
                size = image.size
                image.thumbnail((spec['max_side'], spec['max_side']), Image.Resampling.LANCZOS)
                name = f'{scene}_{frame:03}.png'
                image.save(output / name)
            rows.append({'scene': scene, 'frame_id': frame, 'file': name,
                         'sha256': hashlib.sha256((output / name).read_bytes()).hexdigest(),
                         'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                         'original_size': list(size), 'size': list(image.size)})
            if box_spec:
                box = box_spec['boxes'][Path(name).stem]
                x0, y0, x1, y1 = box
                if not (0 <= x0 < x1 < image.width and 0 <= y0 < y1 < image.height):
                    raise ValueError('Box must be inside packaged image')
                rows[-1]['box_xyxy'] = box
    # No source directory, camera, reference mask, or reserved photo enters the upload.
    manifest = {'schema': 'veriview3d.foreground.v1', 'frames': rows,
                'max_side': spec['max_side'], 'reference_masks_packaged': False,
                'cameras_packaged': False, 'heldout_images_packaged': False}
    if box_spec:
        manifest['prompt_mode'] = 'box'
    (output / 'foreground_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (output / 'dataset-metadata.json').write_text(json.dumps({
        'title': 'VeriView3D NAVI Box Foreground Inputs' if box_spec else 'VeriView3D NAVI Foreground Inputs',
        'id': 'hasnatkhan010/veriview3d-navi-box-foreground-inputs-v1' if box_spec else 'hasnatkhan010/veriview3d-navi-foreground-inputs-v1',
        'licenses': [{'name': 'unknown'}],
        'description': 'Private academic pilot: eight full-frame NAVI input photographs, no masks, cameras or reserved photos. Source https://github.com/google/navi. No redistribution rights asserted.',
    }, indent=2) + '\n')
    expected = {row['file'] for row in rows} | {'foreground_manifest.json', 'dataset-metadata.json'}
    actual = {path.relative_to(output).as_posix() for path in output.rglob('*') if path.is_file()}
    if actual != expected:
        raise ValueError(f'Unexpected packaged files: {sorted(actual ^ expected)}')
    print(json.dumps({'photos': len(rows), 'reference_masks_packaged': False, 'output': str(output)}))


if __name__ == '__main__':
    main()
