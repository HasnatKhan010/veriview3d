"""Score all eight reserved views of the unchanged photo-only checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from veriview3d.evaluation import evaluate_premultiplied_directory, json_safe_metrics  # noqa: E402
from evaluate_navi_third_mask_hull import letterbox_mask  # noqa: E402
from package_navi_third_appearance import protocol_sha  # noqa: E402

GPU = OUTPUT = None

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def white_composite(path: Path, premultiplied: bool) -> Image.Image:
    rgba = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255
    rgb, alpha = rgba[:, :, :3], rgba[:, :, 3:4]
    composite = rgb + (1 - alpha) if premultiplied else rgb * alpha + (1 - alpha)
    return Image.fromarray(np.rint(np.clip(composite, 0, 1) * 255).astype(np.uint8))


def main():
    global GPU, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-workspace', type=Path, required=True)
    args = parser.parse_args()
    GPU = args.source_workspace / 'results/navi_third/photo_only_reserved_gpu_v1'
    OUTPUT = args.source_workspace / 'results/navi_third/photo_only_reserved_evaluation_v1'
    spec_path = ROOT / 'benchmarks/photo_only_reserved_v1.json'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    package = json.loads((ROOT / 'benchmarks/photo_only_reserved_package_v1.json').read_text(encoding='utf-8'))
    split = json.loads((ROOT / spec['split']).read_text(encoding='utf-8'))
    gpu_path = GPU / 'photo_only_reserved_report.json'
    gpu = json.loads(gpu_path.read_text(encoding='utf-8'))
    if (gpu['status'] != 'ok' or gpu['manifest_sha256'] != package['manifest_sha256'] or
            gpu['protocol_sha256'] != protocol_sha(spec_path) or gpu['checkpoint_sha256'] != spec['checkpoint_sha256'] or
            gpu['checkpoint_modified'] is not False or gpu['training_performed'] is not False or
            gpu['reserved_rgb_masks_packaged'] is not False or gpu['heldout_ids'] != spec['heldout_ids'] or
            gpu['alignment'] != package['alignment'] or split['heldout_ids'] != spec['heldout_ids']):
        raise ValueError('Frozen rendering or alignment contract differs')
    expected = {f'r_{i:03}.png' for i in spec['heldout_ids']}
    if {p.name for p in (GPU / 'renders').iterdir() if p.is_file()} != expected:
        raise ValueError('Incomplete or extra reserved renders')
    if set(gpu['output_file_sha256']) != {'renders/' + n for n in expected}:
        raise ValueError('Render hash set differs')
    for name in expected:
        if sha(GPU / 'renders' / name) != gpu['output_file_sha256']['renders/' + name]:
            raise ValueError('Render checksum differs')
    source = args.source_workspace / "data/navi_third" / split["object_id"] / split["scene"]
    if sha(source / "annotations.json") != split["annotation_sha256"]:
        raise ValueError("Source annotations differ")
    by_id = {int(Path(row["filename"]).stem): row for row in json.loads((source / "annotations.json").read_text(encoding="utf-8"))}
    references = OUTPUT / "references"
    references.mkdir(parents=True, exist_ok=True)
    source_hashes = []
    for frame_id in split["heldout_ids"]:
        photo = source / "images" / f"{frame_id:03}.jpg"
        mask_path = source / "masks" / f"{frame_id:03}.png"
        with Image.open(photo) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = image.size
        if [height, width] != by_id[frame_id]["image_size"]:
            raise ValueError("Held-out photo dimensions or orientation differ")
        scale = 512 / max(width, height)
        resized = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (512, 512), (127, 127, 127))
        canvas.paste(resized, ((512 - resized.width) // 2, (512 - resized.height) // 2))
        mask = letterbox_mask(mask_path, (width, height))
        rgba = np.dstack((np.asarray(canvas), mask.astype(np.uint8) * 255))
        destination = references / f"r_{frame_id:03}.png"
        Image.fromarray(rgba).save(destination)
        display = OUTPUT / "display/reference"
        display.mkdir(parents=True, exist_ok=True)
        white_composite(destination, False).save(display / destination.name)
        source_hashes.append({"frame_id": frame_id, "original_rgb_sha256": sha(photo),
                              "original_mask_sha256": sha(mask_path), "reference_rgba_sha256": sha(destination)})
    if {p.name for p in references.iterdir() if p.is_file()} != expected:
        raise ValueError('Unexpected reference files from an earlier evaluation')
    metrics = json_safe_metrics(evaluate_premultiplied_directory(references, GPU / 'renders'))
    if metrics['view_count'] != len(spec['heldout_ids']):
        raise ValueError('Reserved view count differs')
    display = OUTPUT / 'display/photo_only'
    display.mkdir(parents=True, exist_ok=True)
    sheet = Image.new('RGB', (512, 8 * 286), 'white')
    draw = ImageDraw.Draw(sheet)
    for index, frame_id in enumerate(spec['heldout_ids']):
        name = f'r_{frame_id:03}.png'
        white_composite(GPU / 'renders' / name, True).save(display / name)
        for column, path in enumerate((references / name, GPU / 'renders' / name)):
            image = white_composite(path, column == 1)
            sheet.paste(image.resize((256, 256), Image.Resampling.LANCZOS), (column * 256, index * 286))
            draw.text((column * 256 + 4, index * 286 + 260), f'view {frame_id}: ' + ('reference' if column == 0 else 'photo-only'), fill='black')
    sheet.save(OUTPUT / 'all_heldout_views.png')
    report = {'protocol': 'benchmarks/photo_only_reserved_v1.json', 'protocol_sha256': protocol_sha(spec_path),
              'gpu_report_sha256': sha(gpu_path), 'manifest_sha256': package['manifest_sha256'],
              'checkpoint_sha256': spec['checkpoint_sha256'], 'checkpoint_modified': False,
              'training_performed': False, 'input_ids': spec['input_ids'], 'heldout_ids': spec['heldout_ids'],
              'alignment': package['alignment'], 'reference_hashes': source_hashes, 'metrics': metrics,
              'alpha_semantics': 'prediction RGB premultiplied, RGB+(1-alpha); reference RGB straight alpha',
              'scope': spec['scope']}
    (OUTPUT / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(metrics['mean'], indent=2))


if __name__ == '__main__':
    main()
