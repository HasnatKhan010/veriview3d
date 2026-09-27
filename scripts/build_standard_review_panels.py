"""Label every saved reserved reference/render pair; no enhancement or selection.

Run after independent validation. Full-resolution panels retain the original
comparison pixels; labels occupy an added margin. They do not establish mesh
accuracy or sparse-input success.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def build(output, validation, destination):
    output, destination = Path(output), Path(destination)
    evidence = json.loads(Path(validation).read_text(encoding='utf-8'))
    if evidence['artifact_integrity'] != 'passed' or evidence['reserved_rgb_views_checked'] != 38:
        raise ValueError('Complete independent reserved-render validation is required')
    destination.mkdir(parents=True, exist_ok=True)
    panels = []
    for beginning in range(0, 38, 4):
        rows = evidence['per_view'][beginning:beginning+4]
        images = [Image.open(output/f'fit/renders/verified_{index:04d}.png').convert('RGB')
                  for index in range(beginning, beginning+len(rows))]
        width, height = images[0].size
        if any(image.size != (width, height) for image in images):
            raise ValueError('Unexpected comparison dimensions')
        page = Image.new('RGB', (width, len(rows)*(height+40)), 'white')
        draw = ImageDraw.Draw(page)
        for row_index, (row, pixels) in enumerate(zip(rows, images)):
            y = row_index*(height+40)
            label = f"{row['name']} | left: reserved source photo | right: exact checkpoint render | PSNR {row['psnr_uint8_db']:.3f} dB"
            draw.text((12, y+10), label, fill='black')
            page.paste(pixels, (0, y+40))
        name = f'reserved_pairs_{beginning+1:02d}_{beginning+len(rows):02d}.png'
        page.save(destination/name)
        panels.append({'file': name, 'source_names': [row['name'] for row in rows]})
    manifest = {'scope': 'All 38 reserved RGB-loss views; all-capture SfM initialization. Not strict unseen-image or mesh/sparse-input accuracy.',
                'display_transform': 'Original comparison pixels copied unchanged; 40-pixel label margin only',
                'panels': panels}
    (destination/'panels.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('validation', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    build(args.output, args.validation, args.destination)
