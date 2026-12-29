"""Build an offline side-by-side review from local reference photos and scored renders."""
import base64
import json
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]


def image(path, crop, reference=False):
    with Image.open(path) as raw:
        rgba = raw.convert('RGBA').crop(crop)
    if reference:
        rgb = Image.new('RGB', rgba.size, 'white')
        rgb.paste(rgba, mask=rgba.getchannel('A'))
    else:
        white = ImageChops.invert(rgba.getchannel('A')).convert('RGB')
        rgb = ImageChops.add(rgba.convert('RGB'), white)
    buf = BytesIO()
    rgb.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def collect():
    folder = ROOT/'results'
    groups = ('detail_trial', 'registration', 'optical', 'bands', 'visibility', 'envelope')
    data = {}
    for case in ('box', 'flower'):
        photos = folder/'focal_trial'/case/'refs'
        cases = {}
        for path in sorted(photos.glob('*.png')):
            with Image.open(path) as raw:
                x,y,w,h = raw.getchannel('A').getbbox()
            size = max(w-x,h-y)//2+10
            cx, cy = (w+x)//2, (h+y)//2
            crop = (cx-size, cy-size, cx+size, cy+size)
            cases[path.name] = {'photo': image(path, crop, True)}
            for group in groups:
                report = json.loads((ROOT/'evidence'/(group+'.json')).read_text())[case]
                for name, item in report.items():
                    if group == 'detail_trial' and name != 'optimized':
                        continue
                    row = next(r for r in item['metrics']['per_view'] if r['image']==path.name)
                    cases[path.name][name] = dict(rgb=image(folder/group/case/name/path.name, crop), metrics=row)
        if len(cases) != 8:
            raise ValueError('Expected eight reference photos')
        data[case] = cases
    return data


if __name__ == '__main__':
    template = (ROOT/'scripts/visibility_review.html').read_text(encoding='utf8')
    result = template.replace('/*DATA*/', json.dumps(collect(), allow_nan=False))
    (ROOT/'results/Visibility-review.html').write_text(result, encoding='utf8')
