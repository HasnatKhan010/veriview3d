"""Build compact README animations from real saved renders and viewer captures."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def card(image, title, caption, size=(640, 460)):
    result = Image.new('RGB', size, '#17232b')
    image = image.convert('RGB')
    scale = min(size[0] / image.width, (size[1] - 76) / image.height)
    image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    result.paste(image, ((size[0] - image.width) // 2, 44 + (size[1] - 76 - image.height) // 2))
    draw = ImageDraw.Draw(result)
    font_path = Path('C:/Windows/Fonts/segoeui.ttf')
    font = ImageFont.truetype(str(font_path), 19) if font_path.exists() else ImageFont.load_default()
    small = ImageFont.truetype(str(font_path), 15) if font_path.exists() else ImageFont.load_default()
    draw.text((18, 10), title, fill='white', font=font)
    draw.text((18, size[1] - 25), caption, fill='#c5d3dd', font=small)
    return result


def saved_rgb(path):
    pixels = np.asarray(Image.open(path).convert('RGBA'), dtype=np.float32) / 255
    # gsplat saved RGB is premultiplied: do not multiply by alpha again.
    rgb = np.clip(pixels[..., :3] + 1 - pixels[..., 3:4], 0, 1)
    return Image.fromarray(np.rint(rgb * 255).astype(np.uint8))


def make_gif(frames, path, duration):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration,
                   loop=0, disposal=2, optimize=False)
    with Image.open(path) as saved:
        assert saved.n_frames == len(frames)
    return {'file': path.name, 'sha256': sha(path), 'bytes': path.stat().st_size,
            'frame_count': len(frames), 'duration_ms_per_frame': duration, 'loop': 'forever'}


def build(source):
    destination = ROOT / 'docs/assets/supervisor-showcase'
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {'scope': 'Presentation of selected actual development outputs, not a new quality result',
                'processing': 'Fixed display resize, caption panels, standard GIF palette quantization; no sharpening, generated frames or frame interpolation',
                'results': []}
    variants = [
        ('lego', source / 'results/gsplat_lego_trial', [10,20,30,40,50,60,70,80], 'r_{:d}.png',
         'Lego vehicle | four-image Gaussian trial', 'Known dataset cameras + masks', 'gsplat_report.json'),
        ('rhino-gaussian', source / 'results/navi_rhino/densify_kaggle', [17,18,23,25,27,28,29,30], 'step_3000/r_{:03d}.png',
         'Rhino | four-image Gaussian density trial', 'Known dataset cameras + masks', 'navi_rhino_gsplat_report.json')]
    contact = []
    for name, directory, ids, pattern, title, caveat, report in variants:
        paths = [directory / pattern.format(i) for i in ids]
        frames = [card(saved_rgb(p), title, f'{caveat} | reserved view {i}') for i, p in zip(ids, paths)]
        artifact = make_gif(frames, destination / f'{name}-views.gif', 650)
        frames[0].save(destination / f'{name}-poster.png')
        manifest['results'].append({'id': name, 'animation_type': 'Discrete loop through all eight saved held-out camera renders; not a continuous orbit recording',
                                    'source_frames': [{'workspace_path': str(p.relative_to(source)), 'sha256': sha(p)} for p in paths],
                                    'source_report': {'workspace_path': str((directory/report).relative_to(source)), 'sha256': sha(directory/report)},
                                    'animation': artifact})
        contact.extend(frames)
    paths = sorted((source / 'results/supervisor_showcase/mesh_frames').glob('frame_*.png'))
    if len(paths) != 32:
        raise ValueError('Expected 32 actual browser capture frames')
    # One fixed crop across every direction removes viewer footer and excess
    # background, retaining all geometry. It is not selective per-view framing.
    mesh_crop = (55, 30, 479, 322)
    frames = [card(Image.open(path).crop(mesh_crop), 'Rhino | four-image generative mesh', 'Actual viewer rotation | untextured, approximate geometry') for path in paths]
    # Reverse the actual captured frames to avoid a discontinuous wrap; no synthesis.
    playback = frames + frames[-2:0:-1]
    artifact = make_gif(playback, destination / 'rhino-mesh-rotation.gif', 100)
    frames[0].save(destination / 'rhino-mesh-poster.png')
    asset = source / 'results/navi_rhino/mesh_kaggle/rhino_multiview_mesh.glb'
    assert sha(asset) == 'ab390b58fe71c1ded42fcae0d85454a20461cc89a310ea07df8ff87f8f72a09c'
    manifest['results'].append({'id': 'rhino-mesh', 'animation_type': 'Actual Google model-viewer browser captures after successive horizontal mouse drags, then reverse playback; not a newly generated model',
                                'asset_sha256': sha(asset), 'asset_bytes': asset.stat().st_size,
                                'source_frames': [{'workspace_path': str(p.relative_to(source)), 'sha256': sha(p)} for p in paths],
                                'camera_capture_crop': {'x': 240, 'y': 160, 'width': 790, 'height': 445},
                                'fixed_saved_frame_display_crop': list(mesh_crop),
                                'animation': artifact})
    contact.extend(frames[::4])
    board = Image.new('RGB', (640*4, 460*((len(contact)+3)//4)), '#17232b')
    for index, image in enumerate(contact):
        board.paste(image, ((index % 4)*640, (index // 4)*460))
    qa = source / 'results/supervisor_showcase/all-frame-contact.png'
    board.save(qa)
    (destination/'provenance.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'outputs': [r['animation'] for r in manifest['results']], 'contact': str(qa)}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_workspace', type=Path)
    build(parser.parse_args().source_workspace)
