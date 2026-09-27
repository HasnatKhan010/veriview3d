"""Export an attributed README animation from the verified final trajectory.

The trainer stacks RGB above normalized depth. Its video encoder rescales the
stack to macroblock dimensions; retain the complete upper half, then resize.
This camera-path preview supplements, and does not replace, native free orbit.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image


def export(output, destination):
    output, destination = Path(output), Path(destination)
    report = json.loads((output/'standard_gsplat_report.json').read_text())
    relative = 'fit/videos/traj_29999.mp4'
    video = output/relative
    digest = hashlib.sha256(video.read_bytes()).hexdigest()
    if report['state'] != 'completed' or digest != report['artifacts'][relative]['sha256']:
        raise ValueError('Verified final-checkpoint trajectory required')
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError('Video decoder unavailable')
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames, indices = [], []
    for index in range(count):
        ok, pixels = capture.read()
        if not ok:
            raise ValueError(f'Incomplete video at frame {index}')
        if index % 5:
            continue
        height, width = pixels.shape[:2]
        if height % 2:
            raise ValueError('Unexpected stacked RGB/depth video dimensions')
        rgb = Image.fromarray(cv2.cvtColor(pixels[:height//2], cv2.COLOR_BGR2RGB))
        frames.append(rgb.resize((640, round(640*rgb.height/rgb.width)), Image.Resampling.LANCZOS))
        indices.append(index)
    capture.release()
    destination.mkdir(parents=True, exist_ok=True)
    duration = round(1000*5/fps/10)*10  # GIF time units are 10 ms.
    frames[0].save(destination/'trained-train.gif', save_all=True, append_images=frames[1:],
                   duration=duration, loop=0, optimize=False)
    provenance = {
        'classification': report['classification'],
        'source_artifact': relative, 'source_sha256': digest,
        'source_frames': count, 'source_fps': fps, 'sampled_indices': indices,
        'display_transform': 'Complete upper RGB half of encoded RGB/depth stack; Lanczos resize to 640 pixels wide; GIF palette quantization. No sharpening, enhancement or frame generation.',
        'frame_duration_ms': duration,
        'scope': 'Camera-path render from exact saved checkpoint 29999; not a free-orbit recording or four/five-photo result.',
        'model_sha256': report['export']['files']['model-sh3.ply']['sha256'],
        'gif_sha256': hashlib.sha256((destination/'trained-train.gif').read_bytes()).hexdigest(),
    }
    (destination/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    export(args.output, args.destination)
