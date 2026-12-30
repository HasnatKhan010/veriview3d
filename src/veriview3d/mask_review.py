"""Versioned human mask review over a frozen capture, never a geometry guarantee."""
from io import BytesIO
import hashlib
import json
from pathlib import Path
import shutil
import threading
from uuid import uuid4
import zipfile

import numpy as np
from PIL import Image

from .capture_input import load_capture, capture_manifest_hash
from .focal_prior import long_edge_intrinsics
from .reconstruction_jobs import ID, atomic_json

_lock = threading.RLock()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked_mask(data, size, allow_empty=False):
    if not data or len(data) > 15 * 1024 * 1024:
        raise ValueError('Mask must be a nonempty PNG of at most 15 MB')
    with Image.open(BytesIO(data)) as image:
        if image.format != 'PNG' or image.size != size or image.mode not in ('L', 'RGB', 'RGBA'):
            raise ValueError('Mask must be grayscale PNG at the original photo dimensions')
        pixels = np.asarray(image)
        if pixels.ndim == 3:
            if not (np.array_equal(pixels[..., 0], pixels[..., 1]) and np.array_equal(pixels[..., 0], pixels[..., 2])) or (pixels.shape[-1] == 4 and not np.all(pixels[..., 3] == 255)):
                raise ValueError('Mask channels must be equal and opaque')
            pixels = pixels[..., 0]
    if not np.isin(pixels, (0, 255)).all() or (not allow_empty and not np.any(pixels)):
        raise ValueError('Mask must be binary 0/255 and contain foreground')
    return pixels


def enclosed_hole_preview(data):
    """Candidate only: real openings may also be filled and must be inspected."""
    import cv2
    with Image.open(BytesIO(data)) as image:
        size = image.size
    pixels = checked_mask(data, size, allow_empty=True)
    padded = np.pad(pixels, 1, constant_values=0)
    flooded = padded.copy()
    cv2.floodFill(flooded, None, (0, 0), 128, flags=4)
    filled = np.where(flooded[1:-1, 1:-1] == 0, 255, pixels).astype(np.uint8)
    stream = BytesIO()
    Image.fromarray(filled).save(stream, format='PNG')
    return stream.getvalue()


class MaskReviews:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def directory(self, review_id):
        if not isinstance(review_id, str) or not ID.fullmatch(review_id):
            raise ValueError('Invalid mask review ID')
        path = self.root / review_id
        if not path.is_dir() or path.is_symlink():
            raise FileNotFoundError('Mask review not found')
        return path

    def read(self, review_id):
        return json.loads((self.directory(review_id) / 'review.json').read_text(encoding='utf-8'))

    def create(self, capture, output):
        """Import only masks whose report and capture hashes agree."""
        capture, output = Path(capture), Path(output)
        manifest, _ = load_capture(capture)
        report_path = output / 'capture_reconstruction_report.json'
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if (report['status'] != 'artifact_produced' or report['input_manifest_sha256'] != capture_manifest_hash(capture)
                or report['inputs'] != manifest['photos'] or report['oracle_masks_or_cameras_used'] is not False
                or report['heldout_photos_masks_cameras_used'] is not False):
            raise ValueError('Mask source provenance differs')
        review_id = uuid4().hex
        path = self.root / review_id
        path.mkdir(mode=0o700)
        try:
            shutil.copyfile(capture, path / 'capture.zip')
            rows = []
            for index, photo in enumerate(manifest['photos'], 1):
                name = f'photo_{index}_mask.png'
                data = (output / name).read_bytes()
                if sha(data) != report['output_file_sha256'][name]:
                    raise ValueError('Source mask hash differs')
                checked_mask(data, (photo['width'], photo['height']), allow_empty=True)
                (path / f'mask_{index}_v1.png').write_bytes(data)
                rows.append({'index': index, 'width': photo['width'], 'height': photo['height'],
                             'photo_sha256': photo['photo_sha256'], 'revision': 1, 'mask_sha256': sha(data),
                             'source_mask_sha256': sha(data), 'approved_revision': None})
            record = {'schema': 'veriview3d.mask_review.v1', 'review_id': review_id,
                      'input_manifest_sha256': capture_manifest_hash(capture), 'capture_zip_sha256': sha(capture.read_bytes()),
                      'source_report_sha256': sha(report_path.read_bytes()), 'quality_status': 'unverified', 'photos': rows}
            atomic_json(path / 'review.json', record)
            return record
        except Exception:
            if path.parent != self.root or not ID.fullmatch(path.name):
                raise RuntimeError('Unexpected review cleanup path')
            shutil.rmtree(path)
            raise

    def row(self, record, index):
        if isinstance(index, bool) or not isinstance(index, int) or not 1 <= index <= len(record['photos']):
            raise ValueError('Invalid photo index')
        return record['photos'][index - 1]

    def image(self, review_id, index, kind):
        path = self.directory(review_id)
        record = self.read(review_id)
        row = self.row(record, index)
        if kind == 'mask':
            data = (path / f'mask_{index}_v{row["revision"]}.png').read_bytes()
            expected = row['mask_sha256']
        elif kind == 'photo':
            with zipfile.ZipFile(path / 'capture.zip') as archive:
                data = archive.read(f'photo_{index}.png')
            expected = row['photo_sha256']
        else:
            raise ValueError('Unknown review image kind')
        if sha(data) != expected:
            raise ValueError('Review image checksum differs')
        return data

    def save(self, review_id, index, revision, data):
        with _lock:
            path = self.directory(review_id)
            record = self.read(review_id)
            row = self.row(record, index)
            if type(revision) is not int or revision != row['revision']:
                raise ValueError('Mask changed since this editor opened; reload it')
            pixels = checked_mask(data, (row['width'], row['height']))
            current = checked_mask(self.image(review_id, index, 'mask'), (row['width'], row['height']), allow_empty=True)
            if np.array_equal(pixels, current):
                return record
            canonical = BytesIO()
            Image.fromarray(pixels).save(canonical, format='PNG')
            data = canonical.getvalue()
            row.update(revision=row['revision'] + 1, mask_sha256=sha(data), approved_revision=None)
            destination = path / f'mask_{index}_v{row["revision"]}.png'
            with destination.open('xb') as stream:
                stream.write(data)
            atomic_json(path / 'review.json', record)
            return record

    def approve(self, review_id, index, revision):
        with _lock:
            path = self.directory(review_id)
            record = self.read(review_id)
            row = self.row(record, index)
            if type(revision) is not int or revision != row['revision']:
                raise ValueError('Approval refers to an old mask revision')
            checked_mask(self.image(review_id, index, 'mask'), (row['width'], row['height']))
            row['approved_revision'] = revision
            atomic_json(path / 'review.json', record)
            return record

    def preview_holes(self, review_id, index, revision):
        with _lock:
            row = self.row(self.read(review_id), index)
            if type(revision) is not int or revision != row['revision']:
                raise ValueError('Mask version changed; reload before preview')
            data = self.image(review_id, index, 'mask')
        return enclosed_hole_preview(data)

    def export(self, review_id):
        with _lock:
            record = self.read(review_id)
            if any(row['approved_revision'] != row['revision'] for row in record['photos']):
                raise ValueError('Inspect and approve the current version of every mask first')
            path = self.directory(review_id)
            if sha((path / 'capture.zip').read_bytes()) != record['capture_zip_sha256']:
                raise ValueError('Frozen capture ZIP changed')
            manifest = {'schema': 'veriview3d.approved_masks.v1', 'input_manifest_sha256': record['input_manifest_sha256'],
                        'source_report_sha256': record['source_report_sha256'], 'quality_status': 'unverified', 'photos': record['photos']}
            stream = BytesIO()
            with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:
                archive.writestr('approved_masks.json', json.dumps(manifest, indent=2, allow_nan=False))
                for row in record['photos']:
                    archive.writestr(f'photo_{row["index"]}_mask.png', self.image(review_id, row['index'], 'mask'))
            return stream.getvalue()

    def colab_capture(self, review_id, equivalent_mm):
        """Package only approved, frozen input pixels for the separate DA3 workflow."""
        if not np.isfinite(equivalent_mm) or not 1 <= equivalent_mm <= 2000:
            raise ValueError('Enter the 35 mm equivalent focal length in millimetres')

        def resize(image, side, mask=False):
            shape = tuple(round(n * side / max(image.size)) for n in image.size)
            method = Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS
            canvas = Image.new('L' if mask else 'RGB', (side, side), 0 if mask else (127, 127, 127))
            canvas.paste(image.resize(shape, method), tuple((side - n) // 2 for n in shape))
            return np.asarray(canvas)

        rgb, original, masks, prior = [], [], [], []
        with _lock:
            # Reuse the revision and checksum checks under the same review lock.
            approved = self.export(review_id)
            with zipfile.ZipFile(BytesIO(approved)) as archive:
                rows = json.loads(archive.read('approved_masks.json'))['photos']
                for row in rows:
                    index = row['index']
                    with Image.open(BytesIO(self.image(review_id, index, 'photo'))) as image:
                        photo = image.convert('RGB')
                    pixels = checked_mask(archive.read(f'photo_{index}_mask.png'), photo.size)
                    mask = resize(Image.fromarray(pixels), 512, mask=True) > 0
                    if not mask.any() or np.all(pixels):
                        raise ValueError(f'Check the foreground and background of mask {index}')
                    masks.append(mask)
                    rgb.append(resize(photo, 512))
                    original.append(resize(photo, 756))
                    prior.append(long_edge_intrinsics(*photo.size, equivalent_mm))
        stream = BytesIO()
        np.savez_compressed(stream, rgb=rgb, masks=masks, original=original, prior=prior)
        return stream.getvalue()

    def delete(self, review_id):
        with _lock:
            path = self.directory(review_id)
            if path.resolve().parent != self.root:
                raise ValueError('Unexpected review deletion path')
            shutil.rmtree(path)
