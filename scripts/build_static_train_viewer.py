"""Build a self-contained static viewer from the verified local railway output.

The output contains the trained model and is intended for deliberate publication.
Generating it does not upload or publish anything.
"""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from fetch_native_gaussian_viewer import FILES
from serve_native_gaussian import camera_config


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PLY_SHA256 = "cb72deaa4d1f789ea1685eed44b7ef9b0fcbf65083b24c5136e10c4539c67ab6"
EXPECTED_SPZ_SHA256 = "aae13c370cab703b50ad643b296ee6331a5ffcaab567de3defc091a89e18d301"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def build(source, vendor, destination, compressed=None):
    source, vendor, destination = map(Path, (source, vendor, destination))
    output = source / "output"
    ply = output / "assets/model-sh3.ply"
    if digest(ply) != EXPECTED_PLY_SHA256:
        raise ValueError("Saved PLY does not match the independently verified training output")

    config = camera_config(output)
    asset = Path(compressed) if compressed else ply
    if compressed and (asset.suffix != '.spz' or digest(asset) != EXPECTED_SPZ_SHA256):
        raise ValueError('Expected the recorded trial_v3 SPZ conversion')
    if destination.exists():
        raise FileExistsError('Choose a new output directory to avoid mixing builds')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        site = Path(temp) / 'site'
        (site / 'vendor').mkdir(parents=True)
        for name, (_, expected) in FILES.items():
            path = vendor / name
            if digest(path) != expected:
                raise ValueError(f'Renderer dependency has changed: {name}')
            shutil.copyfile(path, site / 'vendor' / name)
        name = 'model' + asset.suffix
        shutil.copyfile(asset, site / name)
        config['asset'] = './' + name
        shutil.copyfile(ROOT / 'viewer/native_gaussian.html', site / 'index.html')
        manifest = {
            'source_ply_sha256': EXPECTED_PLY_SHA256,
            'asset': name,
            'asset_sha256': digest(site / name),
            'asset_bytes': (site / name).stat().st_size,
        }
        for filename, data in [('camera.json', config), ('provenance.json', manifest)]:
            (site / filename).write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        site.rename(destination)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--vendor", type=Path, default=ROOT / "results/standard_gsplat/viewer_vendor")
    parser.add_argument("--compressed", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.vendor, args.destination, args.compressed), indent=2))
