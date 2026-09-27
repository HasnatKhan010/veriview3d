"""Retrieve the official reference independently; resume only CRC-verified files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from veriview3d.remote_archive import extract_scene


def fetch(destination):
    destination = Path(destination)
    report = extract_scene('https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip',
                           682628995, destination)
    if report['member_count'] != 305 or len(list((destination/'images').glob('*.jpg'))) != 301:
        raise ValueError('Official capture membership differs')
    files = {}
    for name in report['member_names']:
        path = destination/name
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        files[name] = {'bytes':path.stat().st_size, 'sha256':digest}
    report['files'] = files
    manifest = destination.parent/'local_input_manifest.json'
    manifest.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(f'Independent official reference verified: {len(files)} files. Manifest: {manifest}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, nargs='?', default=ROOT/'results/standard_gsplat/reference_train')
    fetch(parser.parse_args().destination)
