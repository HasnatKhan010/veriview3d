"""Fetch the half-size photographs and calibration only, from a pinned mirror."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

import requests

repo = 'rishitdagli/nerf-gs-datasets'
rev = '47327798ce937286baabff37929721c298d6348c'


def fetch(entry):
    name = entry['path']
    path = Path(name)
    if path.exists() and path.stat().st_size == entry['size']:
        return
    for retry in range(5):
        try:
            r = requests.get(f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}', timeout=60)
            r.raise_for_status()
            if len(r.content) != entry['size']:
                raise ValueError(name)
            path.write_bytes(r.content)
            return
        except (requests.RequestException, ValueError):
            if retry == 4:
                raise
            sleep(2**retry)


if __name__ == '__main__':
    for folder in ('bonsai/sparse/0', 'bonsai/images_2'):
        Path(folder).mkdir(parents=True, exist_ok=True)
        listing = requests.get(f'https://huggingface.co/api/datasets/{repo}/tree/{rev}/{folder}', timeout=30)
        listing.raise_for_status()
        files = [e for e in listing.json() if e['path'].lower().endswith(('.bin', '.jpg', '.png'))]
        print(folder, len(files), flush=True)
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(fetch, files))
