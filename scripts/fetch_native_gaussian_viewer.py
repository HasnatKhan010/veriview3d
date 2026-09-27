"""Fetch pinned Spark/Three.js modules and notices; no model is fetched."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    'spark.module.js': ('https://sparkjs.dev/releases/spark/2.2.0/spark.module.js', 'd5c3b3722e4e121836b7d26f1260c2a2750973130adfce0aed97bc312b54ead7'),
    'spark-LICENSE': ('https://raw.githubusercontent.com/sparkjsdev/spark/v2.2.0/LICENSE', '51829693e5dccd9ca1daa093991faac3aaa93238eb8fd5f5cb4130af85791d64'),
    'three.module.js': ('https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js', 'c8211c69345d2e9949dc7a8ac969380497aa0600a5a8ac6a459c8cd02dd9cb8a'),
    'three.core.js': ('https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.core.js', 'eb077d2417f61d3e6d9264c317cabc4ea35769ed6b0ab533067292a550784c20'),
    'three-LICENSE': ('https://cdn.jsdelivr.net/npm/three@0.180.0/LICENSE', 'bfe119ea4fd413f5f7ca3fcd63adb0c4a073ed39daa2fe7d3e6b769e21272601'),
    'OrbitControls.js': ('https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/controls/OrbitControls.js', 'b97879c748170baadeb3fb84cea1ffdf4674e283dc06042f34e2acb95a76042c'),
    'Pass.js': ('https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/postprocessing/Pass.js', '444b409c235ead986893c472e720da1b779a56985c7d10b279c7944b52bd61c5'),
}


def fetch(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        target = destination / name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(url, timeout=60) as response:
            data = response.read(8_000_001)
        if len(data) > 8_000_000 or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Pinned viewer hash differs: {name}')
        target.write_bytes(data)
    print('Pinned Spark 2.2.0 and Three.js 0.180.0 verified, with both MIT notices')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=ROOT/'results/standard_gsplat/viewer_vendor')
    fetch(parser.parse_args().destination)
