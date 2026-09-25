"""Fetch six preview frames from one real CO3D apple sequence.

The source is an unofficial Hugging Face mirror of CO3D. Keep these images
local; check the official CO3D terms before wider use or redistribution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "fff2fa3a993cfe93d4534df44a0e85aaa477bae3"
SEQUENCE = "110_13051_23361"
FRAMES = (1, 40, 80, 120, 160, 200)
BASE = (
    "https://huggingface.co/datasets/happy8825/co3d-annotations/resolve/"
    f"{COMMIT}/images/apple/{SEQUENCE}/images"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", action="store_true", help="Fetch category camera annotations")
    parser.add_argument("--spec", type=Path, help="Fetch frozen input and reserved frame IDs from a benchmark JSON")
    args = parser.parse_args()
    frames = FRAMES
    if args.spec:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        if spec["source_commit"] != COMMIT or spec["sequence"] != SEQUENCE:
            raise ValueError("Benchmark source revision or sequence differs from this fetcher")
        frames = tuple(dict.fromkeys(spec["input_ids"] + spec["heldout_ids"]))
        if len(frames) != len(spec["input_ids"]) + len(spec["heldout_ids"]):
            raise ValueError("Benchmark input and held-out IDs overlap")
    target = ROOT / "data" / "co3d_apple" / SEQUENCE
    target.mkdir(parents=True, exist_ok=True)
    for frame_id in frames:
        name = f"frame{frame_id:06d}.jpg"
        path = target / name
        if not path.is_file():
            urlretrieve(f"{BASE}/{name}", path)
        print(f"{name}: {path.stat().st_size} bytes", flush=True)
    if args.annotations:
        category_root = target.parent
        for name in ("apple_train.jgz", "apple_test.jgz"):
            path = category_root / name
            if not path.is_file():
                urlretrieve(
                    "https://huggingface.co/datasets/happy8825/co3d-annotations/resolve/"
                    f"{COMMIT}/{name}", path,
                )
            print(f"{name}: {path.stat().st_size} bytes", flush=True)
    print(f"Private pilot frames in {target}")


if __name__ == "__main__":
    main()
