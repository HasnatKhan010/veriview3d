"""Fetch a pinned Apache-licensed GLB viewer into ignored local storage."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "third_party" / "google_model_viewer"
FILES = {
    "model-viewer.min.js": (
        "https://ajax.googleapis.com/ajax/libs/model-viewer/4.3.1/model-viewer.min.js",
        "283b0672384614b4847636c306fc93fe4b1fcadc76d668b4e47f0ca76bcf033b",
        2_000_000,
    ),
    "LICENSE": (
        "https://raw.githubusercontent.com/google/model-viewer/v4.3.1/LICENSE",
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
        30_000,
    ),
}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, (url, expected, limit) in FILES.items():
        destination = OUTPUT / name
        if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == expected:
            print(f"Verified cached {name}")
            continue
        with urlopen(url, timeout=40) as response:
            payload = response.read(limit)
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Unexpected upstream bytes for {name}")
        destination.write_bytes(payload)
        print(f"Fetched and verified {name}")
    print(f"Pinned model-viewer and license saved at {OUTPUT}")


if __name__ == "__main__":
    main()
