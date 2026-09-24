"""Fetch the pinned MIT-licensed browser splat viewer into ignored local storage."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "ba182b51b7c2ad5738cdd6741cd63336d27470fb"
SOURCE = f"https://raw.githubusercontent.com/antimatter15/splat/{COMMIT}"
OUTPUT = ROOT / "results" / "third_party" / "antimatter15_splat"
HASHES = {
    "index.html": "69f55f599efd9ed37adf4142f5b3495e40f648de35d3b4896dbf4a49127cff20",
    "main.js": "55f26449319c562acd483fb28ecb599a37cb2fc536b320b51bdff82eeedeef90",
    "LICENSE": "2af5f7fd2e9d7d0c7d5ac0c02e18defa627a277d73becea63af5a6d43ee7bb57",
}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, expected in HASHES.items():
        destination = OUTPUT / name
        if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == expected:
            print(f"Verified cached {name}")
            continue
        with urlopen(f"{SOURCE}/{name}", timeout=30) as response:
            payload = response.read(200_000)
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Unexpected upstream bytes for {name}")
        destination.write_bytes(payload)
        print(f"Fetched and verified {name}")
    print(f"MIT license and pinned viewer saved at {OUTPUT}")


if __name__ == "__main__":
    main()
