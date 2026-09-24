"""Fetch the exact public Lego images used by the early feasibility trial."""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "nerf_lego"
COMMIT = "68ab61d46f109b192f9a519c4bc5a646e1669db0"
BASE = (
    "https://huggingface.co/datasets/phuckstnk63/nerf-synthetic/resolve/"
    f"{COMMIT}/nerf_synthetic/lego"
)
FRAME_IDS = (0, 89, 32, 17, 10, 20, 30, 40, 50, 60, 70, 80)


def download(relative_path: str) -> None:
    destination = DEST / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        print(f"Downloading {relative_path}", flush=True)
        urlretrieve(f"{BASE}/{relative_path}", destination)


if __name__ == "__main__":
    download("transforms_train.json")
    for frame_id in FRAME_IDS:
        download(f"train/r_{frame_id}.png")
    print(f"Benchmark data ready at {DEST}")
