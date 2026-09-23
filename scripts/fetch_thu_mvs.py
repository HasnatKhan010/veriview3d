"""Download and safely extract the THU-MVS Dog RGB real-photo pilot.

The university hosts the source images and ground-truth mesh. Downloaded data
stays under ignored data/ and is not redistributed with this repository.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://www.aoki.ecei.tohoku.ac.jp/mvs"
ARCHIVES = {
    "Dog_RGB.zip": f"{BASE}/Dog_RGB.zip",
    "dog_ground-truth.zip": f"{BASE}/dog_ground-truth.zip",
}
MAX_UNCOMPRESSED_BYTES = 2_000_000_000


def extract_verified(archive: Path, target: Path) -> tuple[int, int]:
    """Reject traversal, links, oversized members and excessive total size."""
    target = target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as packed:
        members = packed.infolist()
        total = sum(member.file_size for member in members)
        if total > MAX_UNCOMPRESSED_BYTES:
            raise ValueError(f"Archive expands beyond {MAX_UNCOMPRESSED_BYTES} bytes")
        for member in members:
            relative = Path(member.filename.replace("\\", "/"))
            destination = (target / relative).resolve()
            if relative.is_absolute() or ".." in relative.parts or not destination.is_relative_to(target):
                raise ValueError(f"Unsafe archive path: {member.filename}")
            # Unix symlink file mode in the upper 16 bits of external_attr.
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Archive link is unsupported: {member.filename}")
        for member in members:
            destination = target / Path(member.filename.replace("\\", "/"))
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with packed.open(member) as source, destination.open("wb") as output:
                while chunk := source.read(1024 * 1024):
                    output.write(chunk)
        return len(members), total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-ground-truth", action="store_true")
    args = parser.parse_args()
    root = ROOT / "data" / "thu_mvs_dog"
    root.mkdir(parents=True, exist_ok=True)
    chosen = ["Dog_RGB.zip"] + (["dog_ground-truth.zip"] if args.with_ground_truth else [])
    for name in chosen:
        path = root / name
        if not path.is_file():
            print(f"Downloading {name} from {ARCHIVES[name]}", flush=True)
            temporary = path.with_suffix(path.suffix + ".part")
            urlretrieve(ARCHIVES[name], temporary)
            temporary.replace(path)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        count, bytes_uncompressed = extract_verified(path, root / "extracted")
        print(f"{name}: sha256={digest}, members={count}, uncompressed={bytes_uncompressed}", flush=True)
    print(f"Data is local at {root / 'extracted'}")


if __name__ == "__main__":
    main()
