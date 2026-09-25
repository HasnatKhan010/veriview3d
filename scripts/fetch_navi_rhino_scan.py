"""Stream the official NAVI v1.0 archive to the rhino's private 3D scan.

Only files in this one scan directory are saved. The archive is not retained.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
URL = "https://storage.googleapis.com/gresearch/navi-dataset/navi_v1.0.tar.gz"
PREFIX = "navi_v1.0/schleich_african_black_rhino/3d_scan/"
OUT = ROOT / "data" / "navi_rhino" / "scan_v1"
MAX_STREAM_BYTES = 1_000_000_000
MAX_MEMBER_BYTES = 100_000_000
MAX_TOTAL_BYTES = 200_000_000
ALLOWED_SUFFIXES = {".obj", ".mtl", ".glb", ".jpg", ".jpeg", ".png"}


class CountingReader:
    def __init__(self, stream):
        self.stream = stream
        self.bytes_read = 0

    def read(self, count=-1):
        block = self.stream.read(count)
        self.bytes_read += len(block)
        if self.bytes_read > MAX_STREAM_BYTES:
            raise ValueError("Scan was not found within the bounded archive stream")
        return block


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    saved = []
    total = 0
    entered = False
    with urlopen(URL, timeout=90) as response:
        reader = CountingReader(response)
        with tarfile.open(fileobj=reader, mode="r|gz") as archive:
            for member in archive:
                if not member.name.startswith(PREFIX):
                    if entered:
                        break
                    continue
                entered = True
                if not member.isfile():
                    continue
                relative = PurePosixPath(member.name[len(PREFIX):])
                if (len(relative.parts) != 1 or relative.name in {"", ".", ".."} or
                        relative.suffix.lower() not in ALLOWED_SUFFIXES):
                    raise ValueError(f"Unexpected scan member: {member.name}")
                if member.size > MAX_MEMBER_BYTES or total + member.size > MAX_TOTAL_BYTES:
                    raise ValueError("Scan exceeds file-size limit")
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Missing payload: {member.name}")
                destination = OUT / relative.name
                part = OUT / (relative.name + ".part")
                digest = hashlib.sha256()
                with part.open("wb") as output:
                    remaining = member.size
                    while remaining:
                        block = source.read(min(1024 * 1024, remaining))
                        if not block:
                            raise ValueError(f"Truncated payload: {member.name}")
                        output.write(block)
                        digest.update(block)
                        remaining -= len(block)
                part.replace(destination)
                total += member.size
                saved.append({"name": relative.name, "bytes": member.size, "sha256": digest.hexdigest()})
                print(f"saved {relative.name}: {member.size} bytes", flush=True)
        compressed_bytes = reader.bytes_read
    expected = "schleich_african_black_rhino.obj"
    if expected not in {row["name"] for row in saved}:
        raise RuntimeError(f"Official scan OBJ was not found; saved {saved}")
    report = {"source_url": URL, "scene_prefix": PREFIX,
              "compressed_bytes_streamed": compressed_bytes,
              "extracted_bytes": total, "files": saved}
    (OUT / "fetch_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
