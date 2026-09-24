"""Stream one official NAVI multiview scene without saving the 16 GB archive.

The pilot is a fixed, camera-moving rhino scene. Images, masks and annotations
stay in ignored data/; the script stops at the first tar member outside it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
URL = "https://storage.googleapis.com/gresearch/navi-dataset/navi_v1.0.tar.gz"
PREFIX = "navi_v1.0/schleich_african_black_rhino/multiview-08-pixel_4xl/"
OUT = ROOT / "data" / "navi_rhino" / "multiview-08-pixel_4xl"
MAX_MEMBER_BYTES = 20_000_000
MAX_TOTAL_BYTES = 500_000_000


class CountingReader:
    def __init__(self, stream):
        self.stream = stream
        self.bytes_read = 0

    def read(self, count=-1):
        data = self.stream.read(count)
        self.bytes_read += len(data)
        return data


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    saved = []
    total = 0
    entered = False
    with urlopen(URL, timeout=60) as response:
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
                if (relative.is_absolute() or ".." in relative.parts or
                    len(relative.parts) != 2 and str(relative) != "annotations.json"):
                    raise ValueError(f"Unexpected archive member: {member.name}")
                if str(relative) != "annotations.json" and relative.parts[0] not in {"images", "masks"}:
                    continue
                if member.size > MAX_MEMBER_BYTES or total + member.size > MAX_TOTAL_BYTES:
                    raise ValueError("Pilot exceeds size limit")
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Missing tar payload: {member.name}")
                destination = OUT.joinpath(*relative.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with destination.open("wb") as output:
                    remaining = member.size
                    while remaining:
                        chunk = source.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise ValueError(f"Truncated tar payload: {member.name}")
                        output.write(chunk)
                        digest.update(chunk)
                        remaining -= len(chunk)
                total += member.size
                saved.append({"name": str(relative), "bytes": member.size, "sha256": digest.hexdigest()})
        compressed_bytes = reader.bytes_read
    annotations = OUT / "annotations.json"
    if not annotations.is_file():
        raise RuntimeError("NAVI scene annotations not found")
    rows = json.loads(annotations.read_text())
    image_count = len(list((OUT / "images").glob("*.jpg")))
    mask_count = len(list((OUT / "masks").glob("*.png")))
    if image_count < 13 or mask_count != image_count:
        raise RuntimeError(f"Incomplete scene: {image_count} images, {mask_count} masks")
    report = {
        "source_url": URL,
        "scene_prefix": PREFIX,
        "compressed_bytes_streamed": compressed_bytes,
        "extracted_bytes": total,
        "annotation_rows": len(rows),
        "image_count": image_count,
        "mask_count": mask_count,
        "files": saved,
    }
    (OUT / "fetch_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "files"}, indent=2))


if __name__ == "__main__":
    main()
