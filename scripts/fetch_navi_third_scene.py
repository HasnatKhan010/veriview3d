"""Stream the first new-object NAVI v1.0 multiview scene into private data/.

Archive order is the predeclared source-only choice; no images are scored here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
URL = "https://storage.googleapis.com/gresearch/navi-dataset/navi_v1.0.tar.gz"
OUT = ROOT / "data" / "navi_third"
EXCLUDED_OBJECTS = {"schleich_african_black_rhino", "paper_weight_flowers_showpiece"}
MAX_STREAM_BYTES = 2_000_000_000
MAX_MEMBER_BYTES = 20_000_000
MAX_TOTAL_BYTES = 500_000_000


class CountingReader:
    def __init__(self, stream):
        self.stream = stream
        self.bytes_read = 0

    def read(self, count=-1):
        block = self.stream.read(count)
        self.bytes_read += len(block)
        if self.bytes_read > MAX_STREAM_BYTES:
            raise ValueError("No third-object multiview scene within the bounded archive stream")
        return block


def scene_parts(name: str) -> tuple[str, str] | None:
    parts = PurePosixPath(name).parts
    if (len(parts) < 3 or parts[0] != "navi_v1.0" or
            parts[1] in EXCLUDED_OBJECTS or
            not parts[2].startswith("multiview-")):
        return None
    if any(part in {"", ".", ".."} for part in parts[:3]):
        raise ValueError(f"Invalid archive path: {name}")
    return parts[1], parts[2]


def main() -> None:
    selected = None
    saved = []
    total = 0
    with urlopen(URL, timeout=90) as response:
        reader = CountingReader(response)
        with tarfile.open(fileobj=reader, mode="r|gz") as archive:
            for member in archive:
                candidate = scene_parts(member.name)
                if selected is None:
                    if candidate is None:
                        continue
                    selected = candidate
                    print(f"selected {selected[0]}/{selected[1]} at byte {reader.bytes_read}", flush=True)
                elif candidate != selected:
                    break
                if not member.isfile():
                    continue
                parts = PurePosixPath(member.name).parts
                relative = parts[3:]
                if (len(relative) != 2 and relative != ("annotations.json",)) or any(
                        part in {"", ".", ".."} for part in relative):
                    raise ValueError(f"Unexpected archive member: {member.name}")
                if relative != ("annotations.json",) and relative[0] not in {"images", "masks"}:
                    continue
                if member.size > MAX_MEMBER_BYTES or total + member.size > MAX_TOTAL_BYTES:
                    raise ValueError("Third scene exceeds file-size limit")
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Missing payload: {member.name}")
                destination = OUT / selected[0] / selected[1] / Path(*relative)
                destination.parent.mkdir(parents=True, exist_ok=True)
                part = destination.with_name(destination.name + ".part")
                sha = hashlib.sha256()
                with part.open("wb") as output:
                    remaining = member.size
                    while remaining:
                        block = source.read(min(1024 * 1024, remaining))
                        if not block:
                            raise ValueError(f"Truncated payload: {member.name}")
                        output.write(block)
                        sha.update(block)
                        remaining -= len(block)
                part.replace(destination)
                saved.append({"name": "/".join(relative), "bytes": member.size, "sha256": sha.hexdigest()})
                total += member.size
        compressed_bytes = reader.bytes_read
    if selected is None:
        raise RuntimeError("No new-object multiview scene found")
    scene_dir = OUT / selected[0] / selected[1]
    annotation_path = scene_dir / "annotations.json"
    if not annotation_path.is_file():
        raise RuntimeError("Selected scene has no annotations")
    rows = json.loads(annotation_path.read_text(encoding="utf-8"))
    images = list((scene_dir / "images").glob("*.jpg"))
    masks = list((scene_dir / "masks").glob("*.png"))
    if len(rows) < 12 or len(images) != len(rows) or len(masks) != len(rows):
        raise RuntimeError(f"Incomplete scene: {len(rows)} annotations, {len(images)} images, {len(masks)} masks")
    report = {"source_url": URL, "selection_rule": "first multiview scene in v1.0 archive order excluding rhino and paperweight development object IDs",
              "object_id": selected[0], "scene": selected[1],
              "compressed_bytes_streamed": compressed_bytes, "extracted_bytes": total,
              "annotation_rows": len(rows), "image_count": len(images), "mask_count": len(masks),
              "files": saved}
    (OUT / "fetch_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "files"}, indent=2))


if __name__ == "__main__":
    main()
