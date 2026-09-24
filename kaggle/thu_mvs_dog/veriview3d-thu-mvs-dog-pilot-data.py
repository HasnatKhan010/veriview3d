"""Retrieve a small real-photo subset and calibration files from THU-MVS Dog."""

import json
from pathlib import Path, PurePosixPath
import shutil
import time
from urllib.request import urlopen
import zipfile

from PIL import Image

URL = "https://www.aoki.ecei.tohoku.ac.jp/mvs/Dog_RGB.zip"
WORK = Path("/kaggle/working")
ARCHIVE = WORK / "Dog_RGB.zip"
OUT = WORK / "dog_pilot"
OUT.mkdir(exist_ok=True)

start = time.perf_counter()
with urlopen(URL, timeout=60) as source, ARCHIVE.open("wb") as output:
    downloaded = 0
    while chunk := source.read(1024 * 1024):
        output.write(chunk)
        downloaded += len(chunk)
        if downloaded // 10_000_000 != (downloaded - len(chunk)) // 10_000_000:
            print(f"Downloaded {downloaded / 1_000_000:.1f} MB in {time.perf_counter()-start:.1f} s", flush=True)

with zipfile.ZipFile(ARCHIVE) as packed:
    members = packed.infolist()
    manifest = [{"name": m.filename, "size": m.file_size} for m in members]
    (OUT / "archive_manifest.json").write_text(json.dumps(manifest, indent=2))
    photos = sorted(
        (m for m in members if PurePosixPath(m.filename).suffix.lower() in {".jpg", ".jpeg", ".png"}),
        key=lambda member: member.filename,
    )
    if len(photos) < 12:
        raise RuntimeError(f"Expected at least 12 photographs, found {len(photos)}")
    positions = sorted(set(round(i * (len(photos) - 1) / 11) for i in range(12)))
    chosen = [photos[i] for i in positions]
    extras = [m for m in members if PurePosixPath(m.filename).suffix.lower()
              in {".txt", ".json", ".xml", ".nvm", ".csv"} and m.file_size < 5_000_000]
    selected = chosen + extras
    for member in selected:
        relative = PurePosixPath(member.filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"Unsafe ZIP entry: {member.filename}")
        destination = OUT.joinpath(*relative.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if member in chosen:
            with packed.open(member) as source:
                image = Image.open(source).convert("RGB")
                image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                image.save(destination, format="JPEG", quality=88, optimize=True)
        else:
            with packed.open(member) as source, destination.open("wb") as output:
                shutil.copyfileobj(source, output)

report = {
    "source": URL,
    "source_bytes": downloaded,
    "photo_total": len(photos),
    "selected_photo_names": [m.filename for m in chosen],
    "selected_auxiliary_names": [m.filename for m in extras],
    "exported_photo_max_dimension": 1024,
    "total_seconds": round(time.perf_counter() - start, 2),
}
(OUT / "report.json").write_text(json.dumps(report, indent=2))
ARCHIVE.unlink()  # Keep only the compact pilot output in the private kernel.
print(json.dumps(report, indent=2), flush=True)
