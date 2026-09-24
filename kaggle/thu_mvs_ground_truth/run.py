"""Inspect the official THU-MVS Dog ground-truth archive privately.

This reports format and size only. The scan is neither published nor included
in the repository, and no geometry metric is claimed before alignment.
"""

import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen
import zipfile

URL = "https://www.aoki.ecei.tohoku.ac.jp/mvs/dog_ground-truth.zip"
WORK = Path("/kaggle/working")
ARCHIVE = WORK / "dog_ground-truth.zip"
start = time.perf_counter()
digest = hashlib.sha256()
downloaded = 0
with urlopen(URL, timeout=60) as response, ARCHIVE.open("wb") as output:
    while chunk := response.read(1024 * 1024):
        downloaded += len(chunk)
        if downloaded > 100_000_000:
            raise ValueError("Unexpected archive size")
        digest.update(chunk)
        output.write(chunk)
with zipfile.ZipFile(ARCHIVE) as packed:
    members = [
        {"name": member.filename, "uncompressed_bytes": member.file_size}
        for member in packed.infolist()
    ]
report = {
    "url": URL,
    "archive_bytes": downloaded,
    "sha256": digest.hexdigest(),
    "members": members,
    "download_seconds": round(time.perf_counter() - start, 2),
}
(WORK / "dog_ground_truth_manifest.json").write_text(json.dumps(report, indent=2))
ARCHIVE.unlink()
print(json.dumps(report, indent=2), flush=True)
