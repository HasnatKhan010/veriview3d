"""Measure a small HTTP range transfer from the real-photo dataset host."""

import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

url = "https://www.aoki.ecei.tohoku.ac.jp/mvs/Dog_RGB.zip"
requested = 262_144
start = time.perf_counter()
request = Request(url, headers={"Range": f"bytes=0-{requested - 1}"})
with urlopen(request, timeout=40) as response:
    status = response.status
    data = response.read(requested + 1)
elapsed = time.perf_counter() - start
report = {
    "source": url,
    "status": status,
    "content_range": response.headers.get("Content-Range"),
    "bytes_read": len(data),
    "seconds": round(elapsed, 2),
    "megabytes_per_second": round(len(data) / 1_000_000 / elapsed, 4),
}
Path("/kaggle/working/transfer_probe.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
