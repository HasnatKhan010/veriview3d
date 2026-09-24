"""Reproduce a four-view VGGT point-cloud result on a public example.

This is an environment smoke test. The LLFF flower frames are not an object
accuracy benchmark and the exported PLY is a point cloud, not an editable mesh.
"""

import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlretrieve
import zipfile

import numpy as np
import torch


COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"
FRAME_IDS = (0, 6, 12, 18)
WORK = Path("/kaggle/working")
SOURCE_ZIP = WORK / "vggt_source.zip"
SOURCE_DIR = WORK / f"vggt-{COMMIT}"
IMAGE_DIR = WORK / "smoke_images"
IMAGE_DIR.mkdir(exist_ok=True)

assert torch.cuda.is_available(), "A CUDA GPU is required for this smoke test"
print("GPU:", torch.cuda.get_device_name(0), flush=True)

urlretrieve(f"https://github.com/facebookresearch/vggt/archive/{COMMIT}.zip", SOURCE_ZIP)
with zipfile.ZipFile(SOURCE_ZIP) as archive:
    archive.extractall(WORK)
sys.path.insert(0, str(SOURCE_DIR))

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "einops", "safetensors", "huggingface_hub"],
    check=True,
)

for index in FRAME_IDS:
    filename = f"{index:03d}.png"
    urlretrieve(
        f"https://raw.githubusercontent.com/facebookresearch/vggt/{COMMIT}/examples/llff_flower/images/{filename}",
        IMAGE_DIR / filename,
    )

from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402


image_paths = [str(IMAGE_DIR / f"{i:03d}.png") for i in FRAME_IDS]
start = time.perf_counter()
model = VGGT.from_pretrained("facebook/VGGT-1B").eval().to("cuda:0")
images = load_and_preprocess_images(image_paths).to("cuda:0")

torch.cuda.reset_peak_memory_stats(0)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    predictions = model(images)
    extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
torch.cuda.synchronize(0)

points = predictions["world_points"].squeeze(0).float().cpu().numpy()
confidence = predictions["world_points_conf"].squeeze(0).float().cpu().numpy()
colors = images.float().cpu().numpy().transpose(0, 2, 3, 1)

points = points[:, ::8, ::8, :].reshape(-1, 3)
confidence = confidence[:, ::8, ::8].reshape(-1)
colors = colors[:, ::8, ::8, :].reshape(-1, 3)
valid = np.isfinite(points).all(axis=1) & np.isfinite(confidence)
cutoff = float(np.quantile(confidence[valid], 0.5))
valid &= confidence >= cutoff
points = points[valid]
colors = np.clip(colors[valid] * 255, 0, 255).astype(np.uint8)

ply_path = WORK / "four_view_points.ply"
with ply_path.open("w", encoding="ascii") as handle:
    handle.write("ply\nformat ascii 1.0\n")
    handle.write(f"element vertex {len(points)}\n")
    handle.write("property float x\nproperty float y\nproperty float z\n")
    handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    for xyz, rgb in zip(points, colors):
        handle.write(
            f"{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} "
            f"{rgb[0]} {rgb[1]} {rgb[2]}\n"
        )

report = {
    "purpose": "four-view pipeline smoke test; not an object or mesh benchmark",
    "vggt_commit": COMMIT,
    "model": "facebook/VGGT-1B",
    "frames": list(FRAME_IDS),
    "gpu": torch.cuda.get_device_name(0),
    "image_shape": list(images.shape),
    "point_count": int(len(points)),
    "confidence_median_cutoff": cutoff,
    "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
    "elapsed_seconds": round(time.perf_counter() - start, 2),
    "extrinsic_shape": list(extrinsic.shape),
    "intrinsic_shape": list(intrinsic.shape),
}
(WORK / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2), flush=True)
