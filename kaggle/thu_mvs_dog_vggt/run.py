"""Four-view VGGT point-cloud feasibility on real THU-MVS Dog photographs.

The university RGB ZIP has no camera metadata. This run measures resource use
and exports a provisional object point cloud; it cannot score pose/geometry.
"""

import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlretrieve
import zipfile

import numpy as np
from PIL import Image
import torch

VGGT_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"
DATA_URL = "https://www.aoki.ecei.tohoku.ac.jp/mvs/Dog_RGB.zip"
INPUT_IDS = (1, 14, 27, 40)
HELDOUT_IDS = (7, 20, 33, 46, 59, 72)
WORK = Path("/kaggle/working")
IMAGE_DIR = WORK / "dog_inputs"
IMAGE_DIR.mkdir(exist_ok=True)

assert torch.cuda.is_available(), "CUDA GPU required"
source_zip = WORK / "vggt_source.zip"
urlretrieve(f"https://github.com/facebookresearch/vggt/archive/{VGGT_COMMIT}.zip", source_zip)
with zipfile.ZipFile(source_zip) as archive:
    archive.extractall(WORK)
sys.path.insert(0, str(WORK / f"vggt-{VGGT_COMMIT}"))
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "einops", "safetensors", "huggingface_hub"],
    check=True,
)

dog_zip = WORK / "Dog_RGB.zip"
urlretrieve(DATA_URL, dog_zip)
with zipfile.ZipFile(dog_zip) as archive:
    for frame_id in INPUT_IDS:
        name = f"im_{frame_id:04d}.JPG"
        with archive.open(f"Dog_RGB/{name}") as source:
            image = Image.open(source).convert("RGB")
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            image.save(IMAGE_DIR / name, format="JPEG", quality=90)
dog_zip.unlink()

from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

paths = [str(IMAGE_DIR / f"im_{i:04d}.JPG") for i in INPUT_IDS]
start = time.perf_counter()
model = VGGT.from_pretrained("facebook/VGGT-1B").eval().to("cuda:0")
images = load_and_preprocess_images(paths).to("cuda:0")
torch.cuda.reset_peak_memory_stats(0)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    predictions = model(images)
    extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
torch.cuda.synchronize(0)

points = predictions["world_points"].squeeze(0).float().cpu().numpy()
confidence = predictions["world_points_conf"].squeeze(0).float().cpu().numpy()
colors = images.float().cpu().numpy().transpose(0, 2, 3, 1)
points = points[:, ::5, ::5, :].reshape(-1, 3)
confidence = confidence[:, ::5, ::5].reshape(-1)
colors = colors[:, ::5, ::5, :].reshape(-1, 3)
blue = (colors[:, 2] > 1.25 * colors[:, 0]) & (colors[:, 2] > 1.12 * colors[:, 1]) & (colors[:, 2] > 0.25)
foreground = ~blue & (colors.sum(axis=1) > 0.25)
valid = foreground & np.isfinite(points).all(axis=1) & np.isfinite(confidence)
if not valid.any():
    raise RuntimeError("No foreground points passed the provisional blue-screen filter")
cutoff = float(np.quantile(confidence[valid], 0.25))
valid &= confidence >= cutoff
points = points[valid]
rgb = np.clip(colors[valid] * 255, 0, 255).astype(np.uint8)

with (WORK / "dog_foreground_points.ply").open("w", encoding="ascii") as stream:
    stream.write(
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    for xyz, color in zip(points, rgb):
        stream.write(f"{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} {color[0]} {color[1]} {color[2]}\n")

report = {
    "source": DATA_URL,
    "vggt_commit": VGGT_COMMIT,
    "input_ids": list(INPUT_IDS),
    "reserved_heldout_ids": list(HELDOUT_IDS),
    "point_filter": "provisional blue-background threshold plus top 75 percent foreground confidence",
    "point_count": int(len(points)),
    "gpu": torch.cuda.get_device_name(0),
    "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
    "elapsed_seconds_from_model_load": round(time.perf_counter() - start, 2),
    "limitations": "No official camera poses in RGB ZIP, no calibrated mesh comparison, no held-out rendering, and no validated segmentation",
    "predicted_world_to_camera_opencv": extrinsic.squeeze(0).float().cpu().numpy().tolist(),
    "predicted_intrinsics_518px": intrinsic.squeeze(0).float().cpu().numpy().tolist(),
}
(WORK / "thu_mvs_dog_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps({key: value for key, value in report.items() if not key.startswith("predicted_")}, indent=2), flush=True)
