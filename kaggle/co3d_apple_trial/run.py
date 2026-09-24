"""VGGT feasibility on four real CO3D apple photographs.

The point filter is a red-color heuristic. Camera-center alignment uses CO3D
annotations for diagnosis only. No mesh or held-out appearance claim is made.
"""

import gzip
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlretrieve
import zipfile

import numpy as np
import torch

VGGT_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"
DATA_COMMIT = "fff2fa3a993cfe93d4534df44a0e85aaa477bae3"
SEQUENCE = "110_13051_23361"
FRAME_IDS = (40, 80, 120, 160)
WORK = Path("/kaggle/working")
IMAGE_DIR = WORK / "apple_images"
IMAGE_DIR.mkdir(exist_ok=True)
BASE = (
    "https://huggingface.co/datasets/happy8825/co3d-annotations/resolve/"
    f"{DATA_COMMIT}"
)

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
for frame_id in FRAME_IDS:
    name = f"frame{frame_id:06d}.jpg"
    urlretrieve(f"{BASE}/images/apple/{SEQUENCE}/images/{name}", IMAGE_DIR / name)
urlretrieve(f"{BASE}/apple_test.jgz", WORK / "apple_test.jgz")

from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

paths = [str(IMAGE_DIR / f"frame{i:06d}.jpg") for i in FRAME_IDS]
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
red = (colors[:, 0] - colors[:, 1] > 0.20) & (colors[:, 0] - colors[:, 2] > 0.14) & (colors[:, 0] > 0.25)
valid = red & np.isfinite(points).all(axis=1) & np.isfinite(confidence)
if not valid.any():
    raise RuntimeError("The provisional red-pixel filter found no valid points")
cutoff = float(np.quantile(confidence[valid], 0.25))
valid &= confidence >= cutoff
points = points[valid]
rgb = np.clip(colors[valid] * 255, 0, 255).astype(np.uint8)

with (WORK / "apple_red_points.ply").open("w", encoding="ascii") as stream:
    stream.write(
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    for xyz, color in zip(points, rgb):
        stream.write(f"{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} {color[0]} {color[1]} {color[2]}\n")

annotations = json.load(gzip.open(WORK / "apple_test.jgz", "rt"))[SEQUENCE]
by_id = {int(Path(row["filepath"]).stem.replace("frame", "")): row for row in annotations}
gt_centers = np.stack([
    -np.asarray(by_id[i]["T"], dtype=np.float64) @ np.asarray(by_id[i]["R"], dtype=np.float64).T
    for i in FRAME_IDS
])
predicted_extrinsic = extrinsic.squeeze(0).float().cpu().numpy()
predicted_centers = np.stack([
    -matrix[:3, :3].T @ matrix[:3, 3] for matrix in predicted_extrinsic
]).astype(np.float64)
pred_mean, gt_mean = predicted_centers.mean(0), gt_centers.mean(0)
pred_zero, gt_zero = predicted_centers - pred_mean, gt_centers - gt_mean
u, singular, vt = np.linalg.svd(pred_zero.T @ gt_zero)
sign = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
rotation = u @ sign @ vt
scale = float(np.trace(np.diag(singular) @ sign) / np.sum(pred_zero**2))
aligned = scale * pred_zero @ rotation + gt_mean
radius = float(np.sqrt(np.mean(np.sum(gt_zero**2, axis=1))))
pose_rms = float(np.sqrt(np.mean(np.sum((aligned - gt_centers)**2, axis=1))) / radius)

report = {
    "dataset": "real CO3D apple sequence from unofficial Hugging Face mirror",
    "dataset_commit": DATA_COMMIT,
    "vggt_commit": VGGT_COMMIT,
    "sequence": SEQUENCE,
    "input_ids": list(FRAME_IDS),
    "input_type": "real JPEG photographs, unmasked for model inference",
    "point_filter": "red-color heuristic plus top 75 percent red-pixel confidence",
    "point_count": int(len(points)),
    "input_camera_center_rms_after_gt_sim3": round(pose_rms, 5),
    "camera_metric_caveat": "In-sample pose diagnostic fitted to all four ground-truth input centers; no held-out camera or novel-view rendering claim",
    "gpu": torch.cuda.get_device_name(0),
    "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
    "elapsed_seconds_from_model_load": round(time.perf_counter() - start, 2),
    "predicted_world_to_camera_opencv": predicted_extrinsic.tolist(),
    "predicted_intrinsics_518px": intrinsic.squeeze(0).float().cpu().numpy().tolist(),
}
(WORK / "co3d_apple_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps({key: value for key, value in report.items() if not key.startswith("predicted_")}, indent=2), flush=True)
