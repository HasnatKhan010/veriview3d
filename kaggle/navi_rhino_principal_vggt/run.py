"""Check whether camera-centered source crops improve four-view VGGT poses.

Uses the same four source photos and VGGT checkpoint as the object-centered
baseline. Oracle input masks and annotated principal points define this crop.
The four annotated input camera centers are used only for in-sample diagnostic
alignment, not inference. Held-out frames are absent from this mounted dataset.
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
WORK = Path("/kaggle/working")
matches = list(Path("/kaggle/input").rglob("camera_crop_manifest.json"))
if len(matches) != 1:
    raise RuntimeError(f"Expected one private camera-crop manifest, found {matches}")
DATA = matches[0].parent
manifest = json.loads(matches[0].read_text())
ids = manifest["input_ids"]
assert ids == [6, 13, 14, 22]
assert manifest["reserved_heldout_ids"] == [17, 18, 23, 25, 27, 28, 29, 30]
assert manifest["principal_crop_margin"] == 1.2
by_id = {row["frame_id"]: row for row in manifest["frames"]}
assert torch.cuda.is_available(), "CUDA GPU required"

source_zip = WORK / "vggt_source.zip"
urlretrieve(f"https://github.com/facebookresearch/vggt/archive/{VGGT_COMMIT}.zip", source_zip)
with zipfile.ZipFile(source_zip) as archive:
    archive.extractall(WORK)
sys.path.insert(0, str(WORK / f"vggt-{VGGT_COMMIT}"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "einops", "safetensors", "huggingface_hub"], check=True)
from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402


def camera_centers(matrices):
    return np.stack([-matrix[:3, :3].T @ matrix[:3, 3] for matrix in matrices])


def align_diagnostic(predicted, target):
    predicted_mean, target_mean = predicted.mean(0), target.mean(0)
    predicted_zero, target_zero = predicted - predicted_mean, target - target_mean
    u, singular, vt = np.linalg.svd(predicted_zero.T @ target_zero)
    correction = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
    rotation = u @ correction @ vt
    scale = float(np.trace(np.diag(singular) @ correction) / np.sum(predicted_zero**2))
    fitted = scale * predicted_zero @ rotation + target_mean
    radius = float(np.sqrt(np.mean(np.sum(target_zero**2, axis=1))))
    rms = float(np.sqrt(np.mean(np.sum((fitted - target)**2, axis=1))) / radius)
    return rms, rotation


model = VGGT.from_pretrained("facebook/VGGT-1B").eval().to("cuda:0")
source_files = []
for frame_id in ids:
    image = Image.open(DATA / f"principal_{frame_id:03}.png").convert("RGB")
    path = WORK / f"principal_rgb_{frame_id:03}.png"
    image.save(path)
    source_files.append(str(path))
start = time.perf_counter()
images = load_and_preprocess_images(source_files).to("cuda:0")
torch.cuda.reset_peak_memory_stats(0)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    predictions = model(images)
    extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
torch.cuda.synchronize(0)

viewmats = extrinsic.squeeze(0).float().cpu().numpy()
ks = intrinsic.squeeze(0).float().cpu().numpy()
target_viewmats = np.stack([np.asarray(by_id[frame_id]["world_to_camera_opencv"]) for frame_id in ids])
center_rms, rotation = align_diagnostic(camera_centers(viewmats), camera_centers(target_viewmats))
predicted_forward = np.stack([matrix[:3, :3].T @ [0, 0, 1] for matrix in viewmats])
target_forward = np.stack([matrix[:3, :3].T @ [0, 0, 1] for matrix in target_viewmats])
forward_cos = np.sum((predicted_forward @ rotation) * target_forward, axis=1)
forward_errors = np.degrees(np.arccos(np.clip(forward_cos, -1, 1)))

points = predictions["world_points"].squeeze(0).float().cpu().numpy()
confidence = predictions["world_points_conf"].squeeze(0).float().cpu().numpy()
colors = images.float().cpu().numpy().transpose(0, 2, 3, 1)
height, width = points.shape[1:3]
masks = np.stack([
    np.asarray(Image.open(DATA / f"principal_{frame_id:03}.png").getchannel("A").resize(
        (width, height), Image.Resampling.NEAREST,
    )) > 127 for frame_id in ids
])
points = points[:, ::5, ::5, :].reshape(-1, 3)
confidence = confidence[:, ::5, ::5].reshape(-1)
colors = colors[:, ::5, ::5, :].reshape(-1, 3)
foreground = masks[:, ::5, ::5].reshape(-1)
valid = foreground & np.isfinite(points).all(axis=1) & np.isfinite(confidence)
if not valid.any():
    raise RuntimeError("No valid foreground points")
cutoff = float(np.quantile(confidence[valid], 0.25))
valid &= confidence >= cutoff
points = points[valid]
rgb = np.clip(colors[valid] * 255, 0, 255).astype(np.uint8)
with (WORK / "rhino_principal_crop.ply").open("w", encoding="ascii") as stream:
    stream.write(
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    for xyz, color in zip(points, rgb):
        stream.write(f"{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} {color[0]} {color[1]} {color[2]}\n")

report = {
    "dataset": manifest["dataset"],
    "input_ids": ids,
    "reserved_heldout_ids": manifest["reserved_heldout_ids"],
    "preprocessing": "principal-point-centered square, 1.2x mask-enclosing side",
    "oracle_inputs": "annotated input masks and principal points for cropping; four annotated input camera centers for in-sample diagnostic alignment",
    "vggt_commit": VGGT_COMMIT,
    "predicted_world_to_camera_opencv": viewmats.tolist(),
    "predicted_intrinsics_px": ks.tolist(),
    "input_center_rms_after_annotated_sim3": round(center_rms, 6),
    "input_forward_error_degrees_after_sim3": np.round(forward_errors, 3).tolist(),
    "point_count": int(len(points)),
    "gpu": torch.cuda.get_device_name(0),
    "peak_pytorch_allocated_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
    "elapsed_seconds_from_preprocess": round(time.perf_counter() - start, 2),
}
(WORK / "navi_rhino_principal_vggt_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps({key: value for key, value in report.items() if not key.startswith("predicted_")}, indent=2), flush=True)
