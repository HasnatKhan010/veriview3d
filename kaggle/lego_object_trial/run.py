"""Four-view object test on a public NeRF synthetic Lego scene.

Downloads only four pinned input images and metadata. Measures pose consistency
and exports foreground points. It does not claim a clean mesh or hidden geometry.
"""

import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlretrieve
import zipfile

import numpy as np
from PIL import Image
import torch
import cv2


VGGT_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"
DATA_COMMIT = "68ab61d46f109b192f9a519c4bc5a646e1669db0"
FRAME_IDS = (0, 89, 32, 17)
HELDOUT_IDS = (10, 20, 30, 40, 50, 60, 70, 80)
WORK = Path("/kaggle/working")
SOURCE_ZIP = WORK / "vggt_source.zip"
SOURCE_DIR = WORK / f"vggt-{VGGT_COMMIT}"
IMAGE_DIR = WORK / "lego_images"
IMAGE_DIR.mkdir(exist_ok=True)

assert torch.cuda.is_available(), "CUDA GPU required"
urlretrieve(f"https://github.com/facebookresearch/vggt/archive/{VGGT_COMMIT}.zip", SOURCE_ZIP)
with zipfile.ZipFile(SOURCE_ZIP) as archive:
    archive.extractall(WORK)
sys.path.insert(0, str(SOURCE_DIR))
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "einops", "safetensors", "huggingface_hub"],
    check=True,
)

base = (
    "https://huggingface.co/datasets/phuckstnk63/nerf-synthetic/resolve/"
    f"{DATA_COMMIT}/nerf_synthetic/lego"
)
urlretrieve(f"{base}/transforms_train.json", WORK / "transforms_train.json")
for index in (*FRAME_IDS, *HELDOUT_IDS):
    urlretrieve(f"{base}/train/r_{index}.png", IMAGE_DIR / f"r_{index}.png")

from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402


paths = [str(IMAGE_DIR / f"r_{i}.png") for i in FRAME_IDS]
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
height, width = images.shape[-2:]
masks = np.stack(
    [
        np.asarray(Image.open(path).getchannel("A").resize((width, height), Image.Resampling.NEAREST)) > 128
        for path in paths
    ]
)

points = points[:, ::5, ::5, :].reshape(-1, 3)
confidence = confidence[:, ::5, ::5].reshape(-1)
colors = colors[:, ::5, ::5, :].reshape(-1, 3)
foreground = masks[:, ::5, ::5].reshape(-1)
valid = foreground & np.isfinite(points).all(axis=1) & np.isfinite(confidence)
cutoff = float(np.quantile(confidence[valid], 0.25))
valid &= confidence >= cutoff
points = points[valid]
colors = np.clip(colors[valid] * 255, 0, 255).astype(np.uint8)

ply_path = WORK / "lego_four_view_points.ply"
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

# Compare predicted camera centers with known synthetic centers after a
# similarity alignment; monocular reconstruction has an arbitrary global frame.
frames = json.loads((WORK / "transforms_train.json").read_text())["frames"]
by_path = {frame["file_path"].split("/")[-1]: frame for frame in frames}
gt_centers = np.array(
    [np.asarray(by_path[f"r_{i}"]["transform_matrix"])[:3, 3] for i in FRAME_IDS],
    dtype=np.float64,
)
pred_extrinsic = extrinsic.squeeze(0).float().cpu().numpy()
pred_centers = np.array(
    [-matrix[:3, :3].T @ matrix[:3, 3] for matrix in pred_extrinsic],
    dtype=np.float64,
)
pred_mean, gt_mean = pred_centers.mean(axis=0), gt_centers.mean(axis=0)
pred_zero, gt_zero = pred_centers - pred_mean, gt_centers - gt_mean
u, singular, vt = np.linalg.svd(pred_zero.T @ gt_zero)
sign = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
rotation = u @ sign @ vt
scale = float(np.trace(np.diag(singular) @ sign) / np.sum(pred_zero**2))
aligned = scale * pred_zero @ rotation + gt_mean
gt_radius = float(np.sqrt(np.mean(np.sum(gt_zero**2, axis=1))))
pose_error = float(np.sqrt(np.mean(np.sum((aligned - gt_centers) ** 2, axis=1))) / gt_radius)

# Export camera estimates so later tests can reproduce and audit alignment.
pred_intrinsic = intrinsic.squeeze(0).float().cpu().numpy()
camera_export = {
    "input_ids": list(FRAME_IDS),
    "predicted_world_to_camera_opencv": pred_extrinsic.tolist(),
    "predicted_intrinsics_518px": pred_intrinsic.tolist(),
    "alignment_predicted_to_gt": {
        "scale": scale,
        "predicted_camera_mean": pred_mean.tolist(),
        "gt_camera_mean": gt_mean.tolist(),
        "row_vector_rotation": rotation.tolist(),
        "formula": "gt_xyz = scale * (pred_xyz - pred_mean) @ rotation + gt_mean",
    },
}
(WORK / "camera_estimates.json").write_text(json.dumps(camera_export, indent=2), encoding="utf-8")


def project_opencv(xyz, world_to_camera, k, image_size):
    camera = xyz @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    depth = camera[:, 2]
    safe = np.maximum(depth, 1e-6)
    px = np.rint(k[0, 0] * camera[:, 0] / safe + k[0, 2]).astype(np.int32)
    py = np.rint(k[1, 1] * camera[:, 1] / safe + k[1, 2]).astype(np.int32)
    good = (depth > 0) & (px >= 0) & (px < image_size) & (py >= 0) & (py < image_size)
    return px, py, good


def project_nerf(xyz, camera_to_world, focal, image_size):
    camera = (xyz - camera_to_world[:3, 3]) @ camera_to_world[:3, :3]
    depth = -camera[:, 2]
    safe = np.maximum(depth, 1e-6)
    px = np.rint(focal * camera[:, 0] / safe + image_size / 2).astype(np.int32)
    py = np.rint(-focal * camera[:, 1] / safe + image_size / 2).astype(np.int32)
    good = (depth > 0) & (px >= 0) & (px < image_size) & (py >= 0) & (py < image_size)
    return px, py, good


# Experimental predicted-camera visual hull. Bounding region is derived only
# from predicted foreground points. The GT input camera centers above are used
# for global alignment to the held-out GT frame, so this is not a deployable
# metric for real photos and must not be compared without that qualification.
low, high = np.percentile(points, [1, 99], axis=0)
padding = np.maximum((high - low) * 0.2, 0.01)
axes = [np.linspace(a - p, b + p, 128, dtype=np.float32) for a, b, p in zip(low, high, padding)]
voxels = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
occupied = np.ones(len(voxels), dtype=bool)
for view_index, frame_id in enumerate(FRAME_IDS):
    input_mask = masks[view_index]
    for first in range(0, len(voxels), 200_000):
        last = min(first + 200_000, len(voxels))
        px, py, good = project_opencv(
            voxels[first:last], pred_extrinsic[view_index], pred_intrinsic[view_index], width
        )
        inside = np.zeros(last - first, dtype=bool)
        inside[good] = input_mask[py[good], px[good]]
        occupied[first:last] &= inside

predicted_hull = voxels[occupied]
hull_report = {
    "method": "visual hull from four masks and VGGT-estimated input cameras",
    "bbox_source": "1st-99th percentile of VGGT foreground points plus 20 percent padding",
    "alignment": "Sim(3) fit using ground-truth centers of the four input cameras",
    "grid_resolution": 128,
    "surviving_voxels": int(len(predicted_hull)),
    "heldout_ids": list(HELDOUT_IDS),
    "per_view": [],
}
if len(predicted_hull):
    aligned_hull = scale * (predicted_hull - pred_mean) @ rotation + gt_mean
    image_size = 800
    focal = image_size / (2 * np.tan(json.loads((WORK / "transforms_train.json").read_text())["camera_angle_x"] / 2))
    for frame_id in HELDOUT_IDS:
        reference = np.asarray(Image.open(IMAGE_DIR / f"r_{frame_id}.png").getchannel("A")) > 127
        gt_pose = np.asarray(by_path[f"r_{frame_id}"]["transform_matrix"], dtype=np.float64)
        px, py, good = project_nerf(aligned_hull, gt_pose, focal, image_size)
        rendered = np.zeros((image_size, image_size), dtype=np.uint8)
        rendered[py[good], px[good]] = 255
        rendered = cv2.dilate(rendered, np.ones((5, 5), np.uint8)) > 0
        overlap = np.logical_and(reference, rendered).sum()
        union = np.logical_or(reference, rendered).sum()
        iou = float(overlap / union) if union else 1.0
        hull_report["per_view"].append({"frame_id": frame_id, "silhouette_iou": round(iou, 5)})
        cv2.imwrite(str(WORK / f"estimated_hull_r_{frame_id}.png"), rendered.astype(np.uint8) * 255)
    hull_report["mean_silhouette_iou"] = round(
        float(np.mean([entry["silhouette_iou"] for entry in hull_report["per_view"]])), 5
    )
else:
    hull_report["failure"] = "No voxels survived predicted-camera silhouette carving"
(WORK / "estimated_camera_hull_report.json").write_text(json.dumps(hull_report, indent=2), encoding="utf-8")

report = {
    "purpose": "single synthetic object feasibility test, not final benchmark",
    "dataset": "NeRF synthetic Lego via Hugging Face mirror; license to verify before redistribution",
    "dataset_commit": DATA_COMMIT,
    "vggt_commit": VGGT_COMMIT,
    "model": "facebook/VGGT-1B",
    "frames": list(FRAME_IDS),
    "gpu": torch.cuda.get_device_name(0),
    "image_shape": list(images.shape),
    "foreground_point_count": int(len(points)),
    "confidence_quartile_cutoff": cutoff,
    "normalized_camera_center_rms": pose_error,
    "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
    "elapsed_seconds": round(time.perf_counter() - start, 2),
    "estimated_camera_hull": hull_report,
}
(WORK / "lego_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2), flush=True)
