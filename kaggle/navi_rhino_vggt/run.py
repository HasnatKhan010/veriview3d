"""VGGT pose/point feasibility on four frozen real NAVI rhino views.

Both variants use the same four views and alpha masks. One includes the actual
cropped background during inference, the other substitutes white. Annotated
camera centers are used for oracle diagnostics after inference only.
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
DATA_ROOT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
dataset_matches = list(DATA_ROOT.rglob("manifest.json"))
if len(dataset_matches) != 1:
    raise RuntimeError(f"Expected one NAVI manifest under {DATA_ROOT}, found {dataset_matches}; mounted dirs: {list(DATA_ROOT.iterdir())}")
DATA = dataset_matches[0].parent
print(f"NAVI dataset mounted at {DATA}", flush=True)
manifest = json.loads((DATA / "manifest.json").read_text())
ids = manifest["input_ids"]
assert ids == [6, 13, 14, 22], "Unexpected benchmark split"
by_id = {row["frame_id"]: row for row in manifest["frames"]}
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

from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402


def fit_similarity(predicted_centers, target_centers):
    pred_mean, target_mean = predicted_centers.mean(0), target_centers.mean(0)
    pred_zero = predicted_centers - pred_mean
    target_zero = target_centers - target_mean
    u, singular, vt = np.linalg.svd(pred_zero.T @ target_zero)
    correction = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
    rotation = u @ correction @ vt
    scale = float(np.trace(np.diag(singular) @ correction) / np.sum(pred_zero**2))
    aligned = scale * pred_zero @ rotation + target_mean
    radius = float(np.sqrt(np.mean(np.sum(target_zero**2, axis=1))))
    rms = float(np.sqrt(np.mean(np.sum((aligned - target_centers)**2, axis=1))) / radius)
    return rms, rotation, scale


def run_variant(name, model):
    files = []
    for frame_id in ids:
        if name == "white_background":
            files.append(str(DATA / f"white_{frame_id:03}.png"))
        else:
            image = Image.open(DATA / f"rgba_{frame_id:03}.png").convert("RGB")
            path = WORK / f"original_{frame_id:03}.png"
            image.save(path)
            files.append(str(path))
    start = time.perf_counter()
    images = load_and_preprocess_images(files).to("cuda:0")
    torch.cuda.reset_peak_memory_stats(0)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        predictions = model(images)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
    torch.cuda.synchronize(0)

    predicted_extrinsic = extrinsic.squeeze(0).float().cpu().numpy()
    predicted_centers = np.stack([
        -matrix[:3, :3].T @ matrix[:3, 3] for matrix in predicted_extrinsic
    ]).astype(np.float64)
    annotated = np.stack([np.asarray(by_id[frame_id]["world_to_camera_opencv"]) for frame_id in ids])
    target_centers = np.stack([
        -matrix[:3, :3].T @ matrix[:3, 3] for matrix in annotated
    ]).astype(np.float64)
    pose_rms, rotation, scale = fit_similarity(predicted_centers, target_centers)
    predicted_forward = np.stack([matrix[:3, :3].T @ [0, 0, 1] for matrix in predicted_extrinsic])
    target_forward = np.stack([matrix[:3, :3].T @ [0, 0, 1] for matrix in annotated])
    forward_cos = np.sum((predicted_forward @ rotation) * target_forward, axis=1)
    forward_errors = np.degrees(np.arccos(np.clip(forward_cos, -1, 1)))

    points = predictions["world_points"].squeeze(0).float().cpu().numpy()
    confidence = predictions["world_points_conf"].squeeze(0).float().cpu().numpy()
    colors = images.float().cpu().numpy().transpose(0, 2, 3, 1)
    height, width = points.shape[1:3]
    masks = np.stack([
        np.asarray(Image.open(DATA / f"rgba_{frame_id:03}.png").getchannel("A").resize(
            (width, height), Image.Resampling.NEAREST,
        )) > 127 for frame_id in ids
    ])
    points = points[:, ::5, ::5, :].reshape(-1, 3)
    confidence = confidence[:, ::5, ::5].reshape(-1)
    colors = colors[:, ::5, ::5, :].reshape(-1, 3)
    foreground = masks[:, ::5, ::5].reshape(-1)
    valid = foreground & np.isfinite(points).all(axis=1) & np.isfinite(confidence)
    if not valid.any():
        raise RuntimeError(f"No valid foreground point for {name}")
    cutoff = float(np.quantile(confidence[valid], 0.25))
    valid &= confidence >= cutoff
    points = points[valid]
    rgb = np.clip(colors[valid] * 255, 0, 255).astype(np.uint8)
    with (WORK / f"rhino_{name}.ply").open("w", encoding="ascii") as stream:
        stream.write(
            "ply\nformat ascii 1.0\n"
            f"element vertex {len(points)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        for xyz, color in zip(points, rgb):
            stream.write(f"{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} {color[0]} {color[1]} {color[2]}\n")
    return {
        "point_count": int(len(points)),
        "input_center_rms_after_annotated_sim3": round(pose_rms, 5),
        "input_forward_error_degrees_after_sim3": np.round(forward_errors, 3).tolist(),
        "gpu": torch.cuda.get_device_name(0),
        "peak_pytorch_allocated_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "predicted_world_to_camera_opencv": predicted_extrinsic.tolist(),
        "predicted_intrinsics_px": intrinsic.squeeze(0).float().cpu().numpy().tolist(),
    }


model = VGGT.from_pretrained("facebook/VGGT-1B").eval().to("cuda:0")
report = {
    "dataset": "NAVI v1.0 official source via private Kaggle pilot dataset",
    "object_id": manifest["object_id"],
    "scene": manifest["scene"],
    "input_ids": ids,
    "reserved_heldout_ids": manifest["heldout_ids"],
    "vggt_commit": VGGT_COMMIT,
    "caveat": "Annotated input camera centers fitted to the same four predictions; foreground masks are oracle. No held-out quality or mesh accuracy claim.",
    "variants": {},
}
for variant in ("original_background", "white_background"):
    report["variants"][variant] = run_variant(variant, model)
    print(json.dumps({"variant": variant, **{
        key: value for key, value in report["variants"][variant].items()
        if not key.startswith("predicted_")
    }}, indent=2), flush=True)
(WORK / "navi_rhino_vggt_report.json").write_text(json.dumps(report, indent=2))
