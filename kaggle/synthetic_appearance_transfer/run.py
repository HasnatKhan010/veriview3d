"""Matched Gaussian appearance fits for three frozen four-view synthetic objects.

The mounted datasets contain four RGBA input images per scene and camera
metadata. They contain no held-out RGB or masks. Reserved-view renders are
scored locally after the job finishes.
"""

import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ["MAX_JOBS"] = "1"
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


START = time.perf_counter()
WORK = Path("/kaggle/working")
RENDERS = WORK / "renders"
RENDERS.mkdir(exist_ok=True)
matches_input = list(Path("/kaggle/input").rglob("manifest.json"))
matches_camera = list(Path("/kaggle/input").rglob("appearance_camera_manifest.json"))
if len(matches_input) != 1 or len(matches_camera) != 1:
    raise RuntimeError(f"Expected exactly one of each private manifest: {matches_input}, {matches_camera}")
INPUT_ROOT = matches_input[0].parent
input_manifest = json.loads(matches_input[0].read_text(encoding="utf-8"))
camera_package = json.loads(matches_camera[0].read_text(encoding="utf-8"))
spec = camera_package["spec"]
if input_manifest["heldout_images_packaged"] or camera_package["heldout_images_packaged"]:
    raise ValueError("Held-out images must be excluded from training datasets")
if input_manifest["spec"]["source_commit"] != spec["source_commit"]:
    raise ValueError("Source revisions differ")
if input_manifest["spec"]["scenes"] != spec["scenes"]:
    raise ValueError("Input IDs differ")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"gsplat=={spec['gsplat_version']}"], check=True)
from gsplat import rasterization  # noqa: E402


def cv_viewmat(c2w):
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    return np.linalg.inv(np.asarray(c2w, dtype=np.float64) @ flip).astype(np.float32)


def centers(matrices):
    return np.stack([-matrix[:3, :3].T @ matrix[:3, 3] for matrix in matrices])


def fit_similarity(predicted, target):
    pm, tm = predicted.mean(0), target.mean(0)
    p0, t0 = predicted - pm, target - tm
    u, singular, vt = np.linalg.svd(p0.T @ t0)
    correction = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
    rotation = u @ correction @ vt
    scale = float(np.trace(np.diag(singular) @ correction) / np.sum(p0**2))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate camera-center alignment")
    return scale, rotation, pm, tm


def align_camera(raw, scale, rotation, pm, tm):
    predicted_center = -raw[:3, :3].T @ raw[:3, 3]
    aligned_center = scale * (predicted_center - pm) @ rotation + tm
    aligned_rotation = raw[:3, :3] @ rotation
    aligned = np.eye(4, dtype=np.float32)
    aligned[:3, :3] = aligned_rotation
    aligned[:3, 3] = -aligned_rotation @ aligned_center
    return aligned


def project(xyz, viewmat, k, size):
    cam = xyz @ viewmat[:3, :3].T + viewmat[:3, 3]
    depth = cam[:, 2]
    safe = np.maximum(depth, 1e-6)
    x = np.rint(k[0, 0] * cam[:, 0] / safe + k[0, 2]).astype(np.int32)
    y = np.rint(k[1, 1] * cam[:, 1] / safe + k[1, 2]).astype(np.int32)
    valid = (depth > 0) & (x >= 0) & (x < size) & (y >= 0) & (y < size)
    return x, y, valid


def save_report(report):
    report["elapsed_seconds"] = round(time.perf_counter() - START, 2)
    (WORK / "appearance_transfer_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def run_variant(scene, variant, scene_data, input_images):
    size = spec["train_size"]
    ids = spec["scenes"][scene]
    focal = size / (2 * math.tan(scene_data["camera_angle_x"] / 2))
    gt_c2w = np.asarray(scene_data["annotated_input_c2w_opengl"], dtype=np.float64)
    if gt_c2w.shape != (4, 4, 4):
        raise ValueError("Unexpected annotated input matrices")
    if variant == "annotated_input_cameras":
        viewmats = np.stack([cv_viewmat(pose) for pose in gt_c2w])
        ks = np.repeat(np.array([[[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]]], dtype=np.float32), 4, axis=0)
        center_rms = 0.0
    else:
        raw = np.asarray(scene_data["vggt_input_world_to_camera_opencv"], dtype=np.float64)
        ks = np.asarray(scene_data["vggt_input_intrinsics_518px"], dtype=np.float64).copy()
        if raw.shape != (4, 3, 4) or ks.shape != (4, 3, 3):
            raise ValueError("Unexpected VGGT camera arrays")
        ks[:, :2, :] *= size / 518.0
        ks = ks.astype(np.float32)
        target = gt_c2w[:, :3, 3]
        scale, rotation, pm, tm = fit_similarity(centers(raw), target)
        viewmats = np.stack([align_camera(pose, scale, rotation, pm, tm) for pose in raw])
        fitted = scale * (centers(raw) - pm) @ rotation + tm
        center_rms = float(np.sqrt(np.mean(np.sum((fitted - target) ** 2, axis=1))) /
                           np.sqrt(np.mean(np.sum((target - tm) ** 2, axis=1))))
        sample = np.array([[0.1, 0.2, 0.3], [-0.1, 0.0, 0.4]], dtype=np.float64)
        aligned = scale * (sample - pm) @ rotation + tm
        for pose_raw, pose_aligned in zip(raw, viewmats):
            raw_cam = sample @ pose_raw[:3, :3].T + pose_raw[:3, 3]
            aligned_cam = aligned @ pose_aligned[:3, :3].T + pose_aligned[:3, 3]
            if not np.allclose(aligned_cam, scale * raw_cam, atol=1e-5, rtol=1e-5):
                raise ValueError("Sim(3) changed projected camera coordinates")
    rgba = [np.asarray(Image.fromarray(image).resize((size, size), Image.Resampling.LANCZOS)) for image in input_images]
    masks = [image[:, :, 3] > 127 for image in rgba]
    grid_axis = np.linspace(*spec["grid_bounds_each_axis"], spec["grid_size"], dtype=np.float32)
    grid = np.stack(np.meshgrid(grid_axis, grid_axis, grid_axis, indexing="ij"), axis=-1).reshape(-1, 3)
    occupied = np.ones(len(grid), dtype=bool)
    for index in range(4):
        for first in range(0, len(grid), 200_000):
            last = min(first + 200_000, len(grid))
            x, y, valid = project(grid[first:last], viewmats[index], ks[index], size)
            inside = np.zeros(last - first, dtype=bool)
            inside[valid] = masks[index][y[valid], x[valid]]
            occupied[first:last] &= inside
    hull = grid[occupied]
    count = spec["initial_gaussians"]
    if len(hull) < count:
        raise RuntimeError(f"Only {len(hull)} hull voxels survive, need {count}")
    rng = np.random.default_rng(spec["seed_per_variant"])
    xyz = hull[rng.choice(len(hull), count, replace=False)]
    color_sum = np.zeros((count, 3), dtype=np.float32)
    color_count = np.zeros((count, 1), dtype=np.float32)
    for index in range(4):
        x, y, valid = project(xyz, viewmats[index], ks[index], size)
        good = valid & masks[index][np.clip(y, 0, size - 1), np.clip(x, 0, size - 1)]
        color_sum[good] += rgba[index][y[good], x[good], :3].astype(np.float32) / 255
        color_count[good] += 1
    initial_rgb = np.clip(np.where(color_count > 0, color_sum / np.maximum(color_count, 1), 0.5), 0.01, 0.99)
    device = "cuda:0"
    torch.manual_seed(spec["seed_per_variant"])
    means = torch.nn.Parameter(torch.from_numpy(xyz).to(device))
    quats = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * count, device=device))
    log_scales = torch.nn.Parameter(torch.full((count, 3), math.log(spec["initial_scale"]), device=device))
    opacity_logits = torch.nn.Parameter(torch.full((count,), -2.0, device=device))
    color_logits = torch.nn.Parameter(torch.logit(torch.from_numpy(initial_rgb).to(device)))
    optimizer = torch.optim.Adam([
        {"params": [means], "lr": 0.002}, {"params": [quats], "lr": 0.001},
        {"params": [log_scales], "lr": 0.003}, {"params": [opacity_logits], "lr": 0.025},
        {"params": [color_logits], "lr": 0.02},
    ])
    view_tensor = torch.from_numpy(viewmats).to(device)
    k_tensor = torch.from_numpy(ks).to(device)
    targets = []
    alpha_targets = []
    for image in rgba:
        alpha = image[:, :, 3:4].astype(np.float32) / 255
        composite = image[:, :, :3].astype(np.float32) / 255 * alpha + (1 - alpha)
        targets.append(torch.from_numpy(composite).to(device))
        alpha_targets.append(torch.from_numpy(alpha).to(device))

    def render(viewmat, k, render_size):
        return rasterization(
            means=means, quats=quats, scales=torch.exp(log_scales),
            opacities=torch.sigmoid(opacity_logits), colors=torch.sigmoid(color_logits),
            viewmats=viewmat, Ks=k, width=render_size, height=render_size, packed=True,
        )

    loss_history = []
    torch.cuda.reset_peak_memory_stats(0)
    train_start = time.perf_counter()
    for step in range(spec["steps_per_variant"]):
        index = step % 4
        optimizer.zero_grad(set_to_none=True)
        rgb, alpha, _ = render(view_tensor[index:index+1], k_tensor[index:index+1], size)
        composite = rgb[0] + (1 - alpha[0])
        loss = F.l1_loss(composite, targets[index]) + 0.2 * F.l1_loss(alpha[0], alpha_targets[index])
        loss.backward()
        optimizer.step()
        if step % 500 == 0 or step == spec["steps_per_variant"] - 1:
            loss_history.append({"step": step + 1, "loss": round(float(loss.detach()), 6)})
            print(f"{scene} {variant}: step {step+1}/{spec['steps_per_variant']} loss {float(loss.detach()):.6f}", flush=True)
    torch.cuda.synchronize(0)
    train_seconds = time.perf_counter() - train_start
    eval_size = spec["render_size"]
    eval_focal = eval_size / (2 * math.tan(scene_data["camera_angle_x"] / 2))
    k_eval = torch.tensor([[[eval_focal, 0, eval_size / 2], [0, eval_focal, eval_size / 2], [0, 0, 1]]],
                          dtype=torch.float32, device=device)
    output_files = []
    with torch.no_grad():
        for frame_id, pose in zip(spec["heldout_ids"], scene_data["annotated_heldout_c2w_opengl"]):
            view = torch.from_numpy(cv_viewmat(pose)).to(device).unsqueeze(0)
            rgb, alpha, _ = render(view, k_eval, eval_size)
            rgba_out = torch.cat([rgb[0], alpha[0]], dim=-1).clamp(0, 1).cpu().numpy()
            name = f"{scene}_{variant}_r_{frame_id:03}.png"
            if not cv2.imwrite(str(RENDERS / name), cv2.cvtColor(np.rint(rgba_out * 255).astype(np.uint8), cv2.COLOR_RGBA2BGRA)):
                raise RuntimeError(f"Could not write held-out render {name}")
            output_files.append(name)
    peak_gb = round(torch.cuda.max_memory_allocated(0) / 1024**3, 3)
    return {
        "status": "ok", "input_ids": ids, "heldout_ids": spec["heldout_ids"],
        "initial_hull_voxels": int(len(hull)), "gaussian_count": count,
        "input_center_normalized_rms": round(center_rms, 5),
        "training_seconds": round(train_seconds, 2),
        "peak_pytorch_allocated_vram_gb": peak_gb,
        "loss_history": loss_history, "render_files": output_files,
    }


report = {"spec": spec, "gpu": torch.cuda.get_device_name(0), "heldout_images_mounted": False, "scenes": {}}
for scene, ids in spec["scenes"].items():
    rows = input_manifest["frames"][scene]
    if [row["frame_id"] for row in rows] != ids:
        raise ValueError(f"Input manifest order differs for {scene}")
    scene_data = camera_package["scenes"][scene]
    if len(scene_data["annotated_heldout_c2w_opengl"]) != len(spec["heldout_ids"]):
        raise ValueError(f"Missing evaluation cameras for {scene}")
    inputs = []
    for row in rows:
        source = INPUT_ROOT / row["file"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Source input hash differs for {scene} frame {row['frame_id']}")
        with Image.open(source) as image:
            inputs.append(np.asarray(image.convert("RGBA")))
    report["scenes"][scene] = {}
    for variant in spec["variants"]:
        try:
            report["scenes"][scene][variant] = run_variant(scene, variant, scene_data, inputs)
        except Exception as error:
            report["scenes"][scene][variant] = {"status": "error", "input_ids": ids,
                                                "error_type": type(error).__name__, "error_message": str(error)[:500]}
        finally:
            gc.collect()
            torch.cuda.empty_cache()
            save_report(report)
        print(json.dumps({"scene": scene, "variant": variant, **{k: v for k, v in report["scenes"][scene][variant].items()
                                                            if k not in ("loss_history", "render_files")}}), flush=True)
report["overall_status"] = "ok" if all(row["status"] == "ok" for cases in report["scenes"].values()
                                        for row in cases.values()) else "partial"
save_report(report)
if report["overall_status"] != "ok":
    raise RuntimeError("One or more appearance variants failed; inspect the per-variant report")
