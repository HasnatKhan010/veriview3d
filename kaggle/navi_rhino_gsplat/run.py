"""Known-camera Gaussian appearance upper bound on four real NAVI photos.

The frozen eight held-out images are never used for fitting. Dataset poses and
masks initialize a 20k-point visual hull and training cameras: this is not the
deployable four-phone-photo pipeline.
"""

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

DATA_ROOT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
dataset_matches = list(DATA_ROOT.rglob("manifest.json"))
if len(dataset_matches) != 1:
    raise RuntimeError(f"Expected one NAVI manifest under {DATA_ROOT}, found {dataset_matches}; mounted dirs: {list(DATA_ROOT.iterdir())}")
DATA = dataset_matches[0].parent
print(f"NAVI dataset mounted at {DATA}", flush=True)
manifest = json.loads((DATA / "manifest.json").read_text())
INPUT_IDS = manifest["input_ids"]
HELDOUT_IDS = manifest["heldout_ids"]
assert INPUT_IDS == [6, 13, 14, 22]
assert HELDOUT_IDS == [17, 18, 23, 25, 27, 28, 29, 30]
by_id = {row["frame_id"]: row for row in manifest["frames"]}
SIZE = 512
GRID_RESOLUTION = 160
WORLD_DIVISOR = 100.0
POINTS = 20_000
STEPS = 3000
CHECKPOINT_STEPS = (500, 3000)
INITIAL_SCALE = 0.035
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
assert torch.cuda.is_available(), "CUDA GPU required"
start_total = time.perf_counter()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gsplat==1.3.0"], check=True)
from gsplat import rasterization  # noqa: E402


def rgba(frame_id):
    image = np.asarray(Image.open(DATA / f"rgba_{frame_id:03}.png").convert("RGBA"))
    if image.shape != (SIZE, SIZE, 4):
        raise ValueError(f"Unexpected NAVI crop size: {frame_id}")
    return image


def camera(frame_id):
    frame = by_id[frame_id]
    viewmat = np.asarray(frame["world_to_camera_opencv"], dtype=np.float32).copy()
    viewmat[:3, 3] /= WORLD_DIVISOR
    k = np.asarray(frame["intrinsic_px"], dtype=np.float32)
    return viewmat, k


def project(points, viewmat, k):
    camera_points = points @ viewmat[:3, :3].T + viewmat[:3, 3]
    depth = camera_points[:, 2]
    safe = np.maximum(depth, 1e-6)
    px = np.rint(k[0, 0] * camera_points[:, 0] / safe + k[0, 2]).astype(np.int32)
    py = np.rint(k[1, 1] * camera_points[:, 1] / safe + k[1, 2]).astype(np.int32)
    valid = (depth > 0) & (px >= 0) & (px < SIZE) & (py >= 0) & (py < SIZE)
    return px, py, valid


input_rgba = [rgba(frame_id) for frame_id in INPUT_IDS]
input_masks = [image[:, :, 3] > 127 for image in input_rgba]
input_cameras = [camera(frame_id) for frame_id in INPUT_IDS]

# Four-view visual hull in normalized object coordinates. Each candidate must
# project into every input mask. This is an oracle initialization, not a model
# estimate from four raw phone photographs.
axis = np.linspace(-1.5, 1.5, GRID_RESOLUTION, dtype=np.float32)
grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
occupied = np.ones(len(grid), dtype=bool)
for view_index, (viewmat, k) in enumerate(input_cameras):
    for first in range(0, len(grid), 200_000):
        last = min(first + 200_000, len(grid))
        px, py, valid = project(grid[first:last], viewmat, k)
        inside = np.zeros(last - first, dtype=bool)
        inside[valid] = input_masks[view_index][py[valid], px[valid]]
        occupied[first:last] &= inside
visual_hull = grid[occupied]
if len(visual_hull) < POINTS:
    raise RuntimeError(f"Only {len(visual_hull)} visual-hull voxels survived")
selection = np.random.default_rng(SEED).choice(len(visual_hull), POINTS, replace=False)
initial_xyz = visual_hull[selection]

color_sum = np.zeros((POINTS, 3), dtype=np.float32)
color_count = np.zeros((POINTS, 1), dtype=np.float32)
for view_index, (viewmat, k) in enumerate(input_cameras):
    px, py, valid = project(initial_xyz, viewmat, k)
    valid &= input_masks[view_index][np.clip(py, 0, SIZE - 1), np.clip(px, 0, SIZE - 1)]
    color_sum[valid] += input_rgba[view_index][py[valid], px[valid], :3].astype(np.float32) / 255
    color_count[valid] += 1
initial_rgb = np.where(color_count > 0, color_sum / np.maximum(color_count, 1), 0.5)
initial_rgb = np.clip(initial_rgb, 0.01, 0.99)

device = "cuda:0"
viewmats = torch.from_numpy(np.stack([viewmat for viewmat, _ in input_cameras])).to(device)
intrinsics = torch.from_numpy(np.stack([k for _, k in input_cameras])).to(device)
targets = []
masks = []
for image in input_rgba:
    alpha = image[:, :, 3:4].astype(np.float32) / 255
    composite = image[:, :, :3].astype(np.float32) / 255 * alpha + (1 - alpha)
    targets.append(torch.from_numpy(composite).to(device))
    masks.append(torch.from_numpy(alpha).to(device))

means = torch.nn.Parameter(torch.from_numpy(initial_xyz.copy()).to(device))
quats = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * POINTS, device=device))
log_scales = torch.nn.Parameter(torch.full((POINTS, 3), math.log(INITIAL_SCALE), device=device))
opacity_logits = torch.nn.Parameter(torch.full((POINTS,), -2.0, device=device))
color_logits = torch.nn.Parameter(torch.logit(torch.from_numpy(initial_rgb.copy()).to(device)))
optimizer = torch.optim.Adam([
    {"params": [means], "lr": 0.002},
    {"params": [quats], "lr": 0.001},
    {"params": [log_scales], "lr": 0.003},
    {"params": [opacity_logits], "lr": 0.025},
    {"params": [color_logits], "lr": 0.02},
])


def render(viewmat, k):
    return rasterization(
        means=means,
        quats=quats,
        scales=torch.exp(log_scales),
        opacities=torch.sigmoid(opacity_logits),
        colors=torch.sigmoid(color_logits),
        viewmats=viewmat,
        Ks=k,
        width=SIZE,
        height=SIZE,
        packed=True,
    )


def save_heldout(step):
    output = WORK / f"step_{step:04}"
    output.mkdir(exist_ok=True)
    with torch.no_grad():
        for frame_id in HELDOUT_IDS:
            viewmat, k = camera(frame_id)
            gt_viewmat = torch.from_numpy(viewmat).to(device).unsqueeze(0)
            gt_k = torch.from_numpy(k).to(device).unsqueeze(0)
            rgb, alpha, _ = render(gt_viewmat, gt_k)
            result = torch.cat([rgb[0], alpha[0]], dim=-1).clamp(0, 1).cpu().numpy()
            bgra = cv2.cvtColor(np.rint(result * 255).astype(np.uint8), cv2.COLOR_RGBA2BGRA)
            cv2.imwrite(str(output / f"r_{frame_id:03}.png"), bgra)


report = {
    "dataset": "NAVI v1.0 schleich_african_black_rhino/multiview-08-pixel_4xl",
    "input_ids": INPUT_IDS,
    "heldout_ids": HELDOUT_IDS,
    "oracle_inputs": "annotated poses and masks for visual-hull initialization, fitting, and held-out rendering",
    "train_resolution": SIZE,
    "heldout_resolution": SIZE,
    "world_divisor": WORLD_DIVISOR,
    "visual_hull_grid_resolution": GRID_RESOLUTION,
    "visual_hull_voxels": int(len(visual_hull)),
    "gaussian_count": POINTS,
    "initial_scale": INITIAL_SCALE,
    "seed": SEED,
    "gpu": torch.cuda.get_device_name(0),
    "loss_history": [],
    "checkpoints": {},
}
torch.cuda.reset_peak_memory_stats(0)
start_train = time.perf_counter()
for step in range(1, STEPS + 1):
    index = (step - 1) % len(INPUT_IDS)
    optimizer.zero_grad(set_to_none=True)
    rgb, alpha, _ = render(viewmats[index:index+1], intrinsics[index:index+1])
    composite = rgb[0] + (1 - alpha[0])
    loss = F.l1_loss(composite, targets[index]) + 0.2 * F.l1_loss(alpha[0], masks[index])
    loss.backward()
    optimizer.step()
    if step % 500 == 0 or step == 1:
        value = round(float(loss.detach()), 6)
        report["loss_history"].append({"step": step, "loss": value})
        print(f"step {step}/{STEPS} loss={value}", flush=True)
    if step in CHECKPOINT_STEPS:
        torch.cuda.synchronize(0)
        save_heldout(step)
        report["checkpoints"][str(step)] = {
            "elapsed_training_seconds_including_first_cuda_compile": round(time.perf_counter() - start_train, 2),
            "last_training_view_loss": round(float(loss.detach()), 6),
        }
        (WORK / "navi_rhino_gsplat_report.json").write_text(json.dumps(report, indent=2))

torch.save({
    "means": means.detach().cpu(),
    "quats": quats.detach().cpu(),
    "log_scales": log_scales.detach().cpu(),
    "opacity_logits": opacity_logits.detach().cpu(),
    "color_logits": color_logits.detach().cpu(),
}, WORK / "navi_rhino_gsplat_checkpoint.pt")
report["peak_pytorch_allocated_vram_gb"] = round(torch.cuda.max_memory_allocated(0) / 1024**3, 3)
report["total_seconds"] = round(time.perf_counter() - start_total, 2)
(WORK / "navi_rhino_gsplat_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps({key: value for key, value in report.items() if key != "loss_history"}, indent=2), flush=True)
