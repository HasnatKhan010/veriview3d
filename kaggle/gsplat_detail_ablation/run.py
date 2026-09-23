"""Ablate initial Gaussian size at higher training resolution on Lego.

All variants use the same four oracle cameras, masks, visual-hull samples,
optimizer and eight reserved held-out views. This is not a phone-photo result.
"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlretrieve

os.environ["MAX_JOBS"] = "1"
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

START = time.perf_counter()
WORK = Path("/kaggle/working")
DATA_COMMIT = "68ab61d46f109b192f9a519c4bc5a646e1669db0"
INPUT_IDS = (0, 89, 32, 17)
HELDOUT_IDS = (10, 20, 30, 40, 50, 60, 70, 80)
TRAIN_SIZE = 512
EVAL_SIZE = 800
STEPS = 3000
POINTS = 20_000
SEED = 42
INITIAL_SCALES = (0.035, 0.012)

torch.manual_seed(SEED)
np.random.seed(SEED)
assert torch.cuda.is_available(), "CUDA GPU required"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gsplat==1.3.0"], check=True)
from gsplat import rasterization  # noqa: E402

print("gsplat installed; compiling the T4 rasterizer with one job", flush=True)

base = (
    "https://huggingface.co/datasets/phuckstnk63/nerf-synthetic/resolve/"
    f"{DATA_COMMIT}/nerf_synthetic/lego"
)
urlretrieve(f"{base}/transforms_train.json", WORK / "transforms_train.json")
image_dir = WORK / "lego_images"
image_dir.mkdir(exist_ok=True)
for frame_id in (*INPUT_IDS, *HELDOUT_IDS):
    urlretrieve(f"{base}/train/r_{frame_id}.png", image_dir / f"r_{frame_id}.png")
metadata = json.loads((WORK / "transforms_train.json").read_text())
by_id = {
    int(Path(frame["file_path"]).name.split("_")[-1]): np.asarray(frame["transform_matrix"], dtype=np.float64)
    for frame in metadata["frames"]
}


def load_rgba(frame_id, size):
    image = Image.open(image_dir / f"r_{frame_id}.png").convert("RGBA")
    return np.asarray(image.resize((size, size), Image.Resampling.LANCZOS))


def project_nerf(xyz, pose, focal, size):
    camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
    depth = -camera[:, 2]
    safe = np.maximum(depth, 1e-6)
    px = np.rint(focal * camera[:, 0] / safe + size / 2).astype(np.int32)
    py = np.rint(-focal * camera[:, 1] / safe + size / 2).astype(np.int32)
    valid = (depth > 0) & (px >= 0) & (px < size) & (py >= 0) & (py < size)
    return px, py, valid


def viewmat_opencv(nerf_c2w):
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    return np.linalg.inv(nerf_c2w @ flip).astype(np.float32)


focal_train = TRAIN_SIZE / (2 * math.tan(metadata["camera_angle_x"] / 2))
input_rgba = [load_rgba(frame_id, TRAIN_SIZE) for frame_id in INPUT_IDS]
input_masks = [image[:, :, 3] > 127 for image in input_rgba]

# Shared visual-hull initialization from four known cameras and alpha masks.
axis = np.linspace(-1.5, 1.5, 128, dtype=np.float32)
grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
occupied = np.ones(len(grid), dtype=bool)
for view_index, frame_id in enumerate(INPUT_IDS):
    mask = input_masks[view_index]
    for first in range(0, len(grid), 200_000):
        last = min(first + 200_000, len(grid))
        px, py, good = project_nerf(grid[first:last], by_id[frame_id], focal_train, TRAIN_SIZE)
        inside = np.zeros(last - first, dtype=bool)
        inside[good] = mask[py[good], px[good]]
        occupied[first:last] &= inside
visual_hull = grid[occupied]
if len(visual_hull) < POINTS:
    raise RuntimeError(f"Only {len(visual_hull)} visual-hull voxels survived")
selection = np.random.default_rng(SEED).choice(len(visual_hull), POINTS, replace=False)
initial_xyz = visual_hull[selection]

# Initialize color from the observed training images. Interior points may
# inherit occluder colors; optimization is responsible for correcting this.
color_sum = np.zeros((POINTS, 3), dtype=np.float32)
color_count = np.zeros((POINTS, 1), dtype=np.float32)
for view_index, frame_id in enumerate(INPUT_IDS):
    px, py, good = project_nerf(initial_xyz, by_id[frame_id], focal_train, TRAIN_SIZE)
    good &= input_masks[view_index][np.clip(py, 0, TRAIN_SIZE - 1), np.clip(px, 0, TRAIN_SIZE - 1)]
    color_sum[good] += input_rgba[view_index][py[good], px[good], :3].astype(np.float32) / 255
    color_count[good] += 1
initial_rgb = np.where(color_count > 0, color_sum / np.maximum(color_count, 1), 0.5)
initial_rgb = np.clip(initial_rgb, 0.01, 0.99)

device = "cuda:0"
train_viewmats = torch.from_numpy(np.stack([viewmat_opencv(by_id[i]) for i in INPUT_IDS])).to(device)
k_train = torch.tensor(
    [[[focal_train, 0, TRAIN_SIZE / 2], [0, focal_train, TRAIN_SIZE / 2], [0, 0, 1]]],
    device=device, dtype=torch.float32,
).expand(len(INPUT_IDS), -1, -1)
targets = []
masks = []
for image in input_rgba:
    alpha = image[:, :, 3:4].astype(np.float32) / 255
    composite = image[:, :, :3].astype(np.float32) / 255 * alpha + (1 - alpha)
    targets.append(torch.from_numpy(composite).to(device))
    masks.append(torch.from_numpy(alpha).to(device))


focal_eval = EVAL_SIZE / (2 * math.tan(metadata["camera_angle_x"] / 2))
k_eval = torch.tensor(
    [[[focal_eval, 0, EVAL_SIZE / 2], [0, focal_eval, EVAL_SIZE / 2], [0, 0, 1]]],
    device=device, dtype=torch.float32,
)

def run_variant(initial_scale: float) -> dict:
    name = f"scale_{str(initial_scale).replace('.', '_')}"
    output = WORK / name
    output.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    means = torch.nn.Parameter(torch.from_numpy(initial_xyz.copy()).to(device))
    quats = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * POINTS, device=device))
    log_scales = torch.nn.Parameter(torch.full((POINTS, 3), math.log(initial_scale), device=device))
    opacity_logits = torch.nn.Parameter(torch.full((POINTS,), -2.0, device=device))
    color_logits = torch.nn.Parameter(torch.logit(torch.from_numpy(initial_rgb.copy()).to(device)))
    optimizer = torch.optim.Adam([
        {"params": [means], "lr": 0.002},
        {"params": [quats], "lr": 0.001},
        {"params": [log_scales], "lr": 0.003},
        {"params": [opacity_logits], "lr": 0.025},
        {"params": [color_logits], "lr": 0.02},
    ])

    def render(viewmat, k, size):
        return rasterization(
            means=means,
            quats=quats,
            scales=torch.exp(log_scales),
            opacities=torch.sigmoid(opacity_logits),
            colors=torch.sigmoid(color_logits),
            viewmats=viewmat,
            Ks=k,
            width=size,
            height=size,
            packed=True,
        )

    loss_history = []
    variant_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(0)
    for step in range(STEPS):
        index = step % len(INPUT_IDS)
        optimizer.zero_grad(set_to_none=True)
        rgb, alpha, _ = render(train_viewmats[index:index+1], k_train[index:index+1], TRAIN_SIZE)
        composite = rgb[0] + (1 - alpha[0])
        loss = F.l1_loss(composite, targets[index]) + 0.2 * F.l1_loss(alpha[0], masks[index])
        loss.backward()
        optimizer.step()
        if step % 500 == 0 or step == STEPS - 1:
            loss_history.append({"step": step + 1, "loss": round(float(loss.detach()), 6)})
            print(f"{name} step {step+1}/{STEPS} loss {float(loss.detach()):.6f}", flush=True)
    torch.cuda.synchronize(0)
    training_seconds = time.perf_counter() - variant_start
    with torch.no_grad():
        for frame_id in HELDOUT_IDS:
            viewmat = torch.from_numpy(viewmat_opencv(by_id[frame_id])).to(device).unsqueeze(0)
            rgb, alpha, _ = render(viewmat, k_eval, EVAL_SIZE)
            rgba = torch.cat([rgb[0], alpha[0]], dim=-1).clamp(0, 1).cpu().numpy()
            bgra = cv2.cvtColor(np.rint(rgba * 255).astype(np.uint8), cv2.COLOR_RGBA2BGRA)
            cv2.imwrite(str(output / f"r_{frame_id}.png"), bgra)
    torch.save({
        "means": means.detach().cpu(),
        "quats": quats.detach().cpu(),
        "log_scales": log_scales.detach().cpu(),
        "opacity_logits": opacity_logits.detach().cpu(),
        "color_logits": color_logits.detach().cpu(),
    }, output / "gsplat_checkpoint.pt")
    result = {
        "initial_scale": initial_scale,
        "training_seconds_including_first_cuda_compile": round(training_seconds, 2),
        "peak_pytorch_allocated_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
        "final_scale_quantiles": np.quantile(torch.exp(log_scales).detach().cpu().numpy(), [0.1, 0.5, 0.9]).tolist(),
        "loss_history": loss_history,
    }
    print(json.dumps({"variant": name, **result}, indent=2), flush=True)
    return result


report = {
    "purpose": "initial Gaussian scale ablation at higher training resolution with oracle cameras/masks",
    "dataset_commit": DATA_COMMIT,
    "input_ids": list(INPUT_IDS),
    "heldout_ids": list(HELDOUT_IDS),
    "train_size": TRAIN_SIZE,
    "eval_size": EVAL_SIZE,
    "steps_per_variant": STEPS,
    "gaussian_count": POINTS,
    "visual_hull_voxels": int(len(visual_hull)),
    "gpu": torch.cuda.get_device_name(0),
    "variants": {},
}
for initial_scale in INITIAL_SCALES:
    name = f"scale_{str(initial_scale).replace('.', '_')}"
    report["variants"][name] = run_variant(initial_scale)
    (WORK / "gsplat_detail_report.json").write_text(json.dumps(report, indent=2))
report["total_seconds"] = round(time.perf_counter() - START, 2)
(WORK / "gsplat_detail_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps({"total_seconds": report["total_seconds"]}, indent=2), flush=True)
