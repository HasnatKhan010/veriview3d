"""Frozen input-only depth initialization comparison; evaluation cameras only, no reserved RGB/masks."""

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

WORK = Path("/kaggle/working")
EXPECTED_MANIFEST = "140b6fdc65fac464ae70e1173d4d1f096d007eb0b3e64567255e01d971356967"
paths = list(Path("/kaggle/input").rglob("manifest.json"))
if len(paths) != 1:
    raise RuntimeError(f"Expected exactly one appearance manifest: {paths}")
DATA = paths[0].parent
manifest_bytes = paths[0].read_bytes()
if hashlib.sha256(manifest_bytes).hexdigest() != EXPECTED_MANIFEST:
    raise ValueError("Frozen GPU package manifest checksum differs")
manifest = json.loads(manifest_bytes)
spec = manifest["protocol"]
ids, heldout_ids = manifest["input_ids"], manifest["heldout_ids"]
if ids != [0, 10, 5, 4] or heldout_ids != [17, 20, 18, 1, 7, 23, 13, 19] or manifest["heldout_rgb_masks_packaged"] is not False:
    raise ValueError("Frozen photo split or no-heldout promise differs")
actual_files = {path.relative_to(DATA).as_posix() for path in DATA.rglob("*") if path.is_file()}
expected_files = set(manifest["file_sha256"]) | {"manifest.json"}
if actual_files not in (expected_files, expected_files | {"dataset-metadata.json"}):
    raise ValueError(f"Unexpected files in GPU package: {sorted(actual_files)}")
for name, expected in manifest["file_sha256"].items():
    if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Frozen input checksum differs: {name}")
branches = spec["branches"]
if branches != ["hull_average", "depth_average", "depth_source"]:
    raise ValueError("Frozen depth comparisons differ")
if spec["oracle_geometry_masks_cameras_used_for_initialization_or_training"] is not False:
    raise ValueError("Oracle inference inputs forbidden")
if any(manifest["branches"][name][key] != manifest["branches"][branches[0]][key]
       for name in branches for key in ("views", "intrinsics")):
    raise ValueError("Depth ablation training cameras differ")
with np.load(DATA / "depth_average_init.npz", allow_pickle=False) as a, np.load(DATA / "depth_source_init.npz", allow_pickle=False) as b:
    if not np.array_equal(a["means"], b["means"]):
        raise ValueError("Color-only contrast depth positions differ")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required")
started = time.perf_counter()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gsplat==1.3.0"], check=True)
from gsplat import rasterization  # noqa: E402

size = spec["resolution"]
count = spec["gaussian_count"]
input_rgba = [np.asarray(Image.open(DATA / f"input_{frame_id:03}.png").convert("RGBA")) for frame_id in ids]
if any(image.shape != (size, size, 4) for image in input_rgba):
    raise ValueError("Unexpected input image shape")
report = {"overall_status": "running", "input_ids": ids, "heldout_ids": heldout_ids,
          "manifest_sha256": EXPECTED_MANIFEST, "protocol_sha256": manifest["protocol_sha256"],
          "heldout_rgb_masks_used_for_training": False,
          "heldout_rgb_masks_packaged": False,
          "initialization_training_oracle_inputs_used": False, "evaluation_only_alignment": manifest["evaluation_only_alignment"], "oracle_assistance": "evaluation-only input-center Sim(3) to transform reserved render cameras; no annotated geometry, masks or cameras for initialization/training",
          "gsplat_version": "1.3.0", "torch_version": torch.__version__,
          "gpu": torch.cuda.get_device_name(0), "gaussian_count": count,
          "steps": spec["steps"], "seed": spec["seed"], "branches": {}}
report_path = WORK / "photo_only_depth_report.json"


def write_report():
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train_branch(name):
    torch.manual_seed(spec["seed"])
    np.random.seed(spec["seed"])
    branch = manifest["branches"][name]
    initialization_path = DATA / branch["initialization"]
    with np.load(initialization_path, allow_pickle=False) as initialization:
        initial_xyz = initialization["means"].copy()
        initial_rgb = initialization["colors"].copy()
    if (initial_xyz.shape != (count, 3) or initial_rgb.shape != (count, 3) or
            not np.isfinite(initial_xyz).all() or not np.isfinite(initial_rgb).all()):
        raise ValueError("Invalid Gaussian initialization")
    viewmats = torch.tensor(branch["views"], dtype=torch.float32, device="cuda")
    intrinsics = torch.tensor(branch["intrinsics"], dtype=torch.float32, device="cuda")
    targets, masks = [], []
    for image in input_rgba:
        alpha = image[:, :, 3:4].astype(np.float32) / 255
        targets.append(torch.from_numpy(image[:, :, :3].astype(np.float32) / 255 * alpha + (1 - alpha)).cuda())
        masks.append(torch.from_numpy(alpha).cuda())
    parameters = {
        "means": torch.nn.Parameter(torch.from_numpy(initial_xyz).cuda()),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * count, device="cuda")),
        "log_scales": torch.nn.Parameter(torch.full((count, 3), math.log(spec["initial_scale"]), device="cuda")),
        "opacity_logits": torch.nn.Parameter(torch.full((count,), spec["initial_opacity_logit"], device="cuda")),
        "color_logits": torch.nn.Parameter(torch.logit(torch.from_numpy(initial_rgb).cuda())),
    }
    optimizer = torch.optim.Adam([{"params": [value], "lr": spec["learning_rates"][key]} for key, value in parameters.items()])
    output = WORK / name
    output.mkdir(exist_ok=True)
    branch_report = {"status": "running", "initialization": branch["initialization"],
                     "initialization_sha256": manifest["file_sha256"][branch["initialization"]],
                     "loss_history": [], "checkpoints": {}}
    report["branches"][name] = branch_report

    def render(view, k):
        return rasterization(means=parameters["means"], quats=parameters["quats"],
                             scales=torch.exp(parameters["log_scales"]),
                             opacities=torch.sigmoid(parameters["opacity_logits"]),
                             colors=torch.sigmoid(parameters["color_logits"]),
                             viewmats=view, Ks=k, width=size, height=size, packed=True)

    def save_views(step):
        destination = output / f"step_{step:04}"
        destination.mkdir(exist_ok=True)
        with torch.no_grad():
            for frame in manifest["heldout_render_cameras"]:
                view = torch.tensor(frame["view"], dtype=torch.float32, device="cuda").unsqueeze(0)
                k = torch.tensor(frame["intrinsic"], dtype=torch.float32, device="cuda").unsqueeze(0)
                rgb, alpha, _ = render(view, k)
                rgba = torch.cat((rgb[0], alpha[0]), dim=-1).clamp(0, 1).cpu().numpy()
                image = cv2.cvtColor(np.rint(rgba * 255).astype(np.uint8), cv2.COLOR_RGBA2BGRA)
                if not cv2.imwrite(str(destination / f"r_{frame['frame_id']:03}.png"), image):
                    raise RuntimeError("Failed to save held-out rendering")

    torch.cuda.reset_peak_memory_stats()
    training_start = time.perf_counter()
    for step in range(1, spec["steps"] + 1):
        index = (step - 1) % len(ids)
        optimizer.zero_grad(set_to_none=True)
        rgb, alpha, _ = render(viewmats[index:index + 1], intrinsics[index:index + 1])
        loss = F.l1_loss(rgb[0] + (1 - alpha[0]), targets[index]) + 0.2 * F.l1_loss(alpha[0], masks[index])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss in {name} step {step}")
        loss.backward()
        optimizer.step()
        if step == 1 or step % 500 == 0:
            value = round(float(loss.detach()), 6)
            branch_report["loss_history"].append({"step": step, "loss": value, "input_id": ids[index]})
            print(f"{name} step {step}/{spec['steps']} loss={value}", flush=True)
        if step in (spec["diagnostic_checkpoint"], spec["steps"]):
            torch.cuda.synchronize()
            save_views(step)
            branch_report["checkpoints"][str(step)] = {"elapsed_seconds_including_render_and_possible_cuda_compile": round(time.perf_counter() - training_start, 2)}
            write_report()
    saved = {key: value.detach().cpu() for key, value in parameters.items()}
    if any(not torch.isfinite(value).all() for value in saved.values()):
        raise RuntimeError(f"Nonfinite final parameters in {name}")
    checkpoint_path = output / "checkpoint.pt"
    torch.save(saved, checkpoint_path)
    branch_report.update({"status": "ok", "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                          "peak_pytorch_allocated_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                          "training_seconds": round(time.perf_counter() - training_start, 2)})
    write_report()


for name in branches:
    train_branch(name)
    gc.collect()
    torch.cuda.empty_cache()
report["overall_status"] = "ok"
report["total_seconds"] = round(time.perf_counter() - started, 2)
report["output_file_sha256"] = {path.relative_to(WORK).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in WORK.rglob("*") if path.is_file() and path != report_path}
write_report()
print(json.dumps(report, indent=2), flush=True)
