"""Compare unmasked and blue-background-masked Dog inputs at one camera height.

The RGB set uses a turntable and has no camera metadata. This is a controlled
segmentation ablation, not a geometry score or a phone-capture validation.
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
INPUT_IDS = (1, 10, 19, 28)
HELDOUT_IDS = (4, 7, 13, 16, 22, 25, 31, 34)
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
for frame_id in INPUT_IDS:
    original = np.asarray(Image.open(IMAGE_DIR / f"im_{frame_id:04d}.JPG").convert("RGB"))
    red, green, blue = [original[:, :, channel].astype(np.float32) for channel in range(3)]
    background = (blue > 1.25 * red) & (blue > 1.12 * green) & (blue > 64)
    neutral = original.copy()
    neutral[background] = 40
    Image.fromarray(neutral).save(IMAGE_DIR / f"masked_{frame_id:04d}.JPG", quality=95)

start = time.perf_counter()
model = VGGT.from_pretrained("facebook/VGGT-1B").eval().to("cuda:0")
report = {
    "source": DATA_URL,
    "vggt_commit": VGGT_COMMIT,
    "input_ids": list(INPUT_IDS),
    "reserved_heldout_ids": list(HELDOUT_IDS),
    "view_selection": "four roughly 90-degree-spaced turntable angles at one camera height (assumes ordered frames)",
    "mask": "provisional blue threshold replaced with neutral dark gray before model inference",
    "variants": {},
    "limitations": "No official camera poses in RGB ZIP, mesh alignment, held-out rendering, or validated mask. Turntable scene violates fixed-object moving-camera assumption.",
}
for variant in ("original", "masked"):
    current_paths = paths if variant == "original" else [
        str(IMAGE_DIR / f"masked_{frame_id:04d}.JPG") for frame_id in INPUT_IDS
    ]
    images = load_and_preprocess_images(current_paths).to("cuda:0")
    torch.cuda.reset_peak_memory_stats(0)
    variant_start = time.perf_counter()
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
    if variant == "original":
        blue = (colors[:, 2] > 1.25 * colors[:, 0]) & (colors[:, 2] > 1.12 * colors[:, 1]) & (colors[:, 2] > 0.25)
        foreground = ~blue & (colors.sum(axis=1) > 0.25)
    else:
        foreground = colors.mean(axis=1) > 0.26
    valid = foreground & np.isfinite(points).all(axis=1) & np.isfinite(confidence)
    if not valid.any():
        raise RuntimeError(f"No foreground points survived for {variant}")
    cutoff = float(np.quantile(confidence[valid], 0.25))
    valid &= confidence >= cutoff
    points = points[valid]
    rgb = np.clip(colors[valid] * 255, 0, 255).astype(np.uint8)
    with (WORK / f"dog_{variant}_points.ply").open("w", encoding="ascii") as stream:
        stream.write(
            "ply\nformat ascii 1.0\n"
            f"element vertex {len(points)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        for xyz, color in zip(points, rgb):
            stream.write(f"{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} {color[0]} {color[1]} {color[2]}\n")
    report["variants"][variant] = {
        "point_count": int(len(points)),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
        "inference_seconds": round(time.perf_counter() - variant_start, 2),
        "predicted_world_to_camera_opencv": extrinsic.squeeze(0).float().cpu().numpy().tolist(),
        "predicted_intrinsics_518px": intrinsic.squeeze(0).float().cpu().numpy().tolist(),
    }
    print(json.dumps({"variant": variant, "point_count": len(points)}, indent=2), flush=True)
report["elapsed_seconds_from_model_load"] = round(time.perf_counter() - start, 2)
(WORK / "thu_mvs_dog_mask_ablation.json").write_text(json.dumps(report, indent=2))
