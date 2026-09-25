"""Estimate cameras from four private, frozen NAVI RGB inputs only."""

import hashlib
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
WORK = Path("/kaggle/working")
matches = list(Path("/kaggle/input").rglob("manifest.json"))
if len(matches) != 1:
    raise RuntimeError(f"Expected one four-input manifest, found {matches}")
DATA = matches[0].parent
manifest = json.loads(matches[0].read_text(encoding="utf-8"))
ids = manifest["input_ids"]
if len(ids) != 4 or manifest["heldout_images_packaged"] is not False:
    raise ValueError("Expected four source photos and no reserved photos")
if [row["frame_id"] for row in manifest["frames"]] != ids:
    raise ValueError("Input frame order differs")
for row in manifest["frames"]:
    if hashlib.sha256((DATA / row["file"]).read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Input checksum mismatch: {row['frame_id']}")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required")

started = time.perf_counter()
source_zip = WORK / "vggt_source.zip"
urlretrieve(f"https://github.com/facebookresearch/vggt/archive/{VGGT_COMMIT}.zip", source_zip)
with zipfile.ZipFile(source_zip) as archive:
    archive.extractall(WORK)
sys.path.insert(0, str(WORK / f"vggt-{VGGT_COMMIT}"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "einops", "safetensors", "huggingface_hub"], check=True)

from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

model = VGGT.from_pretrained("facebook/VGGT-1B").eval().to("cuda:0")
files = [str(DATA / row["file"]) for row in manifest["frames"]]
images = load_and_preprocess_images(files).to("cuda:0")
torch.cuda.reset_peak_memory_stats(0)
inference_start = time.perf_counter()
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    predictions = model(images)
    extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
torch.cuda.synchronize(0)
estimated = extrinsic.squeeze(0).float().cpu().numpy()
predicted_centers = np.stack([-camera[:3, :3].T @ camera[:3, 3] for camera in estimated])
annotated = np.stack([np.asarray(row["world_to_camera_opencv"], dtype=np.float64) for row in manifest["frames"]])
target_centers = np.stack([-camera[:3, :3].T @ camera[:3, 3] for camera in annotated])
pm, tm = predicted_centers.mean(0), target_centers.mean(0)
p0, t0 = predicted_centers - pm, target_centers - tm
u, singular, vt = np.linalg.svd(p0.T @ t0)
correction = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
rotation = u @ correction @ vt
scale = float(np.trace(np.diag(singular) @ correction) / np.sum(p0**2))
aligned = scale * p0 @ rotation + tm
radius = float(np.sqrt(np.mean(np.sum(t0**2, axis=1))))
rms = float(np.sqrt(np.mean(np.sum((aligned - target_centers)**2, axis=1))) / radius)
pred_forward = np.stack([camera[:3, :3].T @ [0, 0, 1] for camera in estimated])
target_forward = np.stack([camera[:3, :3].T @ [0, 0, 1] for camera in annotated])
errors = np.degrees(np.arccos(np.clip(np.sum((pred_forward @ rotation) * target_forward, axis=1), -1, 1)))
report = {
    "overall_status": "ok", "source": manifest["source"],
    "object_id": manifest["object_id"], "scene": manifest["scene"],
    "annotation_sha256": manifest["annotation_sha256"], "input_ids": ids,
    "reserved_heldout_ids": manifest["reserved_heldout_ids"],
    "heldout_images_used": False,
    "vggt_source_commit": VGGT_COMMIT, "model": "facebook/VGGT-1B",
    "input_preprocessing": "512-pixel RGB crop with original background; VGGT standard preprocessing",
    "alignment": "Sim(3) fitted to all four annotated input centers for diagnostics only",
    "input_center_normalized_rms": round(rms, 5),
    "mean_input_forward_error_degrees": round(float(errors.mean()), 3),
    "predicted_world_to_camera_opencv": estimated.tolist(),
    "predicted_intrinsics_px": intrinsic.squeeze(0).float().cpu().numpy().tolist(),
    "gpu": torch.cuda.get_device_name(0),
    "inference_seconds": round(time.perf_counter() - inference_start, 2),
    "total_seconds": round(time.perf_counter() - started, 2),
    "peak_pytorch_allocated_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
}
(WORK / "navi_second_vggt_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps({key: value for key, value in report.items() if not key.startswith("predicted_")}, indent=2), flush=True)
