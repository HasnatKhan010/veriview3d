"""Run a frozen five-photo VGGT camera test with the original four-center gauge."""

import json
import hashlib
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
SCENES = {"drums": [66, 14, 6, 19, 3], "ficus": [35, 17, 59, 36, 71], "ship": [93, 29, 0, 36, 89]}
HELDOUT = [10, 20, 30, 40, 50, 60, 70, 80]
WORK = Path("/kaggle/working")
matches = list(Path("/kaggle/input").rglob("manifest.json"))
if len(matches) != 1:
    raise RuntimeError(f"Expected one input-only manifest, found {matches}")
DATA = matches[0].parent
manifest = json.loads(matches[0].read_text(encoding="utf-8"))
if manifest["spec"]["scenes"] != SCENES or manifest["spec"]["heldout_ids"] != HELDOUT:
    raise ValueError("Unexpected frozen scene IDs")
if manifest["heldout_images_packaged"] is not False:
    raise ValueError("Held-out images must not be mounted for inference")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required")

start_total = time.perf_counter()
source_zip = WORK / "vggt_source.zip"
urlretrieve(f"https://github.com/facebookresearch/vggt/archive/{VGGT_COMMIT}.zip", source_zip)
with zipfile.ZipFile(source_zip) as archive:
    archive.extractall(WORK)
sys.path.insert(0, str(WORK / f"vggt-{VGGT_COMMIT}"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "einops", "safetensors", "huggingface_hub"], check=True)

from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402


def fit_similarity(predicted, target):
    pm, tm = predicted.mean(0), target.mean(0)
    p0, t0 = predicted - pm, target - tm
    u, singular, vt = np.linalg.svd(p0.T @ t0)
    correction = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
    rotation = u @ correction @ vt
    scale = float(np.trace(np.diag(singular) @ correction) / np.sum(p0**2))
    aligned = scale * p0 @ rotation + tm
    radius = float(np.sqrt(np.mean(np.sum(t0**2, axis=1))))
    rms = float(np.sqrt(np.mean(np.sum((aligned - target)**2, axis=1))) / radius)
    return rms, rotation, scale, pm, tm, radius


model = VGGT.from_pretrained("facebook/VGGT-1B").eval().to("cuda:0")
report = {
    "source": manifest["spec"]["source"],
    "source_commit": manifest["spec"]["source_commit"],
    "vggt_source_commit": VGGT_COMMIT,
    "model": "facebook/VGGT-1B",
    "heldout_images_used": False,
    "alignment": "Sim(3) fitted only to the first four annotated INPUT centers per scene; fifth annotated center excluded",
    "metric_scope": "first-four in-sample fit and fifth-input pose residual, not reserved-view reconstruction quality",
    "gpu": torch.cuda.get_device_name(0),
    "scenes": {},
}
for scene, ids in SCENES.items():
    try:
        rows = manifest["frames"][scene]
        if [row["frame_id"] for row in rows] != ids:
            raise ValueError(f"Unexpected frame order for {scene}")
        files = []
        for row in rows:
            source = DATA / row["file"]
            if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Input checksum mismatch for {scene} frame {row['frame_id']}")
            target_file = WORK / f"{scene}_{row['frame_id']:03}.png"
            with Image.open(source) as image:
                image.convert("RGB").save(target_file)
            files.append(str(target_file))
        images = load_and_preprocess_images(files).to("cuda:0")
        torch.cuda.reset_peak_memory_stats(0)
        start = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            predictions = model(images)
            extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
        torch.cuda.synchronize(0)
        predicted = extrinsic.squeeze(0).float().cpu().numpy()
        target = np.stack([np.asarray(row["camera_to_world_opengl"], dtype=np.float64) for row in rows])
        pred_centers = np.stack([-m[:3, :3].T @ m[:3, 3] for m in predicted]).astype(np.float64)
        target_centers = target[:, :3, 3]
        rms, rotation, scale, predicted_mean, target_mean, radius = fit_similarity(
            pred_centers[:4], target_centers[:4]
        )
        pred_forward = np.stack([m[:3, :3].T @ [0, 0, 1] for m in predicted])
        target_forward = -target[:, :3, 2]
        cosine = np.sum((pred_forward @ rotation) * target_forward, axis=1)
        errors = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        aligned_fifth = scale * (pred_centers[4] - predicted_mean) @ rotation + target_mean
        fifth_center_residual = float(np.linalg.norm(aligned_fifth - target_centers[4]) / radius)
        report["scenes"][scene] = {
            "status": "ok",
            "input_ids": ids,
            "normalized_input_center_rms": round(rms, 5),
            "mean_input_forward_error_degrees": round(float(errors[:4].mean()), 3),
            "per_input_forward_error_degrees": np.round(errors, 3).tolist(),
            "fifth_center_residual_normalized_by_first_four_radius": round(fifth_center_residual, 5),
            "fifth_forward_error_degrees": round(float(errors[4]), 3),
            "inference_seconds": round(time.perf_counter() - start, 2),
            "peak_pytorch_allocated_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
            "predicted_world_to_camera_opencv": predicted.tolist(),
            "predicted_intrinsics_px": intrinsic.squeeze(0).float().cpu().numpy().tolist(),
        }
    except Exception as error:
        report["scenes"][scene] = {
            "status": "error", "input_ids": ids,
            "error_type": type(error).__name__, "error_message": str(error)[:500],
        }
    finally:
        report["total_seconds"] = round(time.perf_counter() - start_total, 2)
        (WORK / "synthetic_camera_transfer_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        images = predictions = extrinsic = intrinsic = None
        torch.cuda.empty_cache()
    print(json.dumps({"scene": scene, **{k: v for k, v in report["scenes"][scene].items()
                                     if not k.startswith("predicted_")}}, indent=2), flush=True)
report["total_seconds"] = round(time.perf_counter() - start_total, 2)
report["overall_status"] = "ok" if all(row["status"] == "ok" for row in report["scenes"].values()) else "partial"
(WORK / "synthetic_camera_transfer_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
if report["overall_status"] != "ok":
    raise RuntimeError("One or more scene diagnostics failed; inspect the per-scene report")
