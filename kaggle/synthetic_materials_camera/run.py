"""Compare raw and white-composited four-view VGGT cameras on Materials."""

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
SCENES = {"materials": [90, 1, 41, 76]}
VARIANTS = ("raw_rgb", "alpha_white")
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
    return rms, rotation


model = VGGT.from_pretrained("facebook/VGGT-1B").eval().to("cuda:0")
report = {
    "source": manifest["spec"]["source"],
    "source_commit": manifest["spec"]["source_commit"],
    "vggt_source_commit": VGGT_COMMIT,
    "model": "facebook/VGGT-1B",
    "variants": list(VARIANTS),
    "input_preprocessing": "raw_rgb: discard alpha without compositing; alpha_white: RGB*alpha + white*(1-alpha)",
    "heldout_images_used": False,
    "alignment": "Sim(3) fitted to all four annotated INPUT centers separately per scene",
    "metric_scope": "in-sample four-input camera diagnostic, not held-out reconstruction quality",
    "gpu": torch.cuda.get_device_name(0),
    "scenes": {},
}
for scene, variant, ids in [(scene, variant, ids) for scene, ids in SCENES.items() for variant in VARIANTS]:
    report["scenes"].setdefault(scene, {})
    try:
        rows = manifest["frames"][scene]
        if [row["frame_id"] for row in rows] != ids:
            raise ValueError(f"Unexpected frame order for {scene}")
        files = []
        for row in rows:
            source = DATA / row["file"]
            if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Input checksum mismatch for {scene} frame {row['frame_id']}")
            target_file = WORK / f"{scene}_{variant}_{row['frame_id']:03}.png"
            with Image.open(source) as image:
                if image.mode != "RGBA":
                    raise ValueError(f"Expected RGBA source: {source}")
                if variant == "raw_rgb":
                    prepared = image.convert("RGB")
                else:
                    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
                    prepared = Image.alpha_composite(background, image).convert("RGB")
                prepared.save(target_file)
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
        rms, rotation = fit_similarity(pred_centers, target_centers)
        pred_forward = np.stack([m[:3, :3].T @ [0, 0, 1] for m in predicted])
        target_forward = -target[:, :3, 2]
        cosine = np.sum((pred_forward @ rotation) * target_forward, axis=1)
        errors = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        report["scenes"][scene][variant] = {
            "status": "ok",
            "input_ids": ids,
            "normalized_input_center_rms": round(rms, 5),
            "mean_input_forward_error_degrees": round(float(errors.mean()), 3),
            "per_input_forward_error_degrees": np.round(errors, 3).tolist(),
            "inference_seconds": round(time.perf_counter() - start, 2),
            "peak_pytorch_allocated_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
            "predicted_world_to_camera_opencv": predicted.tolist(),
            "predicted_intrinsics_px": intrinsic.squeeze(0).float().cpu().numpy().tolist(),
        }
    except Exception as error:
        report["scenes"][scene][variant] = {
            "status": "error", "input_ids": ids,
            "error_type": type(error).__name__, "error_message": str(error)[:500],
        }
    finally:
        report["total_seconds"] = round(time.perf_counter() - start_total, 2)
        (WORK / "synthetic_camera_transfer_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        images = predictions = extrinsic = intrinsic = None
        torch.cuda.empty_cache()
    print(json.dumps({"scene": scene, "variant": variant, **{k: v for k, v in report["scenes"][scene][variant].items()
                                     if not k.startswith("predicted_")}}, indent=2), flush=True)
report["total_seconds"] = round(time.perf_counter() - start_total, 2)
report["overall_status"] = "ok" if all(row["status"] == "ok" for variants in report["scenes"].values()
                                      for row in variants.values()) else "partial"
(WORK / "synthetic_camera_transfer_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
if report["overall_status"] != "ok":
    raise RuntimeError("One or more scene diagnostics failed; inspect the per-scene report")
