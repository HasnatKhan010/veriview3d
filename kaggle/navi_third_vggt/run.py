"""Infer third-object NAVI cameras using four RGB inputs only."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlretrieve
import zipfile

import torch

VGGT_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"
WORK = Path("/kaggle/working")
matches = list(Path("/kaggle/input").rglob("manifest.json"))
if len(matches) != 1:
    raise RuntimeError(f"Expected one four-RGB manifest, found {matches}")
data = matches[0].parent
manifest = json.loads(matches[0].read_text(encoding="utf-8"))
ids = manifest["input_ids"]
if len(ids) != 4 or manifest["heldout_images_packaged"] is not False:
    raise ValueError("Expected four RGB photos and no reserved photos")
if [row["frame_id"] for row in manifest["frames"]] != ids:
    raise ValueError("Input frame order differs")
actual_files = {path.name for path in data.iterdir() if path.is_file()}
expected_files = {"manifest.json"} | {row["file"] for row in manifest["frames"]}
# Kaggle consumes dataset-metadata.json on upload and does not mount it.
if actual_files not in (expected_files, expected_files | {"dataset-metadata.json"}):
    raise ValueError(f"Unexpected files in image-only Kaggle input: {sorted(actual_files)}")
for row in manifest["frames"]:
    if hashlib.sha256((data / row["file"]).read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"RGB checksum mismatch: {row['frame_id']}")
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
images = load_and_preprocess_images([str(data / row["file"]) for row in manifest["frames"]]).to("cuda:0")
torch.cuda.reset_peak_memory_stats(0)
inference_start = time.perf_counter()
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    predictions = model(images)
    extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
torch.cuda.synchronize(0)
report = {
    "overall_status": "ok", "source": manifest["source"],
    "object_id": manifest["object_id"], "scene": manifest["scene"],
    "annotation_sha256": manifest["annotation_sha256"], "input_ids": ids,
    "reserved_heldout_ids": manifest["reserved_heldout_ids"],
    "heldout_images_used": False, "annotated_cameras_used": False,
    "input_manifest_sha256": hashlib.sha256(matches[0].read_bytes()).hexdigest(),
    "input_preprocessing": manifest["preprocessing"] + "; VGGT standard square preprocessing",
    "vggt_source_commit": VGGT_COMMIT, "model": "facebook/VGGT-1B",
    "model_input_shape": list(images.shape),
    "predicted_world_to_camera_opencv": extrinsic.squeeze(0).float().cpu().numpy().tolist(),
    "predicted_intrinsics_px": intrinsic.squeeze(0).float().cpu().numpy().tolist(),
    "gpu": torch.cuda.get_device_name(0),
    "inference_seconds": round(time.perf_counter() - inference_start, 2),
    "total_seconds": round(time.perf_counter() - started, 2),
    "peak_pytorch_allocated_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
}
(WORK / "navi_third_vggt_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print(json.dumps({key: value for key, value in report.items() if not key.startswith("predicted_")}, indent=2), flush=True)
