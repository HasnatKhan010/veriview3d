"""Generate an exploratory four-photo rhino mesh from an input-only dataset.

Hunyuan3D-2mv is a pretrained generative model. This job does not use the
eight reserved NAVI reference photos or claim registered geometry accuracy.
"""

import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlretrieve
import zipfile

from PIL import Image
import numpy as np
import torch

SOURCE_COMMIT = "f8db63096c8282cb27354314d896feba5ba6ff8a"
MODEL_REVISION = "3a761b539b29fe4ff64714813aa9560fd66f5de0"
MODEL_ID = "tencent/Hunyuan3D-2mv"
ROLE_IDS = {"front": 22, "left": 14, "back": 6, "right": 13}
SEED = 12345
STEPS = 50
OCTREE_RESOLUTION = 380
NUM_CHUNKS = 20_000
WORK = Path("/kaggle/working")
TEMP = Path("/kaggle/temp/veriview3d_hunyuan")
TEMP.mkdir(parents=True, exist_ok=True)
matches = list(Path("/kaggle/input").rglob("mesh_input_manifest.json"))
if len(matches) != 1:
    raise RuntimeError(f"Expected one input-only mesh manifest, found {matches}")
DATA = matches[0].parent
manifest = json.loads(matches[0].read_text())
if manifest["role_to_frame_id"] != ROLE_IDS or set(manifest["source_input_ids"]) != set(ROLE_IDS.values()):
    raise ValueError("Unexpected frozen input-role mapping")
if manifest["reserved_heldout_ids"] != [17, 18, 23, 25, 27, 28, 29, 30]:
    raise ValueError("Unexpected reserved NAVI references")
assert torch.cuda.is_available(), "CUDA GPU required"

start_total = time.perf_counter()
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "diffusers==0.33.1", "transformers==4.51.3", "accelerate==1.8.1",
    "omegaconf==2.3.0", "einops", "pymeshlab", "trimesh", "pygltflib",
    "xatlas", "huggingface_hub", "safetensors",
], check=True)

source_zip = TEMP / "hunyuan_source.zip"
urlretrieve(f"https://github.com/Tencent-Hunyuan/Hunyuan3D-2/archive/{SOURCE_COMMIT}.zip", source_zip)
with zipfile.ZipFile(source_zip) as archive:
    root_name = archive.namelist()[0].split("/")[0]
    if not root_name.startswith("Hunyuan3D-2-"):
        raise ValueError("Unexpected source archive root")
    archive.extractall(TEMP)
sys.path.insert(0, str(TEMP / root_name))

from huggingface_hub import snapshot_download  # noqa: E402
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline  # noqa: E402
import trimesh  # noqa: E402

images = {role: Image.open(DATA / f"{role}.png").convert("RGBA") for role in ROLE_IDS}
for role, image in images.items():
    if image.size != (512, 512) or image.getchannel("A").getextrema() != (0, 255):
        raise ValueError(f"Missing or invalid masked 512-pixel input: {role}")

model_dir = snapshot_download(
    repo_id=MODEL_ID,
    revision=MODEL_REVISION,
    allow_patterns=[
        "hunyuan3d-dit-v2-mv/config.yaml",
        "hunyuan3d-dit-v2-mv/model.fp16.safetensors",
    ],
    cache_dir=str(TEMP / "hf_cache"),
)
pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    model_dir, subfolder="hunyuan3d-dit-v2-mv", variant="fp16", use_safetensors=True,
)
torch.cuda.reset_peak_memory_stats(0)
start_inference = time.perf_counter()
with torch.inference_mode():
    mesh = pipeline(
        image=images,
        num_inference_steps=STEPS,
        octree_resolution=OCTREE_RESOLUTION,
        num_chunks=NUM_CHUNKS,
        generator=torch.manual_seed(SEED),
        output_type="trimesh",
    )[0]
torch.cuda.synchronize(0)
if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
    raise RuntimeError("Model did not return a nonempty triangular mesh")
mesh.export(WORK / "rhino_multiview_mesh.glb")
components = trimesh.graph.connected_components(
    mesh.face_adjacency, nodes=np.arange(len(mesh.faces)), min_len=1,
)
report = {
    "dataset": manifest["dataset"],
    "role_to_frame_id": ROLE_IDS,
    "source_commit": SOURCE_COMMIT,
    "model_id": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "seed": SEED,
    "inference_steps": STEPS,
    "octree_resolution": OCTREE_RESOLUTION,
    "num_chunks": NUM_CHUNKS,
    "mesh_vertices": int(len(mesh.vertices)),
    "mesh_faces": int(len(mesh.faces)),
    "mesh_components": int(len(components)),
    "watertight": bool(mesh.is_watertight),
    "bounds": mesh.bounds.tolist(),
    "mesh_glb_bytes": (WORK / "rhino_multiview_mesh.glb").stat().st_size,
    "gpu": torch.cuda.get_device_name(0),
    "peak_pytorch_allocated_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
    "inference_seconds": round(time.perf_counter() - start_inference, 2),
    "total_seconds": round(time.perf_counter() - start_total, 2),
    "caveat": "Untextured, generative, unregistered mesh; no held-out geometry or image-quality claim",
}
(WORK / "mesh_trial_report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2), flush=True)
