"""Check NAVI camera/mask geometry before an expensive Gaussian run."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "navi_rhino" / "processed_v1"
manifest = json.loads((SOURCE / "manifest.json").read_text())
by_id = {row["frame_id"]: row for row in manifest["frames"]}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--resolution", type=int, default=64)
args = parser.parse_args()
if not 32 <= args.resolution <= 192:
    parser.error("resolution must be between 32 and 192")
axis = np.linspace(-1.5, 1.5, args.resolution, dtype=np.float32)
grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
occupied = np.ones(len(grid), dtype=bool)
per_view = []
for frame_id in manifest["input_ids"]:
    frame = by_id[frame_id]
    matrix = np.asarray(frame["world_to_camera_opencv"])
    k = np.asarray(frame["intrinsic_px"])
    mask = np.asarray(Image.open(SOURCE / "mask" / f"{frame_id:03}.png")) > 127
    camera = grid @ matrix[:3, :3].T + matrix[:3, 3] / 100.0
    depth = camera[:, 2]
    safe = np.maximum(depth, 1e-6)
    u = np.rint(k[0, 0] * camera[:, 0] / safe + k[0, 2]).astype(int)
    v = np.rint(k[1, 1] * camera[:, 1] / safe + k[1, 2]).astype(int)
    valid = (depth > 0) & (u >= 0) & (u < 512) & (v >= 0) & (v < 512)
    inside = np.zeros(len(grid), dtype=bool)
    inside[valid] = mask[v[valid], u[valid]]
    occupied &= inside
    center_u = round(k[0, 0] * matrix[0, 3] / matrix[2, 3] + k[0, 2])
    center_v = round(k[1, 1] * matrix[1, 3] / matrix[2, 3] + k[1, 2])
    per_view.append({
        "frame_id": frame_id,
        "mask_projected_voxels": int(inside.sum()),
        "origin_pixel": [center_u, center_v],
        "origin_inside_mask": bool(mask[center_v, center_u]) if 0 <= center_u < 512 and 0 <= center_v < 512 else False,
    })
survivors = grid[occupied]
print(json.dumps({
    "world_scale_divisor": 100,
    "grid_resolution": args.resolution,
    "input_views": per_view,
    "hull_voxels": int(len(survivors)),
    "hull_min": survivors.min(0).tolist() if len(survivors) else None,
    "hull_max": survivors.max(0).tolist() if len(survivors) else None,
}, indent=2))
