"""Project only four frozen NAVI input photos onto the frozen generated mesh.

This exploratory vertex-color bake uses oracle input cameras and masks. It is
not a learned texture model or evidence that generated surfaces are correct.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "navi_rhino" / "processed_v1"
INPUT_IDS = [6, 13, 14, 22]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=ROOT / "results/navi_rhino/mesh_kaggle/rhino_multiview_mesh.glb")
    parser.add_argument("--alignment", type=Path, default=ROOT / "results/navi_rhino/mesh_alignment/input_only_alignment.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/navi_rhino/mesh_color_pilot")
    args = parser.parse_args()

    mesh_hash = hashlib.sha256(args.mesh.read_bytes()).hexdigest()
    alignment = json.loads(args.alignment.read_text(encoding="utf-8"))
    if alignment["mesh_sha256"] != mesh_hash or alignment["input_ids"] != INPUT_IDS:
        raise ValueError("Mesh or four-input alignment differs from the frozen pilot")
    parameters = np.asarray(alignment["parameters_xyz_euler_log_scale_translation"], dtype=np.float64)
    rotation = Rotation.from_euler("xyz", parameters[:3]).as_matrix()
    scale = float(np.exp(parameters[3]))

    mesh = trimesh.load(args.mesh, force="mesh")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64) @ rotation.T
    points = vertices @ rotation.T * scale + parameters[4:7]
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if manifest["input_ids"] != INPUT_IDS:
        raise ValueError("Unexpected NAVI input split")
    by_id = {row["frame_id"]: row for row in manifest["frames"]}
    color_sum = np.zeros((len(vertices), 3), dtype=np.float64)
    weight_sum = np.zeros(len(vertices), dtype=np.float64)
    per_view = []
    for frame_id in INPUT_IDS:
        frame = by_id[frame_id]
        view = np.asarray(frame["world_to_camera_opencv"], dtype=np.float64).copy()
        view[:3, 3] /= 100.0
        k = np.asarray(frame["intrinsic_px"], dtype=np.float64)
        photo = cv2.imread(str(DATA / "rgba" / f"{frame_id:03}.png"), cv2.IMREAD_UNCHANGED)
        if photo is None or photo.shape != (512, 512, 4):
            raise FileNotFoundError(f"Missing 512-pixel RGBA input {frame_id}")
        inner_mask = cv2.erode((photo[:, :, 3] > 127).astype(np.uint8),
                               np.ones((5, 5), dtype=np.uint8)) > 0
        camera = points @ view[:3, :3].T + view[:3, 3]
        depth = camera[:, 2]
        positive = depth > 1e-5
        index = np.flatnonzero(positive)
        x = np.rint(k[0, 0] * camera[index, 0] / depth[index] + k[0, 2]).astype(np.int32)
        y = np.rint(k[1, 1] * camera[index, 1] / depth[index] + k[1, 2]).astype(np.int32)
        inside = (x >= 0) & (x < 512) & (y >= 0) & (y < 512)
        index, x, y = index[inside], x[inside], y[inside]
        zbuffer = np.full((512, 512), np.inf, dtype=np.float32)
        np.minimum.at(zbuffer, (y, x), depth[index].astype(np.float32))
        nearest = cv2.erode(zbuffer, np.ones((3, 3), dtype=np.uint8))
        center = -view[:3, :3].T @ view[:3, 3]
        toward_camera = center - points[index]
        toward_camera /= np.maximum(np.linalg.norm(toward_camera, axis=1, keepdims=True), 1e-10)
        facing = np.einsum("ij,ij->i", normals[index], toward_camera)
        accepted = inner_mask[y, x] & (facing > 0.1) & (depth[index] <= nearest[y, x] + 0.02)
        chosen = index[accepted]
        confidence = facing[accepted]
        rgb = photo[y[accepted], x[accepted], :3][:, ::-1].astype(np.float64)
        color_sum[chosen] += rgb * confidence[:, None]
        weight_sum[chosen] += confidence
        per_view.append({"frame_id": frame_id, "accepted_vertices": int(len(chosen))})

    colors = np.full((len(vertices), 4), 255, dtype=np.uint8)
    colors[:, :3] = 170
    covered = weight_sum > 0
    colors[covered, :3] = np.rint(color_sum[covered] / weight_sum[covered, None]).clip(0, 255).astype(np.uint8)
    mesh.visual.vertex_colors = colors
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "rhino_vertex_color.glb"
    mesh.export(destination)
    report = {
        "source_mesh_sha256": mesh_hash,
        "input_ids": INPUT_IDS,
        "uses_heldout_photos": False,
        "alignment": str(args.alignment),
        "visibility": "5x5-eroded input alpha, outward cosine > 0.1, depth within 0.02 of 3x3 nearest projected vertex",
        "fallback_rgb": [170, 170, 170],
        "vertices": int(len(vertices)),
        "colored_vertices": int(covered.sum()),
        "colored_fraction": round(float(covered.mean()), 5),
        "per_view": per_view,
        "output_glb_bytes": destination.stat().st_size,
    }
    (args.output_dir / "color_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
