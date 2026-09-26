"""Prepare the frozen three-arm appearance diagnostic without held-out RGBs."""

import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_navi_hull import carve, project  # noqa: E402
from evaluate_navi_points import camera_centers, fit_similarity  # noqa: E402
from evaluate_navi_third_mask_hull import camera, letterbox_mask  # noqa: E402

OUTPUT = ROOT / "data" / "navi_third_appearance_upload"
DATASET_ID = "hasnatkhan010/veriview3d-navi-third-appearance-v1"
SIZE = 512


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol_sha(path: Path) -> str:
    # Git may check text out with CRLF on Windows; protocol content is unchanged.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def aligned_camera(view: np.ndarray, alignment: tuple) -> np.ndarray:
    """Move a camera through a row-vector Sim(3), preserving projection."""
    scale, rotation, predicted_mean, target_mean = alignment
    center = -view[:3, :3].T @ view[:3, 3]
    center = scale * (center - predicted_mean) @ rotation + target_mean
    aligned = np.eye(4, dtype=np.float64)
    aligned[:3, :3] = view[:3, :3] @ rotation
    aligned[:3, 3] = -aligned[:3, :3] @ center
    return aligned


def sample_initialization(hull: np.ndarray, cameras: list, images: list,
                          count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if len(hull) < count:
        raise ValueError(f"Only {len(hull)} hull voxels for {count} Gaussian samples")
    xyz = hull[np.random.default_rng(seed).choice(len(hull), count, replace=False)]
    color_sum = np.zeros((count, 3), dtype=np.float32)
    color_count = np.zeros((count, 1), dtype=np.float32)
    for (view, k), image in zip(cameras, images):
        x, y, valid = project(xyz, view, k, SIZE)
        valid &= image[np.clip(y, 0, SIZE - 1), np.clip(x, 0, SIZE - 1), 3] > 127
        color_sum[valid] += image[y[valid], x[valid], :3].astype(np.float32) / 255.0
        color_count[valid] += 1
    colors = np.where(color_count > 0, color_sum / np.maximum(color_count, 1), 0.5)
    return xyz.astype(np.float32), np.clip(colors, 0.01, 0.99).astype(np.float32)


def main() -> None:
    split = json.loads((ROOT / "benchmarks/navi_third_split_v1.json").read_text(encoding="utf-8"))
    protocol_path = ROOT / "benchmarks/navi_third_appearance_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    foreground = json.loads((ROOT / "evidence/navi_third_foreground_2026-09-25.json").read_text(encoding="utf-8"))
    gpu_path = ROOT / "results/navi_third/vggt_gpu_v1/navi_third_vggt_report.json"
    gpu = json.loads(gpu_path.read_text(encoding="utf-8"))
    previous = json.loads((ROOT / "evidence/navi_third_vggt_camera_hull_2026-09-25.json").read_text(encoding="utf-8"))
    rgb_root = ROOT / "data/navi_third_vggt_upload"
    rgb_manifest = json.loads((rgb_root / "manifest.json").read_text(encoding="utf-8"))
    if (protocol["four_input_ids"] != split["input_ids"] or protocol["eight_heldout_ids"] != split["heldout_ids"] or
            sha(gpu_path) != previous["gpu_report_sha256"] or
            sha(rgb_root / "manifest.json") != gpu["input_manifest_sha256"]):
        raise ValueError("Frozen camera, photo package or appearance split differs")
    source = ROOT / "data/navi_third" / split["object_id"] / split["scene"]
    if sha(source / "annotations.json") != split["annotation_sha256"]:
        raise ValueError("Annotations differ from frozen split")
    by_id = {int(Path(row["filename"]).stem): row for row in json.loads((source / "annotations.json").read_text(encoding="utf-8"))}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    images, annotated, frozen_masks = [], [], []
    for index, frame_id in enumerate(split["input_ids"], 1):
        rgb = rgb_root / f"rgb_{frame_id:03}.png"
        if rgb_manifest["frames"][index - 1]["frame_id"] != frame_id or sha(rgb) != rgb_manifest["frames"][index - 1]["sha256"]:
            raise ValueError("Frozen RGB checksum differs")
        image = np.asarray(Image.open(rgb).convert("RGB"))
        mask_path = ROOT / "results/navi_third/foreground_gpu_v1" / f"photo_{index}_mask.png"
        if sha(mask_path) != foreground["photos"][index - 1]["mask_sha256"]:
            raise ValueError("Frozen SAM2 mask differs")
        height, width = by_id[frame_id]["image_size"]
        mask = letterbox_mask(mask_path, (width, height))
        rgba = np.dstack((image, mask.astype(np.uint8) * 255))
        if rgba.shape != (512, 512, 4):
            raise ValueError("Expected 512-square frozen letterboxed input")
        Image.fromarray(rgba).save(OUTPUT / f"input_{frame_id:03}.png")
        images.append(rgba)
        frozen_masks.append(mask)
        annotated.append(camera(by_id[frame_id]))
    raw_views = np.asarray(gpu["predicted_world_to_camera_opencv"], dtype=np.float64)
    raw_k = np.asarray(gpu["predicted_intrinsics_px"], dtype=np.float64)
    alignment = fit_similarity(camera_centers(raw_views), camera_centers(np.stack([view for view, _ in annotated])))
    estimated = []
    for view, k in zip(raw_views, raw_k):
        intrinsic = k.copy()
        intrinsic[:2, :] *= SIZE / 518.0
        estimated.append((aligned_camera(view, alignment), intrinsic))
    axis = np.linspace(-1.5, 1.5, protocol["grid_resolution"], dtype=np.float32)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    annotated_hull = carve(grid, [(v, k, mask) for (v, k), mask in zip(annotated, frozen_masks)], None)
    # Exactly reproduce the earlier 518-square estimated camera hull.
    masks_518 = [cv2.resize(mask.astype(np.uint8), (518, 518), interpolation=cv2.INTER_NEAREST) > 0 for mask in frozen_masks]
    estimated_hull = carve(grid, [(v, k, mask) for v, k, mask in zip(raw_views, raw_k, masks_518)], alignment)
    if (len(annotated_hull) != previous["annotated_camera_control"]["surviving_voxels"] or
            len(estimated_hull) != previous["estimated_camera"]["surviving_voxels"]):
        raise ValueError("Frozen hull voxel counts did not reproduce")
    for filename, hull, cams in (("shared_init.npz", annotated_hull, annotated),
                                 ("estimated_init.npz", estimated_hull, estimated)):
        xyz, colors = sample_initialization(hull, cams, images, protocol["gaussian_count"], protocol["seed"])
        np.savez(OUTPUT / filename, means=xyz, colors=colors)
    branches = {
        "annotated_shared_init": {"initialization": "shared_init.npz", "cameras": annotated},
        "estimated_shared_init": {"initialization": "shared_init.npz", "cameras": estimated},
        "estimated_own_init": {"initialization": "estimated_init.npz", "cameras": estimated},
    }
    branch_rows = {}
    for name, branch in branches.items():
        branch_rows[name] = {"initialization": branch["initialization"],
                             "views": [view.tolist() for view, _ in branch["cameras"]],
                             "intrinsics": [k.tolist() for _, k in branch["cameras"]]}
    filenames = [f"input_{frame_id:03}.png" for frame_id in split["input_ids"]] + ["shared_init.npz", "estimated_init.npz"]
    file_hashes = {name: sha(OUTPUT / name) for name in filenames}
    heldout = [{"frame_id": frame_id, "view": camera(by_id[frame_id])[0].tolist(),
                "intrinsic": camera(by_id[frame_id])[1].tolist()} for frame_id in split["heldout_ids"]]
    manifest = {"object_id": split["object_id"], "scene": split["scene"],
                "input_ids": split["input_ids"], "heldout_ids": split["heldout_ids"],
                "annotation_sha256": split["annotation_sha256"], "vggt_report_sha256": sha(gpu_path),
                "protocol_sha256": protocol_sha(protocol_path), "protocol": protocol,
                "branches": branch_rows, "heldout_render_cameras": heldout,
                "heldout_rgb_masks_packaged": False, "file_sha256": file_hashes,
                "hull_voxels": {"annotated": int(len(annotated_hull)), "estimated": int(len(estimated_hull))}}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUTPUT / "dataset-metadata.json").write_text(json.dumps({
        "title": "VeriView3D NAVI Third Appearance V1", "id": DATASET_ID,
        "licenses": [{"name": "unknown"}],
        "description": "Private research-only NAVI four RGB inputs with frozen SAM2 masks, camera metadata and two initializations. No held-out photos or masks. Source https://github.com/google/navi; redistribution rights not asserted.",
    }, indent=2) + "\n", encoding="utf-8")
    expected = set(filenames) | {"manifest.json", "dataset-metadata.json"}
    actual = {path.relative_to(OUTPUT).as_posix() for path in OUTPUT.rglob("*") if path.is_file()}
    if expected != actual:
        raise ValueError(f"Unexpected GPU package files: {sorted(expected ^ actual)}")
    snapshot = {"protocol": "benchmarks/navi_third_appearance_v1.json", "private_dataset": DATASET_ID,
                "manifest_sha256": sha(OUTPUT / "manifest.json"), "file_sha256": file_hashes,
                "hull_voxels": manifest["hull_voxels"], "heldout_rgb_masks_packaged": False,
                "shared_initialization_identical": branches["annotated_shared_init"]["initialization"] == branches["estimated_shared_init"]["initialization"]}
    destination = ROOT / "benchmarks/navi_third_appearance_package_v1.json"
    if destination.exists() and json.loads(destination.read_text(encoding="utf-8")) != snapshot:
        raise ValueError("Regenerated package differs from committed snapshot")
    destination.write_text(json.dumps(snapshot, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(snapshot, indent=2))


if __name__ == "__main__":
    main()
