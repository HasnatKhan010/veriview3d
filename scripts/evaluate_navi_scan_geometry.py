"""Compare the frozen four-view rhino mesh with the official NAVI scan."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from align_navi_mesh import load_views, score, transform  # noqa: E402

SPEC = ROOT / "benchmarks" / "navi_rhino_scan_geometry_v1.json"
GENERATED = ROOT / "results" / "navi_rhino" / "mesh_kaggle" / "rhino_multiview_mesh.glb"
ALIGNMENT = ROOT / "results" / "navi_rhino" / "mesh_alignment" / "input_only_alignment.json"
SCAN_DIR = ROOT / "data" / "navi_rhino" / "scan_v1"
OUTPUT = ROOT / "results" / "navi_rhino" / "scan_geometry_v1" / "report.json"


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh")
    if (not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0 or
            not np.isfinite(mesh.vertices).all()):
        raise ValueError(f"Invalid triangle mesh: {path}")
    return mesh


def main() -> None:
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    alignment = json.loads(ALIGNMENT.read_text(encoding="utf-8"))
    fetch = json.loads((SCAN_DIR / "fetch_report.json").read_text(encoding="utf-8"))
    scan_path = SCAN_DIR / spec["scan_object"]
    if (digest(GENERATED) != spec["generated_mesh_sha256"] or
            digest(ALIGNMENT) != spec["input_only_alignment_sha256"] or
            alignment["mesh_sha256"] != spec["generated_mesh_sha256"] or
            alignment["input_ids"] != spec["input_ids"] or
            alignment["reserved_heldout_ids"] != spec["heldout_ids"] or
            fetch["source_url"] != spec["official_source"] or
            fetch["scene_prefix"] != spec["scan_archive_prefix"]):
        raise ValueError("Frozen mesh, alignment or official scan source differs")
    scan_hash = digest(scan_path)
    if not any(row["name"] == scan_path.name and row["sha256"] == scan_hash for row in fetch["files"]):
        raise ValueError("Official scan checksum differs from fetch report")

    generated = load_mesh(GENERATED)
    reference = load_mesh(scan_path)
    parameters = np.asarray(alignment["parameters_xyz_euler_log_scale_translation"], dtype=np.float64)
    if parameters.shape != (7,) or not np.isfinite(parameters).all():
        raise ValueError("Invalid frozen input-only alignment")
    generated.vertices = transform(np.asarray(generated.vertices, dtype=np.float64), parameters)
    reference.vertices = np.asarray(reference.vertices, dtype=np.float64) / 100.0

    manifest = json.loads((ROOT / "data" / "navi_rhino" / "processed_v1" / "manifest.json").read_text(encoding="utf-8"))
    if manifest["input_ids"] != spec["input_ids"] or manifest["heldout_ids"] != spec["heldout_ids"]:
        raise ValueError("Prepared NAVI image split differs")
    by_id = {row["frame_id"]: row for row in manifest["frames"]}
    views = load_views(spec["input_ids"], by_id, 128)
    input_mean, input_rows = score(np.asarray(reference.vertices), views, 3)
    report = {
        "protocol": str(SPEC.relative_to(ROOT)),
        "official_scan_sha256": scan_hash,
        "generated_mesh_sha256": spec["generated_mesh_sha256"],
        "input_only_alignment_sha256": spec["input_only_alignment_sha256"],
        "scan_vertices": len(reference.vertices), "scan_faces": len(reference.faces),
        "generated_vertices": len(generated.vertices), "generated_faces": len(generated.faces),
        "scan_input_projection_mean_iou": round(input_mean, 5),
        "scan_input_projection_per_view": input_rows,
        "scan_frame_sanity_passed": input_mean >= 0.5,
        "surface_metrics": None,
    }
    if input_mean < 0.5:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    count = spec["surface_sample_count_each"]
    generated_points, _ = trimesh.sample.sample_surface(generated, count, seed=spec["generated_sample_seed"])
    scan_points, _ = trimesh.sample.sample_surface(reference, count, seed=spec["scan_sample_seed"])
    diagonal = float(np.linalg.norm(np.ptp(reference.vertices, axis=0)))
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("Degenerate reference bounding box")
    generated_to_scan = cKDTree(scan_points).query(generated_points, workers=-1)[0] / diagonal
    scan_to_generated = cKDTree(generated_points).query(scan_points, workers=-1)[0] / diagonal
    thresholds = {}
    for threshold in (0.01, 0.02):
        precision = float(np.mean(generated_to_scan <= threshold))
        recall = float(np.mean(scan_to_generated <= threshold))
        fscore = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        thresholds[f"{int(threshold * 100)}pct"] = {
            "threshold_reference_diagonal": threshold,
            "precision_generated_to_scan": round(precision, 5),
            "recall_scan_to_generated": round(recall, 5),
            "fscore": round(fscore, 5),
        }
    report["surface_metrics"] = {
        "surface_points_each": count,
        "reference_bbox_diagonal_after_divide_by_100": round(diagonal, 6),
        "mean_generated_to_scan_normalized": round(float(generated_to_scan.mean()), 6),
        "mean_scan_to_generated_normalized": round(float(scan_to_generated.mean()), 6),
        "bidirectional_mean_normalized": round(float((generated_to_scan.mean() + scan_to_generated.mean()) / 2), 6),
        "p95_generated_to_scan_normalized": round(float(np.quantile(generated_to_scan, 0.95)), 6),
        "p95_scan_to_generated_normalized": round(float(np.quantile(scan_to_generated, 0.95)), 6),
        "thresholds": thresholds,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
