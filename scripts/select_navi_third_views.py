"""Choose four inputs and eight reserved third-object NAVI views using annotations only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.navi_preprocess import quaternion_to_rotation  # noqa: E402

BASE = ROOT / "data" / "navi_third"
OUTPUT = ROOT / "results" / "navi_third" / "view_selection.json"


def direction(row: dict) -> np.ndarray:
    rotation = quaternion_to_rotation(row["camera"]["q"])
    translation = np.asarray(row["camera"]["t"], dtype=np.float64)
    center = -rotation.T @ translation
    length = np.linalg.norm(center)
    if not np.isfinite(center).all() or length < 1e-6:
        raise ValueError("Invalid NAVI camera center")
    return center / length


def choose(pool: dict[int, np.ndarray], selected: list[int], count: int) -> list[int]:
    chosen = []
    while len(chosen) < count:
        remaining = [frame_id for frame_id in sorted(pool) if frame_id not in selected and frame_id not in chosen]
        if not remaining:
            raise ValueError("Not enough non-occluded source frames")
        if not selected and not chosen:
            winner = remaining[0]
        else:
            prior = [pool[frame_id] for frame_id in selected + chosen]
            winner = max(remaining, key=lambda frame_id: (
                min(float(np.degrees(np.arccos(np.clip(np.dot(pool[frame_id], other), -1, 1))))
                    for other in prior),
                -frame_id,
            ))
        chosen.append(winner)
    return chosen


def main() -> None:
    fetch = json.loads((BASE / "fetch_report.json").read_text(encoding="utf-8"))
    source = BASE / fetch["object_id"] / fetch["scene"] / "annotations.json"
    annotation_bytes = source.read_bytes()
    rows = json.loads(annotation_bytes)
    by_id = {int(Path(row["filename"]).stem): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate NAVI frame IDs")
    candidates = {frame_id: direction(row) for frame_id, row in by_id.items()
                  if not row.get("occluded", False)}
    train = {frame_id: value for frame_id, value in candidates.items()
             if by_id[frame_id]["split"] == "train"}
    if len(train) < 4 or len(candidates) < 12:
        raise ValueError("Insufficient non-occluded frames")
    inputs = choose(train, [], 4)
    heldout = choose(candidates, inputs, 8)
    report = {
        "source": fetch["source_url"], "object_id": fetch["object_id"], "scene": fetch["scene"],
        "annotation_sha256": hashlib.sha256(annotation_bytes).hexdigest(),
        "selection_rule": "lowest-ID non-occluded train start, then maximize minimum camera-center angular separation with lower-ID ties; reserve eight from remaining non-occluded frames with the same rule",
        "input_ids": inputs, "heldout_ids": heldout,
        "input_splits": [by_id[frame_id]["split"] for frame_id in inputs],
        "heldout_splits": [by_id[frame_id]["split"] for frame_id in heldout],
        "images_used_for_selection": False,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
