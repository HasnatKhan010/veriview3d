"""Score every reserved view at both frozen checkpoints; never select a best run."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from veriview3d.evaluation import evaluate_premultiplied_directory, json_safe_metrics  # noqa: E402
from evaluate_navi_third_mask_hull import letterbox_mask  # noqa: E402
from package_navi_third_appearance import protocol_sha  # noqa: E402

GPU = ROOT / "results/navi_third/surface_gpu_v1"
OUTPUT = ROOT / "results/navi_third/surface_evaluation_v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def white_composite(path: Path, premultiplied: bool) -> Image.Image:
    rgba = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255
    rgb, alpha = rgba[:, :, :3], rgba[:, :, 3:4]
    composite = rgb + (1 - alpha) if premultiplied else rgb * alpha + (1 - alpha)
    return Image.fromarray(np.rint(np.clip(composite, 0, 1) * 255).astype(np.uint8))


def main() -> None:
    global GPU, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-workspace", type=Path, required=True)
    args = parser.parse_args()
    GPU = args.source_workspace / "results/navi_third/surface_gpu_v1"
    OUTPUT = args.source_workspace / "results/navi_third/surface_evaluation_v1"
    spec_path = ROOT / "benchmarks/navi_third_surface_v1.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    addendum_path = ROOT / "benchmarks/navi_third_surface_protocol_addendum_v1.json"
    addendum = json.loads(addendum_path.read_text(encoding="utf-8"))
    if addendum["parent_protocol_sha256"] != protocol_sha(spec_path):
        raise ValueError("Protocol correction refers to another frozen study")
    package = json.loads((ROOT / "benchmarks/navi_third_surface_package_v1.json").read_text(encoding="utf-8"))
    split = json.loads((ROOT / "benchmarks/navi_third_split_v1.json").read_text(encoding="utf-8"))
    gpu_path = GPU / "navi_third_surface_report.json"
    gpu = json.loads(gpu_path.read_text(encoding="utf-8"))
    if (gpu["overall_status"] != "ok" or gpu["manifest_sha256"] != package["manifest_sha256"] or
            gpu["protocol_sha256"] != protocol_sha(spec_path) or gpu["input_ids"] != split["input_ids"] or
            gpu["heldout_ids"] != split["heldout_ids"] or gpu["heldout_rgb_masks_used_for_training"] or
            gpu["heldout_rgb_masks_packaged"] or gpu["steps"] != spec["steps"] or
            gpu["gaussian_count"] != spec["gaussian_count"] or set(gpu["branches"]) != set(spec["branches"])):
        raise ValueError("Frozen appearance protocol, GPU completion or provenance differs")
    for name in spec["branches"]:
        row = gpu["branches"][name]
        init = {"volume_average": "volume_init.npz", "surface_average": "surface_average_init.npz", "surface_visible": "surface_visible_init.npz"}[name]
        if row["status"] != "ok" or row["initialization_sha256"] != package["file_sha256"][init]:
            raise ValueError(f"Branch {name} initialization or status differs")
        checkpoint = GPU / name / "checkpoint.pt"
        if sha(checkpoint) != row["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint checksum differs for {name}")
        for step in (spec["diagnostic_checkpoint"], spec["steps"]):
            folder = GPU / name / f"step_{step:04}"
            expected_files = {f"r_{frame_id:03}.png" for frame_id in split["heldout_ids"]}
            if {p.name for p in folder.iterdir() if p.is_file()} != expected_files:
                raise ValueError(f"Incomplete or extra held-out images in {folder}")
            for filename in expected_files:
                path = folder / filename
                key = path.relative_to(GPU).as_posix()
                if sha(path) != gpu["output_file_sha256"][key]:
                    raise ValueError(f"GPU output checksum differs: {key}")
    source = args.source_workspace / "data/navi_third" / split["object_id"] / split["scene"]
    if sha(source / "annotations.json") != split["annotation_sha256"]:
        raise ValueError("Source annotations differ")
    by_id = {int(Path(row["filename"]).stem): row for row in json.loads((source / "annotations.json").read_text(encoding="utf-8"))}
    references = OUTPUT / "references"
    references.mkdir(parents=True, exist_ok=True)
    source_hashes = []
    for frame_id in split["heldout_ids"]:
        photo = source / "images" / f"{frame_id:03}.jpg"
        mask_path = source / "masks" / f"{frame_id:03}.png"
        with Image.open(photo) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = image.size
        if [height, width] != by_id[frame_id]["image_size"]:
            raise ValueError("Held-out photo dimensions or orientation differ")
        scale = 512 / max(width, height)
        resized = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (512, 512), (127, 127, 127))
        canvas.paste(resized, ((512 - resized.width) // 2, (512 - resized.height) // 2))
        mask = letterbox_mask(mask_path, (width, height))
        rgba = np.dstack((np.asarray(canvas), mask.astype(np.uint8) * 255))
        destination = references / f"r_{frame_id:03}.png"
        Image.fromarray(rgba).save(destination)
        display = OUTPUT / "display/reference"
        display.mkdir(parents=True, exist_ok=True)
        white_composite(destination, False).save(display / destination.name)
        source_hashes.append({"frame_id": frame_id, "original_rgb_sha256": sha(photo),
                              "original_mask_sha256": sha(mask_path), "reference_rgba_sha256": sha(destination)})
    results = {}
    for name in spec["branches"]:
        results[name] = {str(step): json_safe_metrics(evaluate_premultiplied_directory(references, GPU / name / f"step_{step:04}"))
                         for step in (spec["diagnostic_checkpoint"], spec["steps"])}
        for step in (spec["diagnostic_checkpoint"], spec["steps"]):
            display = OUTPUT / "display" / name / f"step_{step:04}"
            display.mkdir(parents=True, exist_ok=True)
            for frame_id in split["heldout_ids"]:
                filename = f"r_{frame_id:03}.png"
                white_composite(GPU / name / f"step_{step:04}" / filename, True).save(display / filename)
    contrasts = {}
    for name, control_name in (("surface_average", "volume_average"), ("surface_visible", "surface_average"), ("surface_visible", "volume_average")):
        control = results[control_name][str(spec["steps"])]
        estimated = results[name][str(spec["steps"])]
        metrics = ("psnr_db", "foreground_psnr_db", "ssim", "silhouette_iou")
        deltas = [{"image": a["image"], **{key: round(b[key] - a[key], 5) for key in metrics}}
                  for a, b in zip(control["per_view"], estimated["per_view"])]
        if any(a["image"] != b["image"] for a, b in zip(control["per_view"], estimated["per_view"])):
            raise ValueError("Paired evaluation filenames differ")
        contrasts[name + "_minus_" + control_name] = {
            "mean_delta": {key: round(estimated["mean"][key] - control["mean"][key], 5) for key in metrics},
            "views_improved": {key: sum(row[key] > 0 for row in deltas) for key in metrics},
            "per_view_delta": deltas}
    report = {"protocol": "benchmarks/navi_third_surface_v1.json", "gpu_report_sha256": sha(gpu_path),
              "manifest_sha256": package["manifest_sha256"], "input_ids": split["input_ids"],
              "heldout_ids": split["heldout_ids"], "reference_hashes": source_hashes,
              "alpha_semantics": "prediction RGB premultiplied; white composite RGB+(1-alpha); reference RGB straight alpha",
              "primary_step": spec["steps"], "diagnostic_step_selected_as_primary": False,
              "results": results, "final_step_contrasts": contrasts, "scope": addendum["scope"],
              "protocol_addendum": addendum, "protocol_addendum_normalized_sha256": protocol_sha(addendum_path)}
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Show all reserved views and all three branches, never only a chosen best view.
    tile, header = 256, 30
    sheet = Image.new("RGB", (tile * 4, header + (tile + header) * 8), "white")
    draw = ImageDraw.Draw(sheet)
    labels = ["Reference", *spec["branches"]]
    for column, label in enumerate(labels):
        draw.text((column * tile + 4, 8), label, fill="black")
    for row_index, frame_id in enumerate(split["heldout_ids"]):
        filename = f"r_{frame_id:03}.png"
        for column in range(4):
            path = references / filename if column == 0 else GPU / spec["branches"][column - 1] / f"step_{spec['steps']:04}" / filename
            image = white_composite(path, column != 0)
            top = header + row_index * (tile + header)
            sheet.paste(image.resize((tile, tile), Image.Resampling.LANCZOS), (column * tile, top))
            draw.text((column * tile + 4, top + tile + 4), f"view {frame_id}", fill="black")
    sheet.save(OUTPUT / "all_heldout_views.png")
    print(json.dumps({"final_means": {name: row[str(spec["steps"])]["mean"] for name, row in results.items()},
                      "contrasts": contrasts}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
