"""Make all-eight-view reference/annotated/VGGT contact sheets per scene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "benchmarks" / "synthetic_appearance_transfer_v1.json"
DEFAULT_GPU = ROOT / "results" / "synthetic_appearance_transfer" / "gpu_v1"


def white_composite(path: Path, *, premultiplied: bool) -> Image.Image:
    with Image.open(path) as source:
        rgba = np.asarray(source.convert("RGBA"), dtype=np.float32)
    alpha = rgba[:, :, 3:4] / 255.0
    rgb = rgba[:, :, :3]
    white = rgb + 255.0 * (1.0 - alpha) if premultiplied else rgb * alpha + 255.0 * (1.0 - alpha)
    return Image.fromarray(np.clip(np.rint(white), 0, 255).astype(np.uint8), mode="RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-dir", type=Path, default=DEFAULT_GPU)
    args = parser.parse_args()
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    run = json.loads((args.gpu_dir / "appearance_transfer_report.json").read_text(encoding="utf-8"))
    evaluation = json.loads((args.gpu_dir / "evaluation.json").read_text(encoding="utf-8"))
    if run["spec"] != spec or run["overall_status"] != "ok" or run["heldout_images_mounted"]:
        raise ValueError("GPU run differs from frozen protocol")
    tile = 256
    margin = 8
    label = 24
    font = ImageFont.load_default()
    variants = spec["variants"]
    for scene in spec["scenes"]:
        sheet = Image.new("RGB", (3 * tile + 4 * margin, len(spec["heldout_ids"]) * (tile + label + margin) + label + margin), "#f2f2f2")
        draw = ImageDraw.Draw(sheet)
        for column, title in enumerate(("Reserved reference", "Annotated input cameras", "VGGT input cameras")):
            draw.text((margin + column * (tile + margin), 5), title, fill="#111111", font=font)
        for row, frame_id in enumerate(spec["heldout_ids"]):
            ref = ROOT / "data" / "nerf_synthetic_policy" / scene / "train" / f"r_{frame_id}.png"
            files = [ref] + [args.gpu_dir / "renders" / f"{scene}_{variant}_r_{frame_id:03}.png" for variant in variants]
            base_y = label + margin + row * (tile + label + margin)
            for column, path in enumerate(files):
                image = white_composite(path, premultiplied=column > 0)
                sheet.paste(image.resize((tile, tile), Image.Resampling.LANCZOS),
                            (margin + column * (tile + margin), base_y))
                suffix = f"  PSNR {evaluation['scenes'][scene][variants[column-1]]['per_view'][row]['psnr_db']:.2f} dB" if column else ""
                draw.text((margin + column * (tile + margin), base_y + tile + 3),
                          f"view {frame_id:03}{suffix}", fill="#111111", font=font)
        destination = args.gpu_dir / f"{scene}_all_heldout_contact_sheet.png"
        sheet.save(destination)
        print(destination)


if __name__ == "__main__":
    main()
