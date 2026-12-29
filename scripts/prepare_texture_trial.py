"""Pack frozen recovery surfaces and input observations. No reserved images."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/multiview"
TARGET = ROOT / "results/texture"
CASES = {
    "box": ("support_large", "large"),
    "flower": ("support_rays", "rays"),
    "rhino": ("support", "original"),
}


def prepare():
    TARGET.mkdir(exist_ok=True, parents=True)
    predicted = json.loads((SOURCE / "predicted.json").read_text())
    evaluation = json.loads((SOURCE / "evaluation.json").read_text())
    with ZipFile(TARGET / "captures.zip", "w", compression=ZIP_DEFLATED) as archive:
        for case, (variant, mode) in CASES.items():
            key = f"{case}_{mode}"
            archive.write(SOURCE / f"{case}.npz", f"{case}.npz")
            archive.write(SOURCE / f"{case}_{variant}.splat", f"{case}.splat")
            archive.writestr(case + ".json", json.dumps(predicted[key]))
            archive.writestr(case + "_views.json", json.dumps(evaluation[key]))


if __name__ == "__main__":
    prepare()
