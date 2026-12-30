"""Freeze the split + edge export, input photos and scoring rig for detail trials."""

import json
from zipfile import ZIP_DEFLATED, ZipFile

from prepare_texture_trial import CASES, ROOT, SOURCE


def prepare():
    output = ROOT / "results/thin"
    output.mkdir(parents=True, exist_ok=True)
    cameras = json.loads((ROOT / "results/joint/trim.json").read_text())
    scoring = json.loads((SOURCE / "evaluation.json").read_text())
    with ZipFile(output / "frozen.zip", "w", compression=ZIP_DEFLATED) as archive:
        for case, (_, mode) in CASES.items():
            archive.write(SOURCE / f"{case}.npz", f"{case}.npz")
            archive.write(ROOT / f"results/carve/{case}_split.splat", f"{case}.splat")
            archive.writestr(case + ".json", json.dumps(cameras[case]["split_edge"]))
            archive.writestr(case + "_views.json", json.dumps(scoring[f"{case}_{mode}"]))


if __name__ == "__main__":
    prepare()
