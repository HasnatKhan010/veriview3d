"""Score DA3 models using only local reserved photos."""

import json
from zipfile import ZipFile

from score_detail_trial import ROOT, contrast, measure


def read_runs(folder):
    report = {}
    for filename, expected in [
        ("renders.zip", {"decoder", "rays", "large", "native"}),
        ("support.zip", {"original", "support", "support_rays", "support_large"}),
    ]:
        with ZipFile(folder / filename) as archive:
            run = json.loads(archive.read("fit.json"))
        for key in ("gpu", "torch"):
            if report.setdefault(key, run[key]) != run[key]:
                raise ValueError("Mismatched runtimes")
        for case in ("box", "flower", "rhino"):
            if set(run[case]) != expected:
                raise ValueError(f"Incomplete {case} run in {filename}")
            report.setdefault(case, {}).update(run[case])
    return report


def score(folder):
    report = read_runs(folder)
    split = json.loads((folder / "split.json").read_text())
    report["split"] = split
    report["camera_errors"] = json.loads((folder / "camera_errors.json").read_text())
    for case in ("box", "flower", "rhino"):
        refs = (folder if case == "rhino" else ROOT / "results/focal_trial") / case / "refs"
        metrics = measure(
            folder / case, refs, ids=split[case]["reserved"], methods=list(report[case])
        )
        for name, item in metrics.items():
            item["mean"]["contrast_ratio"] = contrast(folder / case / name, refs, item["per_view"])
            report[case][name]["metrics"] = item
            print(case, name, {k: round(v, 5) for k, v in item["mean"].items()}, flush=True)
    return report


if __name__ == "__main__":
    result = score(ROOT / "results/multiview")
    (ROOT / "evidence/multiview.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
