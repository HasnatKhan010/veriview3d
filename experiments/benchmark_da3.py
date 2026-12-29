"""Apply camera matrices for scoring only after input-only fitting."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from da3_surface import reconstruct
from focal_trial import render


def benchmark(extended=False):
    poses = json.loads(Path("evaluation.json").read_text())
    info = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    with ZipFile(
        "support.zip" if extended else "renders.zip", "w", compression=ZIP_DEFLATED
    ) as archive:
        for case in ("box", "flower", "rhino"):
            info[case] = {}
            variants = [
                ("decoder", "decoder", 0.0),
                ("rays", "rays", 0.0),
                ("large", "large", 0.0),
                ("native", "decoder", 0.0),
            ]
            if extended:
                variants = [
                    ("original", "original", 0.0),
                    ("support", "original", 12.0),
                    ("support_rays", "rays", 12.0),
                    ("support_large", "large", 12.0),
                ]
            for mode, source, tolerance in variants:
                key = case + "_" + source
                if len(poses[key]) != 8:
                    raise ValueError("Expected eight reserved cameras for " + key)
                with np.load(case + ".npz") as inputs, np.load(key + ".npz") as prediction:
                    records, support = reconstruct(
                        inputs, prediction, use_exif=mode != "native", tolerance=tolerance
                    )
                info[case][mode] = {"points": len(records), "supported": support}
                print(case, mode, len(records), support, flush=True)
                records.tofile(case + "_" + mode + ".splat")
                Path(case + "_views.json").write_text(json.dumps(poses[key]))
                render(records, case, mode, archive)
        archive.writestr("fit.json", json.dumps(info))


if __name__ == "__main__":
    import sys

    benchmark(extended="--extended" in sys.argv)
