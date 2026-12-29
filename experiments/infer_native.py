"""Use 756-pixel input photographs for geometry, keeping texture fitting at 512."""

import json
from pathlib import Path

import numpy as np
import torch
from infer_da3 import infer, load_model
from multiview_geometry import normalize

if __name__ == "__main__":
    torch.manual_seed(21)
    model = load_model()
    summary = json.loads(Path("predicted.json").read_text())
    with np.load("native.npz") as rgb:
        for case in ("box", "flower", "rhino"):
            with np.load(case + ".npz") as data:
                result = infer(model, rgb[case], 756)
                views, depth, bounds = normalize(
                    result["views"],
                    data["prior"],
                    result["depth"],
                    result["confidence"],
                    data["masks"],
                )
            key = case + "_original"
            np.savez_compressed(
                key + ".npz", views=views, k=result["k"], depth=depth, bounds=bounds
            )
            summary[key] = {"views": views.tolist(), "focal": result["k"][:, 0, 0].tolist()}
            print(key, summary[key]["focal"], flush=True)
    Path("predicted_native.json").write_text(json.dumps(summary, allow_nan=False))
