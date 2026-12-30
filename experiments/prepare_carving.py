"""Regenerate DA3 depth for the original three training splits on the GPU."""

import json
from pathlib import Path

import numpy as np
import torch
from infer_da3 import infer, load_model
from multiview_geometry import normalize


def prepare():
    torch.manual_seed(21)
    model = load_model()
    for case in ("box", "flower", "rhino"):
        with np.load(case + ".npz") as inputs:
            frames = inputs["rgb"]
            if case == "rhino":
                with np.load("rhino_native.npz") as native:
                    frames = native["rgb"]
            ray = case == "flower"
            result = infer(model, frames, 518 if ray else 756, ray=ray)
            views, depth, bounds = normalize(
                result["views"], inputs["prior"], result["depth"],
                result["confidence"], inputs["masks"],
            )
            original = np.asarray(json.loads(Path(case + ".json").read_text())["views"])
            delta = np.abs(views - original).max()
            print(case, "largest camera matrix difference", delta, flush=True)
            if delta > 0.02:
                raise ValueError("Camera frame differs from the saved split")
            np.savez_compressed(case + "_carving.npz", depth=depth, bounds=bounds, delta=delta)


if __name__ == "__main__":
    prepare()
