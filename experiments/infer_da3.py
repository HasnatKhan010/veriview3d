"""Infer multiview geometry without passing camera annotations to DA3."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from multiview_geometry import normalize
from safetensors.torch import load_file
from setup_da3 import verify


def load_model():
    sys.path.insert(0, str(Path("da3/src").resolve()))
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY

    verify(Path("da3.safetensors"))
    model = create_object(load_config(MODEL_REGISTRY["da3-large"]))
    state = load_file("da3.safetensors")
    weights = {k.removeprefix("model."): v for k, v in state.items()}
    # Safetensors stores shared LayerNorm parameters once. Restore only proven aliases.
    expected = model.state_dict()
    shared = {t.data_ptr(): key for key, t in expected.items() if key in weights}
    for key, tensor in expected.items():
        if key not in weights and tensor.data_ptr() in shared:
            weights[key] = weights[shared[tensor.data_ptr()]]
    model.load_state_dict(weights, strict=True)
    return model.eval().cuda()


@torch.inference_mode()
def infer(model, rgb, size, ray=False):
    if size % 14 or len(rgb) not in (4, 5):
        raise ValueError("Expected four or five inputs and a multiple-of-14 size")
    inputs = np.stack([cv2.resize(im, (size, size), interpolation=cv2.INTER_CUBIC) for im in rgb])
    x = torch.as_tensor(inputs, device="cuda") / 255.0
    x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor([0.229, 0.224, 0.225])
    with torch.autocast("cuda", dtype=torch.float16):
        result = model(x.permute(0, 3, 1, 2)[None], use_ray_pose=ray)

    def array(key):
        value = result[key][0].float().cpu().numpy()
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite DA3 output " + key)
        return value

    k = array("intrinsics")
    k[:, :2] *= 512 / size
    views = array("extrinsics")[:, :3, :]

    def resized(key):
        return np.stack([cv2.resize(d.squeeze(), (512, 512)) for d in array(key)])

    return {"views": views, "k": k, "depth": resized("depth"), "confidence": resized("depth_conf")}


def predict():
    torch.manual_seed(21)
    model = load_model()
    print(torch.cuda.get_device_name(), flush=True)
    summary = {}
    for name, size, ray in [("decoder", 518, False), ("rays", 518, True), ("large", 756, False)]:
        for case in ("box", "flower", "rhino"):
            with np.load(case + ".npz") as inputs:
                data = infer(model, inputs["rgb"], size, ray)
                views, z, bounds = normalize(
                    data["views"],
                    inputs["prior"],
                    data["depth"],
                    data["confidence"],
                    inputs["masks"],
                )
            key = case + "_" + name
            np.savez_compressed(key + ".npz", views=views, depth=z, bounds=bounds, k=data["k"])
            summary[key] = {"views": views.tolist(), "focal": data["k"][:, 0, 0].tolist()}
            Path("predicted.json").write_text(json.dumps(summary, allow_nan=False))
            print(key, data["k"][:, 0, 0], flush=True)


if __name__ == "__main__":
    predict()
