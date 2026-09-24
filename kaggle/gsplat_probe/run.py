"""Test whether gsplat rendering and gradients work on the available T4."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["MAX_JOBS"] = "1"
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"

start = time.perf_counter()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gsplat==1.3.0"], check=True)

import torch  # noqa: E402
from gsplat import rasterization  # noqa: E402

print("gsplat installed; compiling the T4 rasterizer with one job", flush=True)

assert torch.cuda.is_available()
device = "cuda:0"
means = torch.tensor([[0.0, 0.0, 2.0], [0.15, 0.1, 2.2]], device=device, requires_grad=True)
quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2, device=device)
scales = torch.tensor([[0.12, 0.12, 0.12]] * 2, device=device)
opacities = torch.tensor([0.9, 0.9], device=device)
colors = torch.tensor([[1.0, 0.2, 0.1], [0.1, 0.8, 0.2]], device=device, requires_grad=True)
viewmats = torch.eye(4, device=device).unsqueeze(0)
intrinsics = torch.tensor([[[150.0, 0.0, 128.0], [0.0, 150.0, 128.0], [0.0, 0.0, 1.0]]], device=device)
render, alpha, _ = rasterization(
    means=means,
    quats=quats,
    scales=scales,
    opacities=opacities,
    colors=colors,
    viewmats=viewmats,
    Ks=intrinsics,
    width=256,
    height=256,
)
loss = render.mean() + alpha.mean()
loss.backward()
torch.cuda.synchronize(0)
report = {
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "render_shape": list(render.shape),
    "mean_gradient_norm": float(means.grad.norm()),
    "color_gradient_norm": float(colors.grad.norm()),
    "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
    "elapsed_seconds": round(time.perf_counter() - start, 2),
}
Path("/kaggle/working/gsplat_probe.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
