"""Install only the DA3 inference dependencies in an isolated Colab runtime."""

import hashlib
import subprocess
import sys
from pathlib import Path

import requests

SOURCE = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
REVISION = "0e109ae307c5982f319a67cf6f9f99ccdc0ec97c"
DIGEST = "739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64"


def verify(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("DA3 checkpoint hash mismatch")


if __name__ == "__main__":
    import torch

    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "omegaconf",
            "addict",
            "safetensors",
            "einops",
        ],
        check=True,
    )
    if not Path("da3/.git").is_dir():
        subprocess.run(
            [
                "git",
                "clone",
                "--no-checkout",
                "--filter=blob:none",
                "https://github.com/ByteDance-Seed/Depth-Anything-3.git",
                "da3",
            ],
            check=True,
        )
    subprocess.run(["git", "-C", "da3", "checkout", "--detach", SOURCE], check=True)
    target = Path("da3.safetensors")
    if not target.exists():
        url = f"https://huggingface.co/depth-anything/DA3-LARGE-1.1/resolve/{REVISION}/model.safetensors"
        part = target.with_suffix(".part")
        with requests.get(url, stream=True, timeout=120) as response, part.open("wb") as stream:
            response.raise_for_status()
            for i, chunk in enumerate(response.iter_content(4 * 1024**2)):
                stream.write(chunk)
                if i % 64 == 0:
                    print(i * 4, "MiB", flush=True)
        verify(part)
        part.rename(target)
    verify(target)
    print("Verified DA3-Large 1.1", flush=True)
