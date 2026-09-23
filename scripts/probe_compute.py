"""Print portable runtime and GPU facts without exposing credentials."""

import json
import platform
import shutil
import subprocess
import sys


def main() -> None:
    result: dict = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "disk_free_gb": round(shutil.disk_usage(".").free / 1024**3, 2),
    }
    try:
        import torch

        result["torch"] = torch.__version__
        result["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            result["gpus"] = [
                {
                    "name": torch.cuda.get_device_name(i),
                    "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 2),
                    "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(i))),
                }
                for i in range(torch.cuda.device_count())
            ]
    except ImportError:
        result["torch"] = None
        result["cuda_available"] = False

    if "gpus" not in result and shutil.which("nvidia-smi"):
        try:
            probe = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            result["nvidia_smi"] = probe.stdout.strip().splitlines()
        except (OSError, subprocess.SubprocessError):
            result["nvidia_smi"] = "unavailable"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
