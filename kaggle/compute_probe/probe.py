"""Private Kaggle run to record the assigned research compute."""

import json
import platform
from pathlib import Path
import shutil


report = {
    "python": platform.python_version(),
    "platform": platform.platform(),
    "disk_free_gb": round(shutil.disk_usage(".").free / 1024**3, 2),
}
try:
    import torch

    report["torch"] = torch.__version__
    report["cuda_available"] = torch.cuda.is_available()
    report["gpu_count"] = torch.cuda.device_count()
    if torch.cuda.is_available():
        report["gpus"] = [
            {
                "name": torch.cuda.get_device_name(i),
                "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 2),
                "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(i))),
            }
            for i in range(torch.cuda.device_count())
        ]
except ImportError:
    report["torch"] = None
    report["cuda_available"] = False

Path("/kaggle/working/compute_probe.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
