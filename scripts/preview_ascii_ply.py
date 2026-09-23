"""Create three review views of an ASCII point-cloud PLY."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(encoding="ascii") as handle:
        header = []
        for line in handle:
            header.append(line.strip())
            if line.strip() == "end_header":
                break
        if "format ascii 1.0" not in header:
            raise ValueError("This previewer accepts ASCII PLY only")
        vertex_line = next((line for line in header if line.startswith("element vertex ")), None)
        if vertex_line is None:
            raise ValueError("PLY has no vertices")
        count = int(vertex_line.split()[-1])
        values = np.loadtxt(handle, max_rows=count, ndmin=2)
    if values.shape[1] < 6:
        raise ValueError("Expected x y z red green blue columns")
    return values[:, :3], values[:, 3:6] / 255.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ply", type=Path)
    parser.add_argument("png", type=Path)
    args = parser.parse_args()
    points, colors = load_points(args.ply)

    lo = np.percentile(points, 1, axis=0)
    hi = np.percentile(points, 99, axis=0)
    center = (lo + hi) / 2
    radius = max((hi - lo).max() / 2, 1e-6)
    fig = plt.figure(figsize=(12, 4), constrained_layout=True)
    for index, angle in enumerate((20, 110, 200), start=1):
        axis = fig.add_subplot(1, 3, index, projection="3d")
        axis.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=0.5, depthshade=False)
        axis.set_xlim(center[0] - radius, center[0] + radius)
        axis.set_ylim(center[1] - radius, center[1] + radius)
        axis.set_zlim(center[2] - radius, center[2] + radius)
        axis.view_init(elev=18, azim=angle)
        axis.set_title(f"View {index}")
        axis.set_axis_off()
    fig.suptitle(f"Four-view VGGT point cloud · {len(points):,} points")
    args.png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.png, dpi=150)


if __name__ == "__main__":
    main()
