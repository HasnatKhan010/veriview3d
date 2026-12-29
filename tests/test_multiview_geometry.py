import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from experiments.multiview_geometry import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pack_da3 import pack
from score_multiview import read_runs


def fixture(n=4):
    views = np.tile(np.eye(3, 4), (n, 1, 1))
    views[:, 0, 3] = np.linspace(-0.12, 0.12, n)
    k = np.tile([[500.0, 0, 256], [0, 500.0, 256], [0, 0, 1]], (n, 1, 1))
    z = np.full((n, 512, 512), 2.0)
    masks = np.zeros_like(z, dtype=bool)
    masks[:, 200:310, 200:310] = True
    return views, k, z, np.ones_like(z), masks


@pytest.mark.parametrize("count", [4, 5])
def test_centered_depth_preserves_projection(count):
    views, k, z, c, m = fixture(count)
    c[:, 218:230] = 0
    z[:, 251, 251] = np.nan
    cameras, depth, bounds = normalize(views, k, z, c, m)
    assert np.allclose(bounds[0], -bounds[1])
    assert np.all(depth[:, 225] == 0) and np.all(depth[:, 251, 251] == 0)
    assert np.all(depth[:, 200] == 0)  # mask erosion
    xyz = np.linalg.solve(k[0], [256.0, 256.0, 1.0]) * depth[0, 256, 256] - cameras[0, :, 3]
    uvz = k[-1] @ (cameras[-1] @ np.append(xyz, 1))
    assert np.allclose(uvz[:2] / uvz[2], [316, 256])


def test_reject_invalid_geometry():
    with pytest.raises(ValueError):
        normalize(*fixture(3))
    v, k, d, c, m = fixture()
    with pytest.raises(ValueError, match="Unaligned"):
        normalize(v, k, d, c[:, :-1], m)
    with pytest.raises(ValueError, match="Insufficient"):
        normalize(v, k, d, c, ~np.ones_like(m))
    k[0, 0, 0] = 0
    with pytest.raises(ValueError, match="calibration"):
        normalize(v, k, d, c, m)


def test_pack_captures_only_expected_arrays(tmp_path):
    for name in ["images", "masks"]:
        (tmp_path / name).mkdir()
    mask = Image.new("L", (64, 48))
    mask.paste(255, (8, 8, 40, 40))
    for idx in range(4):
        Image.new("RGB", mask.size).save(tmp_path / "images" / f"{idx}.png")
        mask.save(tmp_path / "masks" / f"{idx}.png")
    target = tmp_path / "test.npz"
    with pytest.raises(ValueError, match="EXIF"):
        pack(tmp_path, target)
    pack(tmp_path, target, 27)
    with np.load(target) as inputs:
        assert set(inputs.files) == {"rgb", "masks", "prior", "original"}
        assert inputs["original"].shape == (4, 756, 756, 3)
        assert inputs["masks"].dtype == bool and not inputs["masks"][:, :64].any()
        assert np.allclose(inputs["prior"][:, 0, 0], 384)
    Image.new("L", mask.size).save(tmp_path / "masks/3.png")
    with pytest.raises(ValueError, match="binary"):
        pack(tmp_path, target, 27)


def test_partial_benchmark_rejected(tmp_path):
    from zipfile import ZipFile

    with ZipFile(tmp_path / "renders.zip", "w") as archive:
        archive.writestr("fit.json", '{"gpu":"T4","torch":"test","box":{}}')
    with pytest.raises(ValueError, match="Incomplete"):
        read_runs(tmp_path)


def test_published_results_match_reserved_views():
    path = Path(__file__).resolve().parents[1] / "evidence/multiview.json"
    report = json.loads(path.read_text())
    for case in ("box", "flower", "rhino"):
        split = report["split"][case]
        reserved = split["reserved"]
        assert len(set(reserved)) == 8 and set(reserved).isdisjoint(split["inputs"])
        assert len(report[case]) == 8
        for run in report[case].values():
            metrics = run["metrics"]
            rows = metrics["per_view"]
            assert len(rows) == 8
            assert {row["image"] for row in rows} == {f"r_{i:03}.png" for i in reserved}
            for key, mean in metrics["mean"].items():
                assert np.mean([row[key] for row in rows]) == pytest.approx(mean, abs=1e-5)
