import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def trial(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_static_train_viewer as builder

    output = tmp_path / "output"
    ply = output / "assets/model-sh3.ply"
    ply.parent.mkdir(parents=True)
    ply.write_bytes(b"test model")
    monkeypatch.setattr(builder, "EXPECTED_PLY_SHA256", builder.digest(ply))
    monkeypatch.setattr(builder, "FILES", {})
    (output / "standard_gsplat_report.json").write_text('{"state":"completed"}')
    np.savez(output / "cameras_initialization.npz", heldout_indices=[0],
             camtoworlds=[np.eye(4)], points=[[0, 0, 2]], Ks=[np.eye(3)])
    renders = output / "fit/renders"
    renders.mkdir(parents=True)
    Image.new("RGB", (2, 2)).save(renders / "verified_0000.png")
    return builder


def test_static_bundle(trial, tmp_path):
    site = tmp_path / "site"
    manifest = trial.build(tmp_path, tmp_path, site)
    camera = json.loads((site / "camera.json").read_text())
    assert camera["target_distance"] == 2
    assert camera["fov"] == pytest.approx(90)
    assert (site / camera["asset"]).read_bytes() == b"test model"
    assert manifest == json.loads((site / "provenance.json").read_text())
    assert "./camera.json" in (site / "index.html").read_text(encoding="utf8")
    with pytest.raises(FileExistsError):
        trial.build(tmp_path, tmp_path, site)


def test_refuse_unrelated_conversion(trial, tmp_path):
    spz = tmp_path / "wrong.spz"
    spz.write_bytes(b"another model")
    with pytest.raises(ValueError, match="SPZ"):
        trial.build(tmp_path, tmp_path, tmp_path / "site", spz)
    assert not (tmp_path / "site").exists()
