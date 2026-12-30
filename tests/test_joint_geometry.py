"""CPU gradient and geometry checks for the optional PyTorch workflow."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from experiments.joint_geometry import optimize, soft_mask, transformed_views


def setup_scene():
    cameras = np.tile(np.eye(3, 4, dtype=np.float32), (4, 1, 1))
    cameras[:, 2, 3] = 1.5
    k = np.tile([[380.0, 0.0, 256.0], [0.0, 380.0, 256.0], [0.0, 0.0, 1.0]], (4, 1, 1)).astype(
        np.float32
    )
    x, y = np.meshgrid(np.linspace(-0.15, 0.15, 68), np.linspace(-0.15, 0.15, 68))
    points = np.stack([x, y, x * 0], 2).reshape(-1, 3).astype(np.float32)
    masks = np.zeros((4, 512, 512), bool)
    for idx, dx in enumerate((-3, 4, -2, 5)):
        masks[idx, 216:296, 216 + dx : 296 + dx] = True
    return points, cameras, k, np.zeros((4, 512, 512, 3), "uint8"), masks


def test_camera_increment_is_rigid_and_bounded():
    initial = torch.tensor(setup_scene()[1])
    p = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    updated, angles, trans = transformed_views(initial, p)
    assert torch.allclose(transformed_views(initial, torch.ones_like(p))[0], initial)
    assert angles.norm(dim=1).max() <= 0.055
    assert trans.norm(dim=1).max() <= 0.028
    r = updated[:, :, :3]
    assert torch.allclose(r @ r.transpose(1, 2), torch.eye(3)[None], atol=1e-5)
    assert torch.allclose(torch.linalg.det(r), torch.ones(4), atol=1e-5)


def test_soft_silhouette_has_correct_gradient():
    coords = torch.tensor(
        [[[200.2, 136.2], [122.8, 320.4]]], dtype=torch.float64, requires_grad=True
    )
    area = torch.ones((1, 2), dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda x: soft_mask(x, area, 12), (coords,), fast_mode=True)


def test_joint_moves_both_inputs_and_reduces_error():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        args = setup_scene()
        points, views, diagnostics = optimize(*args, device="cpu", steps=10, warmup=4, photo=0.35)
        assert diagnostics["trace"][1]["outline"] < diagnostics["trace"][0]["outline"]
        assert 0 < diagnostics["max_motion"] <= 0.04
        assert not np.array_equal(args[1], views)
        assert np.isfinite(points).all()
        fixed, _, _ = optimize(*args, mode="camera", device="cpu", steps=2)
        assert np.array_equal(fixed, args[0])
        _, same, _ = optimize(*args, mode="shape", device="cpu", steps=2)
        assert np.array_equal(same, args[1])
    finally:
        torch.set_num_threads(old)


def test_invalid_view_is_rejected():
    args = setup_scene()
    args[-1][2] = False
    with pytest.raises(ValueError, match="foreground"):
        optimize(*args, device="cpu")
