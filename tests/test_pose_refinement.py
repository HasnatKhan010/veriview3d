"""Check pose bounds, exact gauge anchor and useful gradients away from identity."""
import math
import numpy as np
import pytest

def test_bounded_pose_preserves_proper_rotations_anchor_and_limits():
    torch=pytest.importorskip('torch')
    from veriview3d.pose_refinement import bounded_camera_views
    base=torch.eye(4,dtype=torch.float64).repeat(4,1,1);base[:,2,3]=2
    raw=torch.full((4,6),100.,dtype=torch.float64,requires_grad=True)
    views=bounded_camera_views(raw,base)
    assert torch.equal(views[0],base[0])
    delta=views @ torch.linalg.inv(base)
    np.testing.assert_allclose((delta[:,:3,:3] @ delta[:,:3,:3].transpose(1,2)).detach(),np.tile(np.eye(3),(4,1,1)),atol=1e-12)
    np.testing.assert_allclose(torch.linalg.det(delta[:,:3,:3]).detach(),1,atol=1e-12)
    angles=torch.acos(((delta[:,:3,:3].diagonal(dim1=1,dim2=2).sum(1)-1)/2).clamp(-1,1))
    assert angles.max() <= math.radians(3)+1e-12
    assert delta[:,:3,3].abs().max() <= .05+1e-12

def test_identity_camera_corrections_have_finite_nonzero_projection_gradients():
    torch=pytest.importorskip('torch')
    from veriview3d.pose_refinement import bounded_camera_views
    base=torch.eye(4,dtype=torch.float64).repeat(2,1,1);base[:,2,3]=2
    raw=torch.zeros((2,6),dtype=torch.float64,requires_grad=True)
    assert torch.equal(bounded_camera_views(raw,base),base)
    point=torch.tensor([.2,.3,.1,1.],dtype=torch.float64)
    def projection(parameters):
        camera=bounded_camera_views(parameters,base)[1] @ point
        return camera[0]/camera[2]+.7*camera[1]/camera[2]
    projection(raw).backward();assert torch.isfinite(raw.grad).all()
    assert torch.equal(raw.grad[0],torch.zeros(6,dtype=torch.float64))
    assert raw.grad[1].abs().min()>1e-6
    for axis in range(6):
        positive=raw.detach().clone();negative=positive.clone();positive[1,axis]+=.000001;negative[1,axis]-=.000001
        finite=(projection(positive)-projection(negative))/.000002
        assert torch.allclose(finite,raw.grad[1,axis],atol=1e-9,rtol=1e-6)

def test_generated_pose_runner_matches_tested_helper_and_frozen_protocol():
    from pathlib import Path
    import importlib.util
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('bounded_builder',root/'scripts/build_bounded_pose_runner.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.build() == (root/'kaggle/bounded_pose_v1/run.py').read_text(encoding='utf-8')
