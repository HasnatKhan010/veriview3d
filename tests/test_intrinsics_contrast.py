"""Reject a confounded intrinsic-matrix comparison before GPU training."""
import copy
import importlib.util
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location('intrinsics_package', SCRIPTS / 'package_navi_third_intrinsics.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def fixture():
    return {'annotated_shared_init': {'initialization': 'shared_init.npz', 'views': [1], 'intrinsics': [3]},
            'estimated_shared_init': {'initialization': 'shared_init.npz', 'views': [2], 'intrinsics': [4]},
            'estimated_oracle_intrinsics': {'initialization': 'shared_init.npz', 'views': [2], 'intrinsics': [3]}}


@pytest.mark.parametrize('field,value', [('views', [1]), ('intrinsics', [4]), ('initialization', 'other.npz')])
def test_reject_pose_intrinsics_or_initialization_confound(field, value):
    branches = fixture()
    MODULE.validate_contrast(branches)
    corrupted = copy.deepcopy(branches)
    corrupted['estimated_oracle_intrinsics'][field] = value
    with pytest.raises(ValueError):
        MODULE.validate_contrast(corrupted)
