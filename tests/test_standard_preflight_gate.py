import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('preparation', Path(__file__).parents[1] / 'scripts/prepare_standard_gsplat.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path):
    source = 'PREFLIGHT_ONLY = True\n# compatible tested source\n'
    (tmp_path/'kernel').mkdir()
    (tmp_path/'output').mkdir()
    (tmp_path/'kernel/run.py').write_text(source)
    record = {'requested_ref': 'hasnatkhan010/veriview3d-standard-train-preflight-v3',
              'kernel_ref': 'hasnatkhan010/veriview3d-standard-train-preflight-v3',
              'mode': 'preflight', 'state': 'complete', 'remote_source_private_compute_verified': True,
              'output_downloaded': True, 'runner_normalized_text_sha256': hashlib.sha256(source.encode()).hexdigest()}
    (tmp_path/'submission.json').write_text(json.dumps(record))
    report = {'state': 'preflight_passed', 'training_started': False, 'cuda_training_verified': False,
              'image_count': 301, 'sfm_point_count': 182686,
              'train_names': [f'train{i}' for i in range(263)],
              'heldout_names': [f'val{i}' for i in range(38)]}
    (tmp_path/'output/standard_gsplat_report.json').write_text(json.dumps(report))
    return source.replace('True', 'False'), record, report


def test_accepts_identical_tested_source_and_rejects_changed_gpu_source(tmp_path):
    source, _, _ = fixture(tmp_path)
    gate = module.check_preflight(tmp_path, source)
    assert gate['kernel_ref'].endswith('preflight-v3')
    with pytest.raises(ValueError, match='source differs'):
        module.check_preflight(tmp_path, source+'# untested change\n')


def test_rejects_failed_preflight_and_supervision_overlap(tmp_path):
    source, record, report = fixture(tmp_path)
    record['state'] = 'error'
    (tmp_path/'submission.json').write_text(json.dumps(record))
    with pytest.raises(ValueError, match='verified completed'):
        module.check_preflight(tmp_path, source)
    record['state'] = 'complete'
    (tmp_path/'submission.json').write_text(json.dumps(record))
    report['heldout_names'][0] = report['train_names'][0]
    (tmp_path/'output/standard_gsplat_report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError, match='did not pass'):
        module.check_preflight(tmp_path, source)


def test_refuses_gpu_preparation_before_writing_without_preflight(tmp_path):
    target = tmp_path/'kernel'
    with pytest.raises(ValueError, match='requires a completed'):
        module.prepare(target)
    assert not target.exists()
    assert not (tmp_path/'submission.json').exists()
