import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest


@pytest.mark.parametrize('count', [4, 5])
def test_input_only_pack(tmp_path, monkeypatch, count):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from pack_surface_trial import pack

    for i in range(1, count + 1):
        Image.new('RGB', (512, 512), 'white').save(tmp_path / f'input_{i}_rgb512.png')
        Image.new('L', (20, 10), 255).save(tmp_path / f'photo_{i}_mask.png')
    model = tmp_path / 'preview.splat'
    model.write_bytes(bytes(32))
    report = {
        'status': 'artifact_produced', 'heldout_photos_masks_cameras_used': False,
        'normalization': {'raw_center': [1, 1, 1], 'raw_radius': 2,
                          'raw_lower': [0, 0, 0], 'raw_upper': [2, 2, 2]},
        'cameras': {'normalized_world_to_camera': [np.eye(4).tolist()] * count,
                    'intrinsics_512': [np.eye(3).tolist()] * count},
        'gaussian_count': 1,
        'output_file_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in tmp_path.iterdir()},
    }
    (tmp_path / 'capture_reconstruction_report.json').write_text(json.dumps(report))
    (tmp_path / 'private.txt').write_text('must stay local')
    target = tmp_path / 'trial.npz'
    pack(tmp_path, target)
    with np.load(target, allow_pickle=False) as data:
        assert set(data.files) == {'rgb', 'masks', 'k', 'views', 'bounds', 'baseline'}
        assert data['views'].shape == (count, 3, 4)
        assert data['masks'][:, 128:384].all()
        assert not data['masks'][:, :128].any()
        np.testing.assert_allclose(data['bounds'][0], -.5)
    model.write_bytes(bytes(64))
    with pytest.raises(ValueError, match='mismatch'):
        pack(tmp_path, target)
