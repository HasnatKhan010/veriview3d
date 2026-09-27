"""Established-trainer quality baseline; many photos, NOT a sparse-input result.

Build the self-contained private submission with scripts/prepare_standard_gsplat.py.
It inserts the two audited local helper modules into this source.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import urllib.request

HELPERS = {}  # populated by the submission builder
WORK = Path('/kaggle/working')
COMMIT = '507f26e118afb78ef0224ad5e0d0701f1b973853'
SOURCE_HASHES = {
    'examples/simple_trainer.py': '15df07ddbacd116f0b1c62a0b5d867da9c66c5a4ce94e0d3da428ecde51d59e1',
    'examples/requirements.txt': '25901769c208fe20ef26c9b79baf5d24eea1ceb0b0027e41b84f026b5dd8d999',
    'examples/utils.py': '80ff76b13a0572771f51cbc470aba4285b6919b39067f6da77d7b67d53ee6939',
    'examples/datasets/colmap.py': '8b3f6531afbfe84a5aae58281978371af1f3cbaec464c528932cb89da9ab3c48',
    'examples/datasets/normalize.py': '238ba0815fe53c88abb475824aa0268d886b9d0f64f977283b3ca3fd5eba4c09',
    'examples/datasets/traj.py': '190391ce80c0b82bc6271544f94ac655945f8b7ba6845cda175095c6ce98b3b5',
}
ARCHIVE = 'https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip'
ARCHIVE_BYTES = 682628995


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch_source():
    root = Path('/tmp/veriview-gsplat-source')
    for name, digest in SOURCE_HASHES.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f'https://raw.githubusercontent.com/nerfstudio-project/gsplat/{COMMIT}/{name}', timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Upstream source hash differs: {name}')
        target.write_bytes(data)
    return root / 'examples'


def main():
    started = time.perf_counter()
    os.environ['MAX_JOBS'] = '1'
    os.environ['TORCH_CUDA_ARCH_LIST'] = '7.5'
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    WORK.mkdir(exist_ok=True)
    report = {'state': 'preparing', 'quality_status': 'unverified',
              'classification': 'Many-view established-trainer ceiling diagnostic, NOT a four/five-photo reconstruction',
              'source_commit': COMMIT, 'source_hashes': SOURCE_HASHES,
              'protocol': {'scene': 'Tanks and Temples train, official 3DGS prepared capture',
                           'data_factor': 1, 'max_steps': 30000, 'test_every': 8,
                           'seed': 42, 'sh_degree': 3, 'strategy': 'gsplat DefaultStrategy',
                           'packed': True, 'pose_opt': False, 'app_opt': False,
                           'init_type': 'sfm', 'loss': '0.8 L1 + 0.2 SSIM'},
              'limitations': ['Dataset COLMAP poses/points were prepared with the complete capture, including reserved images. Only reserved RGB supervision is withheld from Gaussian fitting.',
                             'Different scene and input count from current object baseline; cannot claim an improvement of the four/five-photo product.',
                             'The browser .splat preview drops directional SH; native PLY and saved SH renders retain it.',
                             'This is our own new training run, not the external precomputed train.splat demo.']}
    report_path = WORK / 'standard_gsplat_report.json'
    try:
        helpers = {}
        for name, source in HELPERS.items():
            namespace = {'__name__': name}
            exec(compile(source, name, 'exec'), namespace)
            helpers[name] = namespace
        if set(helpers) != {'remote_archive', 'standard_gaussian'}:
            raise ValueError('Build the source before submitting; helper modules absent')
        examples = fetch_source()
        data = Path('/tmp/veriview-train-data')
        report['download'] = helpers['remote_archive']['extract_scene'](ARCHIVE, ARCHIVE_BYTES, data)
        photos = sorted((data / 'images').glob('*.jpg'))
        if len(photos) != 301:
            raise ValueError('Expected the full 301-photo railway capture')
        report['input_files'] = {str(p.relative_to(data)): {'bytes': p.stat().st_size, 'sha256': sha(p)}
                                 for p in sorted(data.rglob('*')) if p.is_file()}
        dependencies = ['gsplat==1.3.0', 'numpy==1.26.4', 'opencv-python==4.11.0.86',
                        'nerfview==0.0.2', 'viser==0.2.7', 'tyro==0.8.14',
                        'torchmetrics[image]==1.6.1', 'scikit-learn==1.5.2',
                        'imageio==2.37.0', 'imageio-ffmpeg==0.6.0',
                        'Pillow==11.2.1', 'tensorboard==2.19.0', 'PyYAML==6.0.2',
                        'git+https://github.com/rmbrualla/pycolmap@cc7ea4b7301720ac29287dbe450952511b32125e']
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *dependencies], check=True)
        import numpy as np
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; do not substitute a CPU run')
        sys.path.insert(0, str(examples))
        from simple_trainer import Config, Runner
        from gsplat.strategy import DefaultStrategy
        cfg = Config(data_dir=str(data), data_factor=1,
                     result_dir=str(WORK / 'fit'), disable_viewer=True,
                     packed=True, max_steps=30000, eval_steps=[7000, 30000],
                     save_steps=[7000, 30000], strategy=DefaultStrategy(verbose=True))
        runner = Runner(local_rank=0, world_rank=0, world_size=1, cfg=cfg)
        names = runner.parser.image_names
        report['train_names'] = [names[i] for i in runner.trainset.indices]
        report['heldout_names'] = [names[i] for i in runner.valset.indices]
        if len(report['train_names']) != 263 or len(report['heldout_names']) != 38:
            raise ValueError('Frozen every-eighth split differs')
        if set(report['train_names']) & set(report['heldout_names']):
            raise ValueError('Training/test supervision overlap')
        np.savez_compressed(WORK / 'cameras_initialization.npz',
            image_names=np.asarray(names), camtoworlds=runner.parser.camtoworlds,
            camera_ids=np.asarray(runner.parser.camera_ids),
            Ks=np.stack([runner.parser.Ks_dict[cid] for cid in runner.parser.camera_ids]),
            points=runner.parser.points, points_rgb=runner.parser.points_rgb,
            normalization=runner.parser.transform,
            train_indices=runner.trainset.indices, heldout_indices=runner.valset.indices)
        report['gpu'] = torch.cuda.get_device_name(0)
        report['torch_version'] = torch.__version__
        report['state'] = 'training'
        report_path.write_text(json.dumps(report, indent=2))
        training_start = time.perf_counter()
        runner.train()
        torch.cuda.synchronize()
        report['training_seconds_including_compile_eval_trajectory'] = time.perf_counter() - training_start
        # Upstream saves before the final optimizer update. Reload that exact
        # checkpoint, then re-render and score it: exports and evidence match.
        checkpoint = WORK / 'fit/ckpts/ckpt_29999_rank0.pt'
        saved = torch.load(checkpoint, map_location=runner.device, weights_only=True)
        for name in runner.splats.keys():
            runner.splats[name].data = saved['splats'][name]
        runner.eval(step=saved['step'], stage='verified')
        runner.render_traj(step=saved['step'])
        arrays = {name: value.detach().cpu().numpy() for name, value in saved['splats'].items()}
        report['export'] = helpers['standard_gaussian']['export_splats'](arrays, WORK / 'assets')
        report['metrics_exact_checkpoint'] = json.loads((WORK / 'fit/stats/verified_step29999.json').read_text())
        report['peak_torch_allocated_vram_gb'] = torch.cuda.max_memory_allocated() / 1024**3
        report['runtime_seconds'] = time.perf_counter() - started
        report['runtime_scope'] = 'Includes public input download, pip setup, CUDA compilation, training, evaluation, trajectory and export; excludes Kaggle queue/startup and local download.'
        report['environment'] = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines()
        report['state'] = 'completed'
        artifact_paths = [checkpoint, WORK / 'cameras_initialization.npz',
                          *sorted((WORK / 'assets').glob('*')),
                          *sorted((WORK / 'fit/renders').glob('verified_*.png')),
                          *sorted((WORK / 'fit/stats').glob('*.json')),
                          *sorted((WORK / 'fit/videos').glob('*'))]
        report['artifacts'] = {str(p.relative_to(WORK)): {'bytes': p.stat().st_size, 'sha256': sha(p)}
                               for p in artifact_paths if p.is_file()}
    except Exception as error:
        report.update(state='failed', error_type=type(error).__name__, error=str(error),
                      traceback=traceback.format_exc(), runtime_seconds=time.perf_counter()-started)
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps({key: report.get(key) for key in ('state', 'error_type', 'runtime_seconds', 'metrics_exact_checkpoint')}), flush=True)


if __name__ == '__main__':
    main()
