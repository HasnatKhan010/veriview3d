"""GPU orchestration for the frozen photo-only engineering baseline."""

import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlretrieve
import zipfile

import numpy as np
from PIL import Image

from .capture_input import load_capture, capture_manifest_hash
from .approved_masks import load_approved_masks
from .capture_initialization import capture_letterbox, unproject_capture_depth, normalized_capture_bounds, initialize_capture_hull, capture_training_inputs


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_checkout(repository, commit, temp):
    archive_path = temp / (repository.split('/')[-1] + '.zip')
    urlretrieve(f'https://github.com/{repository}/archive/{commit}.zip', archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(temp)
    root = temp / f'{repository.split("/")[-1]}-{commit}'
    sys.path.insert(0, str(root))
    return file_sha(archive_path)


def export_capture_splat(saved, path):
    import torch
    count = len(saved['means'])
    dtype = np.dtype([('xyz', '<f4', (3,)), ('scale', '<f4', (3,)), ('rgba', 'u1', (4,)), ('rotation', 'u1', (4,))])
    means, quats = saved['means'].numpy(), saved['quats'].numpy()
    scales = saved['log_scales'].exp().numpy()
    opacity = saved['opacity_logits'].sigmoid().numpy()
    colors = saved['color_logits'].sigmoid().numpy()
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    if any(not np.isfinite(x).all() for x in (means, quats, scales, opacity, colors)) or np.any(norms < 1e-8) or np.any(scales <= 0):
        raise ValueError('Invalid Gaussian parameters for export')
    order = np.argsort(np.prod(scales, axis=1) * opacity)[::-1]
    records = np.empty(count, dtype=dtype)
    records['xyz'], records['scale'] = means[order], scales[order]
    records['rgba'] = np.rint(np.clip(np.column_stack((colors, opacity))[order], 0, 1) * 255).astype(np.uint8)
    records['rotation'] = np.clip((quats / norms)[order] * 128 + 128, 0, 255).astype(np.uint8)
    records.tofile(path)
    decoded = np.fromfile(path, dtype=dtype)
    if dtype.itemsize != 32 or len(decoded) != count or not np.array_equal(decoded['xyz'], records['xyz']):
        raise RuntimeError('Gaussian binary round-trip failed')


def run_capture_reconstruction(path, output, spec, approved_masks_path=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report = {'status': 'running', 'stage': 'input', 'quality_status': 'unverified',
              'oracle_masks_or_cameras_used': False, 'heldout_photos_masks_cameras_used': False,
              'protocol': spec, 'stages': {}}
    report_path = output / 'capture_reconstruction_report.json'

    def write_report():
        report['total_seconds'] = round(time.perf_counter() - started, 3)
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    def stage(name):
        report['stage'] = name
        write_report()
        return time.perf_counter()

    def finish(name, beginning):
        torch.cuda.synchronize()
        report['stages'][name] = {'seconds': round(time.perf_counter() - beginning, 3),
                                 'peak_pytorch_allocated_vram_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 3)}
        write_report()

    try:
        manifest, photos = load_capture(path)
        report['input_manifest_sha256'] = capture_manifest_hash(path)
        if spec.get('input_manifest_sha256') and report['input_manifest_sha256'] != spec['input_manifest_sha256']:
            raise ValueError('Capture differs from frozen protocol input manifest')
        report['inputs'] = manifest['photos']
        approved_data = None
        if spec.get('approved_masks_manifest_sha256'):
            if approved_masks_path is None: raise ValueError('Approved mask snapshot required; no fallback')
            approved_data = load_approved_masks(approved_masks_path, manifest, report['input_manifest_sha256'], spec['approved_masks_manifest_sha256'])
        elif approved_masks_path is not None: raise ValueError('Approved masks are not declared in the protocol')
        import torch
        os.environ['MAX_JOBS'] = '1'
        os.environ['TORCH_CUDA_ARCH_LIST'] = '7.5'
        temp = Path('/kaggle/temp/veriview3d_photo_only')
        temp.mkdir(parents=True, exist_ok=True)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU required')
        report.update(gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__)
        torch.manual_seed(spec['seed'])
        np.random.seed(spec['seed'])
        beginning = stage('dependencies')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'hydra-core==1.3.2', 'iopath==0.1.10',
                        'einops', 'safetensors', 'huggingface_hub', 'gsplat==1.3.0'], check=True)
        report['sam2_archive_sha256'] = source_checkout('facebookresearch/sam2', spec['sam2_source_commit'], temp)
        checkpoint = temp / 'sam2.1_hiera_tiny.pt'
        urlretrieve('https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt', checkpoint)
        if file_sha(checkpoint) != spec['sam2_checkpoint_sha256']:
            raise ValueError('SAM2 checkpoint checksum mismatch')
        finish('dependencies', beginning)

        if approved_masks_path is not None:
            approved_manifest, masks = approved_data
            report['approved_masks_manifest_sha256'] = spec['approved_masks_manifest_sha256']
            report['user_approved_masks_used'] = True
            report['foreground'] = []
            for index, mask in enumerate(masks, 1):
                Image.fromarray(mask.astype(np.uint8) * 255).save(output / f'photo_{index}_mask.png')
                report['foreground'].append({'photo': index, 'foreground_fraction': float(mask.mean()), 'source': 'user_approved_mask'})
        else:
            if spec.get('approved_masks_manifest_sha256'):
                raise ValueError('Frozen approved mask package missing; no fallback to fresh segmentation')
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            beginning = stage('foreground')
            torch.cuda.reset_peak_memory_stats()
            predictor = SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml', str(checkpoint),
                                                      device='cuda', apply_postprocessing=False),
                                          max_hole_area=0, max_sprinkle_area=0)
            masks, mask_rows = [], []
            for index, (row, rgb) in enumerate(zip(manifest['photos'], photos), 1):
                with torch.inference_mode():
                    predictor.set_image(rgb)
                    predicted, scores, _ = predictor.predict(box=np.asarray(row['box_xyxy'], dtype=np.float32), multimask_output=False)
                if predicted.shape != (1, row['height'], row['width']) or not np.isfinite(scores).all() or not predicted[0].any():
                    raise ValueError(f'Invalid or empty foreground for photo {index}')
                masks.append(predicted[0].astype(bool))
                Image.fromarray(masks[-1].astype(np.uint8) * 255).save(output / f'photo_{index}_mask.png')
                mask_rows.append({'photo': index, 'model_predicted_iou_score': float(scores[0]), 'foreground_fraction': float(masks[-1].mean())})
            report['foreground'] = mask_rows
            finish('foreground', beginning)
            del predictor
            gc.collect()
            torch.cuda.empty_cache()


        beginning = stage('camera_depth')
        report['vggt_archive_sha256'] = source_checkout('facebookresearch/vggt', spec['vggt_source_commit'], temp)
        from huggingface_hub import hf_hub_download
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        weight_path = hf_hub_download(spec['vggt_model'], 'model.safetensors', revision=spec['vggt_weight_revision'])
        if file_sha(weight_path) != spec['vggt_weight_sha256']:
            raise ValueError('VGGT checkpoint checksum mismatch')
        report['verified_vggt_weight_sha256'] = spec['vggt_weight_sha256']
        boxed = [capture_letterbox(rgb, mask) for rgb, mask in zip(photos, masks)]
        rgb512, masks512 = np.stack([row[0] for row in boxed]), np.stack([row[1] for row in boxed])
        for index, image in enumerate(rgb512, 1):
            Image.fromarray(image).save(output / f'input_{index}_rgb512.png')
        torch.cuda.reset_peak_memory_stats()
        model = VGGT.from_pretrained(spec['vggt_model'], revision=spec['vggt_weight_revision']).eval().cuda()
        tensor = load_and_preprocess_images([str(output / f'input_{index}_rgb512.png') for index in range(1, len(photos) + 1)]).cuda()
        if tuple(tensor.shape[-2:]) != (518, 518):
            raise ValueError('VGGT square preprocessing differs from frozen baseline')
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            predictions = model(tensor)
            extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions['pose_enc'], tensor.shape[-2:])
        views = extrinsic.squeeze(0).float().cpu().numpy()
        intrinsics = intrinsic.squeeze(0).float().cpu().numpy()
        depth = predictions['depth'].squeeze(0).float().cpu().numpy()
        confidence = predictions['depth_conf'].squeeze(0).float().cpu().numpy()
        if not np.isfinite(views).all() or not np.isfinite(intrinsics).all() or np.any(intrinsics[:, (0, 1), (0, 1)] <= 0):
            raise ValueError('Invalid predicted cameras')
        points = unproject_capture_depth(depth, views, intrinsics)
        masks518 = np.stack([np.asarray(Image.fromarray(m.astype(np.uint8)).resize((518, 518), Image.Resampling.NEAREST)) > 0 for m in masks512])
        lower, upper, normalized_views, normalization = normalized_capture_bounds(points, depth, confidence, masks518, views)
        k512 = intrinsics.copy()
        k512[:, :2] *= 512 / 518
        report['normalization'] = normalization
        report['cameras'] = {'raw_world_to_camera': views.tolist(), 'raw_intrinsics_518': intrinsics.tolist(),
                             'normalized_world_to_camera': normalized_views.tolist(), 'intrinsics_512': k512.tolist()}
        np.savez_compressed(output / 'depth_camera.npz', depth=depth, confidence=confidence, views=views, intrinsics=intrinsics)
        finish('camera_depth', beginning)
        del model, predictions, tensor, extrinsic, intrinsic
        gc.collect()
        torch.cuda.empty_cache()

        beginning = stage('initialization')
        xyz, colors, voxels = initialize_capture_hull(lower, upper, normalized_views, k512, masks512, rgb512,
                                                      resolution=spec['grid_resolution'], seed=spec['seed'])
        report['hull_voxels'], report['gaussian_count'] = voxels, len(xyz)
        np.savez_compressed(output / 'initialization.npz', means=xyz, colors=colors)
        finish('initialization', beginning)
        training_resolution = spec.get('training_resolution', 512)
        training_rgb, training_masks, training_k = capture_training_inputs(photos, masks, k512, training_resolution)
        report['training_resolution'] = training_resolution
        report['saved_render_resolution'] = 512
        report['training_intrinsics'] = training_k.tolist()
        report['training_input_sha256'] = [{'rgb': hashlib.sha256(rgb.tobytes()).hexdigest(),
                                           'mask': hashlib.sha256(mask.tobytes()).hexdigest()}
                                          for rgb, mask in zip(training_rgb, training_masks)]
        beginning = stage('gaussian_training')
        torch.cuda.reset_peak_memory_stats()
        from gsplat import rasterization
        parameters = {'means': torch.nn.Parameter(torch.from_numpy(xyz).cuda()),
                      'quats': torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]] * len(xyz), device='cuda')),
                      'log_scales': torch.nn.Parameter(torch.full((len(xyz), 3), math.log(spec['initial_scale']), device='cuda')),
                      'opacity_logits': torch.nn.Parameter(torch.full((len(xyz),), -2., device='cuda')),
                      'color_logits': torch.nn.Parameter(torch.logit(torch.from_numpy(colors).cuda()))}
        rates = {'means': .002, 'quats': .001, 'log_scales': .003, 'opacity_logits': .025, 'color_logits': .02}
        optimizer = torch.optim.Adam([{'params': [v], 'lr': rates[k]} for k, v in parameters.items()])
        viewmats = torch.tensor(normalized_views, dtype=torch.float32, device='cuda')
        ks = torch.tensor(training_k, dtype=torch.float32, device='cuda')
        preview_ks = torch.tensor(k512, dtype=torch.float32, device='cuda')
        alpha_targets = torch.from_numpy(training_masks.astype(np.float32)[..., None]).cuda()
        targets = torch.from_numpy(training_rgb.astype(np.float32) / 255).cuda() * alpha_targets + (1 - alpha_targets)

        def render(index, preview=False):
            return rasterization(means=parameters['means'], quats=parameters['quats'], scales=parameters['log_scales'].exp(),
                                 opacities=parameters['opacity_logits'].sigmoid(), colors=parameters['color_logits'].sigmoid(),
                                 viewmats=viewmats[index:index + 1], Ks=(preview_ks if preview else ks)[index:index + 1],
                                 width=512 if preview else training_resolution, height=512 if preview else training_resolution, packed=True)

        report['loss_history'] = []
        for step in range(1, spec['steps'] + 1):
            index = (step - 1) % len(photos)
            optimizer.zero_grad(set_to_none=True)
            rgb, alpha, _ = render(index)
            loss = torch.nn.functional.l1_loss(rgb[0] + (1 - alpha[0]), targets[index]) + .2 * torch.nn.functional.l1_loss(alpha[0], alpha_targets[index])
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {step}')
            loss.backward()
            optimizer.step()
            if step == 1 or step % 500 == 0:
                report['loss_history'].append({'step': step, 'input_index': index + 1, 'loss': float(loss.detach())})
                print(json.dumps(report['loss_history'][-1]), flush=True)
                write_report()
        saved = {k: v.detach().cpu() for k, v in parameters.items()}
        if any(not torch.isfinite(v).all() for v in saved.values()):
            raise ValueError('Nonfinite final Gaussian parameters')
        torch.save(saved, output / 'checkpoint.pt')
        export_capture_splat(saved, output / 'preview.splat')
        with torch.no_grad():
            for index in range(len(photos)):
                rgb, alpha, _ = render(index, preview=True)
                rgba = torch.cat((rgb[0], alpha[0]), dim=-1).clamp(0, 1).cpu().numpy()
                Image.fromarray(np.rint(rgba * 255).astype(np.uint8)).save(output / f'input_{index + 1}_render.png')
        finish('gaussian_training', beginning)
        report.update(status='artifact_produced', stage='complete', quality_status='unverified')
        report['output_file_sha256'] = {p.relative_to(output).as_posix(): file_sha(p) for p in output.rglob('*') if p.is_file() and p != report_path}
        write_report()
        return report
    except Exception as error:
        report.update(status='failed', error_type=type(error).__name__, error=str(error))
        write_report()
        raise
