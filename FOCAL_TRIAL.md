# Camera calibration and depth carving

## Decision

Keep the new methods optional. These results come from two repeatedly studied NAVI objects photographed on the same phone model. Each row averages eight reserved views. The photos and masks used to score them stayed local. The reserved cameras were aligned once per object using input camera centers and used for evaluation only.

| Case | Method | Foreground PSNR (dB) | Silhouette IoU | SSIM | Edge error ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Box, 4 photos | Baseline | 12.47 | 0.843 | 0.896 | 0.02982 |
| | Estimated | 12.39 | 0.863 | 0.888 | 0.03247 |
| | EXIF | 14.06 | 0.833 | 0.873 | 0.02948 |
| | Carved | 15.28 | 0.884 | 0.890 | 0.02990 |
| | Clean | 13.34 | 0.876 | 0.894 | 0.03045 |
| Paperweight, 5 photos | Baseline | 9.82 | 0.736 | 0.915 | 0.06979 |
| | Estimated | 10.04 | 0.758 | 0.912 | 0.07100 |
| | EXIF | 11.19 | 0.791 | 0.900 | 0.06884 |
| | Carved | 11.65 | 0.820 | 0.906 | 0.06865 |
| | Clean | 11.59 | 0.828 | 0.909 | 0.06802 |

On the Tesla T4, Carved improved foreground PSNR and silhouette IoU over Baseline on all 16 reserved comparisons. SSIM declined in all 16. The box still has floating fragments. Cleanup removes some but breaks the handle. The flower lettering and surface relief remain soft. This is evidence for better color agreement and outline overlap, not uniformly sharper texture or accurate 3D dimensions.

[Per-view metrics, camera errors and model checksums](evidence/focal_trial.json) · [Interactive comparison](https://hasnatkhan010.github.io/veriview3d/#results)

## Why the model loses detail

The estimated horizontal focal length averaged 11% too high on the box and 18% too high on the paperweight. That changes where the same detail projects into different pictures. The original EXIF value of 24 mm equivalent gives 341.33 pixels at a 512-pixel long edge using a 36 mm long-edge convention. This matches the reference focal length for these images. Phones can also use diagonal equivalence or change crops with digital zoom.

After aligning input camera centers, rotations still differ from the reference by 0.55° to 2.61° on the box and 2.32° to 3.09° on the flower. That could contribute to doubled edges. This trial does not isolate pose error. Silhouettes also leave ambiguous regions, including the gap under the handle. [Higher resolution alone](TRAINING_RESOLUTION.md) failed the earlier visual review.

## Controlled changes

1. **Baseline** renders the original 20,000-Gaussian export.
2. **Estimated** uses the [regularized surface](SPARSE_SURFACE.md) with the existing cameras.
3. **EXIF** rebuilds the surface using the focal estimate derived from the original photos. The script verifies the resized pixels against the capture. Poses, RGB, masks and bounds stay fixed.
4. **Carved** also removes voxels in front of predicted surfaces with a margin of 0.025 normalized scene units. The saved VGGT depth maps are divided by the same radius as camera translations. The lowest fifth of foreground depth confidence and a two-pixel mask boundary are excluded.
5. **Clean** applies a seven-voxel grayscale opening and five-voxel closing before extracting the largest connected surface. This targets fragments but can remove thin geometry.

All surface variants sample 224 positions along the longest volume dimension and fit colors with 100 visibility-weighted updates. Point counts vary with surface geometry. Comparing Estimated against EXIF isolates the focal intervention. Comparing Baseline against Carved includes multiple changes. Development results informed the cleanup trial, so this is exploratory.

## What related repositories add

| Implementation | Relevance |
| --- | --- |
| [VGGT](https://github.com/facebookresearch/vggt/blob/main/demo_colmap.py) and [LightGlue](https://github.com/cvg/LightGlue) | Test reliable feature tracks and optional bundle adjustment for the remaining pose error. Reject poorly connected captures before fitting. |
| [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) | Depth distortion and normal consistency losses could replace hard carving. The fixed discs here do not implement its optimizer. |
| [GaussianObject](https://github.com/chensjtu/GaussianObject) | Four-view object baseline with generative repair. Evaluate generated details separately because plausible hidden surfaces can be wrong. |
| [gsplat](https://github.com/nerfstudio-project/gsplat/blob/main/examples/simple_trainer.py) | Adaptive training redistributes capacity during optimization. The earlier fixed split experiment did not implement full adaptive training. |

## Refine an existing capture

Use a verified capture output directory with full-size masks, 512-pixel RGB, report, depth and preview. Use the actual 35 mm equivalent EXIF value shared by all uncropped, same-lens frames. The number 24 below is specific to this example. The package contains image pixels. Upload only authorized inputs. Use a fresh CUDA environment with PyTorch, SciPy, NumPy, Pillow and scikit-image.

```powershell
python scripts/prepare_refinement.py path/to/output results/refine.npz --equivalent-mm 24
colab new -s vv-refine --gpu T4
colab upload -s vv-refine experiments/surface_trial.py /content/surface_trial.py
colab upload -s vv-refine experiments/focal_trial.py /content/focal_trial.py
colab upload -s vv-refine results/refine.npz /content/refine.npz
colab exec -s vv-refine -f experiments/refine_capture.py --timeout 240
colab download -s vv-refine /content/refined/exif.splat results/exif.splat
colab download -s vv-refine /content/refined/carved.splat results/carved.splat
colab download -s vv-refine /content/refined/clean.splat results/clean.splat
colab stop -s vv-refine
```

Open the models in the project viewer. The website previews point centers and colors, which differs from full alpha compositing.

## Reproduce the comparison

Prepare box.npz and flower.npz as in [the previous experiment](SPARSE_SURFACE.md). Restore the NAVI folders and saved captures locally. From the repository root run

```powershell
python scripts/prepare_focal_trial.py
python scripts/pack_depth_prior.py results/navi_third/photo_only_gpu_v1 data/reconstruction_jobs/7b9e08e9a6c349d091b6d77d29c90e80/output
colab new -s vv-bench --gpu T4
colab upload -s vv-bench experiments/surface_trial.py /content/surface_trial.py
foreach ($item in 'box.npz','flower.npz','box_views.json','flower_views.json','depths.npz') {
    colab upload -s vv-bench "results/focal_trial/$item" "/content/$item"
}
colab exec -s vv-bench -f experiments/focal_trial.py --timeout 240
colab download -s vv-bench /content/focal.zip results/focal_trial/trial.zip
python -m zipfile -e results/focal_trial/trial.zip results/focal_trial
colab stop -s vv-bench
python scripts/score_focal_trial.py
```

Local contact sheets show reference, baseline, estimated, EXIF, carved and clean columns. Floating-point accumulation can vary across GPU repeats.
