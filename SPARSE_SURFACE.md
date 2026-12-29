# Sparse surface reconstruction on a Colab T4

**Decision — keep the current capture default.** The surface variants made the box outline more accurate on eight reserved views, but none improved both detail and shape. The flower shows doubled petals and blurred lettering. All eight candidate models were downloaded and checked for complete 32-byte records, finite centers, positive scales and nonzero rotations. [Per-view scores, model counts and file hashes](evidence/sparse_surface_t4.json) are recorded separately.

| Method | Box input foreground PSNR | Flower input foreground PSNR | Reserved box foreground PSNR | Reserved box IoU | Reserved box gradient MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 24.56 | 21.51 | **12.47** | 0.843 | **0.0298** |
| Surface | 24.71 | 18.16 | 12.17 | **0.863** | 0.0415 |
| Resampled | **25.38** | 19.53 | 11.77 | 0.840 | 0.0517 |
| Split | 24.16 | 21.08 | 12.40 | 0.840 | 0.0312 |
| Regularized | 22.92 | 17.30 | 12.39 | **0.863** | 0.0325 |

PSNR is in dB. The resampled box fits its input photos better but shows speckling on the reserved views. Regularization reduces the surface model's speckling while retaining the improved outline. The gap below the handle still fills in, and the metal hardware stretches. Only 55% of flower surface points and 57% of box surface points exceeded the direct visibility threshold used for color fitting.

The next trial should check the registration of matching photo features before fitting color. Measure reprojection error on the handle, latches and petals. Refine cameras only where multiple photos support the same feature, then compare with frozen cameras on new objects. These results do not yet isolate camera error from missing depth or occlusion.

## What changed

The four-photo NAVI box and five-photo NAVI flower paperweight use the original 512-pixel captures, silhouettes, camera estimates and coordinate systems. The flower uses the approved-mask job documented in [the resolution comparison](TRAINING_RESOLUTION.md). Each baseline is its exported 20,000-Gaussian model.

| Method | Geometry | Color fitting |
| --- | --- | --- |
| Baseline | Original trained splats | Original colors |
| Surface | Intersect signed silhouette distances, smooth the largest component and place thin discs on its surface | Fit colors using front-to-back visibility |
| Resampled | Lift visible pixels to the original model's opacity-weighted depth | Refit small isotropic splats |
| Split | Replace each large, visible Gaussian with eight smaller children | Refit with a penalty for departing from the parent color |
| Regularized | Same geometry as Surface | Share color across 12 nearby points, with stronger smoothing at weakly observed points |

The GPU uses fixed geometry and opacity during 100 projected color updates. Only training photos supply colors. The surface methods initialize unsupported points from the nearest supported point. This can fill holes with incorrect colors. A silhouette intersection also cannot recover hidden concavities. A smoother contour does not prove the shape is correct.

## Evaluation

All methods, including the original export, use the same PyTorch projection and alpha compositor. This differs from the earlier gsplat checkpoint renderer. The experiment decodes quantized rotations and colors from the exported format. Scores should only be compared within this run.

Eight reserved box cameras use the [existing alignment](PHOTO_ONLY_RESERVED.md). The GPU receives the reserved camera matrices for rendering only. Reference images and masks stay local. These views have informed earlier development decisions, including the decision to try regularization. They are not a blind test. No independent phone validation or held-out flower result is claimed.

Foreground PSNR measures RGB agreement over reference foreground pixels. IoU measures silhouette overlap at 50% opacity. Gradient MAE compares horizontal and vertical RGB differences inside the reference foreground after a two-pixel erosion. Lower is better. This penalizes missing edges and spurious detail but remains sensitive to pose errors.

## Reproduce with the saved development artifacts

Use the project environment plus a Colab runtime with CUDA PyTorch, NumPy, SciPy, Pillow and scikit-image. This run used a Tesla T4, PyTorch 2.14.1+cu130 and scikit-image 0.25.2. The input packages contain RGB pixels, masks, cameras, bounds and model bytes. Only upload data you are allowed to process on Colab. Captures, trained models and private results are excluded from Git.

From the repository root in PowerShell, after restoring both capture outputs, the reserved camera manifest and local reference directory, run

```powershell
python scripts/pack_surface_trial.py results/navi_third/photo_only_gpu_v1 results/box.npz
python scripts/pack_surface_trial.py data/reconstruction_jobs/7b9e08e9a6c349d091b6d77d29c90e80/output results/flower.npz
python -c "import json; json.dump(json.load(open('data/photo_only_reserved_upload/manifest.json'))['render_cameras'],open('results/box_views.json','w'))"
colab new -s veriview-surface --gpu T4
colab upload -s veriview-surface results/box.npz /content/box.npz
colab upload -s veriview-surface results/flower.npz /content/flower.npz
colab upload -s veriview-surface results/box_views.json /content/box_views.json
colab exec -s veriview-surface -f experiments/surface_trial.py --timeout 240
colab download -s veriview-surface /content/surface_results.zip results/surface_trial.zip
python -m zipfile -e results/surface_trial.zip results/surface_trial
python scripts/score_surface_trial.py results/surface_trial
colab stop -s veriview-surface
```

The contact sheets show the reference, baseline, surface, resampled, split and regularized outputs from left to right. The eight reserved rows are in ascending frame order. GPU accumulation may differ slightly between runs.
