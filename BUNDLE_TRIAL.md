# Matching and depth optimization

The recommended experimental output is **optimized.splat**. It combines camera refinement with edge-aware depth optimization. The separate detail pass made edges less accurate on average, so the single-capture runner skips it. Keep the control for comparison.

The single-capture runner also exports [compact.splat](DETAIL_TRIAL.md) for a smaller, slightly softer alternative.

## What changed

1. Run [LoFTR](https://github.com/zju3dv/LoFTR) through [Kornia](https://github.com/kornia/kornia) on all image pairs, using 448-pixel object crops and four relative rotations. Map matches back to the 512-pixel capture coordinates. Check the outdoor model's SHA-256 before loading weights.
2. Reject background matches and missing or inconsistent depths. Choose a rotation by local 3D displacement consensus. Limit duplicate features in five-pixel cells and reject narrow clusters. These filters are heuristics in the normalized coordinates of this pipeline.
3. Optimize pairwise 3D landmarks and camera pose corrections jointly with a robust reprojection loss, depth observations and pose priors. Intrinsics remain fixed to the [EXIF prior](FOCAL_TRIAL.md). Unmatched cameras stay fixed. Reserve every fifth selected correspondence per pair from the fit. Fall back to the original poses if the solver fails or median bidirectional depth reprojection error does not decrease. These checks use selected input matches, not independent images.
4. Use optimized landmark depths as sparse anchors. Fill nearby missing foreground depths within 12 pixels, then run 60 weighted Jacobi iterations with weaker smoothing across depth or RGB discontinuities. Carve free space, fit the surface and refit colors. The experiment combines filling, anchors and smoothing, so it does not isolate the effect of each.
5. Render the same eight reserved views per object using the original fixed evaluation transforms. Score locally against reference images and masks. No reference pixels or masks enter matching or training.

## Results on a Tesla T4

| Capture | Pairs retained | Fit / validation matches | Median validation error |
| --- | ---: | ---: | ---: |
| Box, 4 photos | 1 of 6 | 82 / 21 | 9.52 → 3.04 px |
| Paperweight, 5 photos | 5 of 10 | 152 / 40 | 10.47 → 0.69 px |

Only box inputs 1 and 4 had enough shared features. Inputs 2 and 3 kept their original poses. The standalone Colab replay also produced 136,132 points for the optimized box. Floating-point solvers can vary slightly across machines.

| Object | Method | Foreground PSNR (dB) ↑ | Silhouette IoU ↑ | SSIM ↑ | Edge error ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Box | Previous depth carving | 15.28 | 0.884 | 0.8898 | 0.02990 |
| Box | Bundle adjustment | 15.81 | 0.882 | 0.8919 | 0.02874 |
| Box | Optimized depth | **15.93** | **0.912** | **0.9042** | **0.02789** |
| Box | Detail refit | 15.80 | 0.912 | 0.9017 | 0.02979 |
| Paperweight | Previous depth carving | 11.65 | 0.820 | 0.9065 | 0.06865 |
| Paperweight | Bundle adjustment | 12.25 | 0.852 | 0.9065 | 0.06794 |
| Paperweight | Optimized depth | **12.26** | **0.855** | **0.9069** | **0.06794** |
| Paperweight | Detail refit | 12.17 | 0.855 | 0.9062 | 0.07070 |

Against the previous depth-carved control, foreground PSNR improved on 15 of 16 views, silhouette overlap on 15, SSIM on 11 and edge error on 14. The box has fewer detached fragments, though the latch still stretches and the handle gap can fill in. Flower lettering and petal edges remain soft. These are two repeatedly studied NAVI development objects shot with the same phone. No general accuracy or dimensional guarantee follows.

[Interactive results](https://hasnatkhan010.github.io/veriview3d/#results) · [All measurements and model hashes](evidence/bundle_trial.json)

## Run on your own capture

Use a fresh Colab GPU session with CUDA PyTorch, NumPy, SciPy, Pillow, scikit-image and Kornia 0.8.2. The example uses the actual 35 mm equivalent EXIF value of the test phone. Substitute the value from your uncropped, same-lens originals. The package includes images, masks and depths. Upload only inputs you are authorized to process on Colab. Run commands separately and check GPU availability before uploading.

```powershell
python scripts/prepare_refinement.py path/to/output results/refine.npz --equivalent-mm 24
colab start -s vv-match --gpu T4
"import subprocess, sys; subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'kornia==0.8.2'])" | Set-Content results/install_matcher.py
colab exec -s vv-match -f results/install_matcher.py --timeout 180
foreach ($file in 'surface_trial.py','focal_trial.py','match_views.py','bundle_trial.py') {
    colab upload -s vv-match "experiments/$file" "/content/$file"
}
colab upload -s vv-match src/veriview3d/bundle.py /content/bundle.py
colab upload -s vv-match results/refine.npz /content/refine.npz
colab exec -s vv-match -f experiments/refine_matched.py --timeout 240
colab download -s vv-match /content/matched_capture/summary.json results/summary.json
colab download -s vv-match /content/matched_capture/control.splat results/control.splat
colab download -s vv-match /content/matched_capture/optimized.splat results/optimized.splat
colab download -s vv-match /content/matched_capture/compact.splat results/compact.splat
colab stop -s vv-match
```

## Repeat the benchmark

Follow [the focal benchmark](FOCAL_TRIAL.md#reproduce-the-comparison) to prepare the two cases, frozen evaluation cameras and depth maps. Use the same GPU setup above, including the four experiment modules and Kornia. Use a new directory for results. Instead of uploading refine.npz, run

```powershell
New-Item -ItemType Directory -Path results/bundle
foreach ($file in 'box.npz','flower.npz','box_views.json','flower_views.json','depths.npz') {
    colab upload -s vv-match "results/focal_trial/$file" "/content/$file"
}
colab exec -s vv-match -f experiments/match_views.py --timeout 240
colab download -s vv-match /content/matches.npz results/bundle/matches.npz
python scripts/solve_bundle_trial.py
colab upload -s vv-match results/bundle/bundle.npz /content/bundle.npz
colab exec -s vv-match -f experiments/bundle_trial.py --timeout 240
colab download -s vv-match /content/matched.zip results/bundle/matched.zip
python -m zipfile -e results/bundle/matched.zip results/bundle

colab stop -s vv-match
python scripts/score_bundle_trial.py
```

The contact sheets show reference, previous control, adjusted cameras, optimized depth and detail refit from left to right.
