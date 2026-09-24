# NAVI rhino camera-centered crop diagnostic

**Declared before the new VGGT GPU run.** The rhino is already a development object; this test may guide engineering but cannot serve as an untouched final benchmark.

## Reason for this diagnostic

The current object-centered 512-pixel crops have annotated principal points at approximately x = 149–405 pixels across the four inputs. VGGT reports principal points near the image center. The estimated-camera Gaussian run is blurrier and structurally displaced than the known-camera run. That association does not prove the crop offset caused the error.

## Frozen comparison

- Keep NAVI scene `schleich_african_black_rhino/multiview-08-pixel_4xl`, input IDs **6, 13, 14, 22**, and reserved held-out IDs **17, 18, 23, 25, 27, 28, 29, 30**.
- Baseline: the completed original-background VGGT inference on 1.5× **object-centered** mask crops, resized to 512 pixels.
- New arm: a 512-pixel square centered on each annotated source-camera principal point, with side length `ceil(1.2 × 2 × maximum masked-pixel distance from the principal point)`, capped at the source image's shorter side. Use the same original background and no held-out images in preprocessing or inference.
- Hold fixed VGGT source commit `a288dd0f14786c93483e45524328726ab7b1b4ce`, `facebook/VGGT-1B`, four images, output filtering rule, camera convention, and four-annotated-input-center Sim(3) diagnostic alignment. The new crop uses **oracle source masks and annotated principal points**; its result cannot be called a calibration-free phone pipeline.
- First compare normalized four-center RMS and mean aligned forward-direction error. These use the same four annotated input cameras and are **in-sample diagnostics**, not held-out pose scores. Then compare the same 128³ fixed-world-grid, four-mask, 5×5-rasterized visual hull on the eight reserved annotated held-out silhouettes. Report all per-view IoUs, not just the mean. The original-background baseline on that fixed grid is **0.60287** mean IoU.
- If the new crop improves the held-out hull IoU and does not introduce a severe visual failure, run one fixed-budget Gaussian fit on the same four photos, masks, and 20,000/3,000-step settings. Compare its eight held-out appearance metrics with the completed object-centered estimated-camera branch (13.804 dB full-frame PSNR, 10.485 dB foreground PSNR, 0.826 SSIM, 0.616 silhouette IoU). Crop and predicted cameras both change, so this is a preprocessing-pipeline comparison, not a pure intrinsic or renderer ablation.

The camera-centered crop can make the rhino smaller in the source frame, especially IDs 6 and 22. That may worsen VGGT despite a centered principal point. Record the foreground fraction, failures and any degraded score. Do not tune the margin or replace images after seeing this result.

Scripts: `scripts/prepare_navi_principal_crop.py` prepares the private four-image dataset; `kaggle/navi_rhino_principal_vggt/run.py` runs the frozen inference. All source photos, derived crops and model outputs remain in ignored local or private Kaggle storage.
