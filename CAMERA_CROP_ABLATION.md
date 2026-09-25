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

## Result, 24 September 2026

The private T4 job `hasnatkhan010/veriview3d-navi-rhino-principal-camera-trial` version 1 completed. The derived four-image dataset is private. The four-center in-sample Sim(3) RMS **worsened** from 0.05247 to **0.06968**. Mean aligned camera-forward error improved from **7.197°** to **2.750°**, so orientation and center diagnostics point in different directions. Foreground-filtered point count fell from 5,721 to 4,406.

The predeclared 128³ fixed-grid, 5×5-rasterized, eight-view hull comparison gave **0.55115** mean silhouette IoU for the principal crop versus **0.60287** for the object-centered crop. The new crop lost about 0.052 IoU, so it did not pass the condition for a Gaussian follow-up. It is a useful negative preprocessing result, not evidence that principal-point centering is generally harmful. The rhino became especially small in input frames 6 and 22 (8.6% and 10.2% foreground area), which may offset any camera-model benefit; that explanation remains a hypothesis. No margin or image was changed after seeing the result.

**Later metric correction:** The Gaussian appearance baseline quoted in the frozen comparison above used a straight-alpha evaluator on gsplat's premultiplied RGB output. Re-scoring the same PNGs correctly gives 13.827 dB full-frame PSNR, 10.298 dB foreground PSNR, 0.828 SSIM and 0.616 silhouette IoU at 3,000 steps. The crop trial stopped at its silhouette gate, so this correction does not alter its decision.
