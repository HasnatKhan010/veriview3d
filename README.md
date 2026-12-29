# VeriView3D

[Open the interactive 3D studio](https://hasnatkhan010.github.io/veriview3d/) · [Compare reconstruction results](https://hasnatkhan010.github.io/veriview3d/#results)

VeriView3D is an open-source toolkit for reconstructing a stationary object from four or five photos. Check your shots, mark the object, correct foreground masks and inspect the resulting 3D preview in a browser.

**Experimental status.** The capture and viewing workflow works. Sparse reconstructions still lose fine detail and can stretch or warp when rotated. The railway example below uses 301 photos. [See the four- and five-photo results](./PRODUCT_COMPLETION.md).

[Four- and five-photo T4 experiments](./SPARSE_SURFACE.md) compare four ways to reduce blur and stretching. Surface reconstruction improved the box outline in eight reserved views. Fine detail and the gap under the handle remain unreliable.

[Camera calibration and depth carving](./FOCAL_TRIAL.md) improved foreground color agreement and silhouette overlap across 16 reserved views of two objects. Structural similarity fell, and some thin parts still break. The [optional Colab refinement](./FOCAL_TRIAL.md#refine-an-existing-capture) exports separate models for comparison.

## Run locally

From the repository root with Python 3.11 or newer and an active virtual environment, run

```sh
python -m pip install -e ".[test,research]"
python scripts/run_local_app.py
```

Open [the local app](http://127.0.0.1:8000/). The [reconstruction workflow](./CAPTURE_JOB_WORKFLOW.md) requires separate GPU setup. The repository excludes private photos and trained checkpoints.

## Contributing

Run `python -m pytest -q` before submitting changes. For reconstruction experiments, include the input split, settings, held-out scores and examples of failure cases. Keep credentials and private captures out of commits.

Original code is licensed under [Apache 2.0](./LICENSE). Models, datasets, renderer dependencies and example media retain their [separate terms](./THIRD_PARTY.md). See the [design](./DESIGN.md) and [research goals](./RESEARCH.md).

## Railway reconstruction

![Our actual trained railway model rendered along the saved camera path](./docs/assets/standard-gsplat/trained-train.gif)

The animation follows a saved camera path. To rotate the model yourself, see [interactive viewing](#interactive-viewing). [Training evidence and limitations](./STANDARD_GSPLAT_BASELINE.md).

| Verified result | Value |
| --- | --- |
| Engine | gsplat 1.3.0; adaptive Gaussians; degree-three directional colour |
| Inputs | 301 public railway photos; 263 RGB fitting / 38 reserved RGB views |
| Independent PNG PSNR | **21.75 dB** across all 38 reserved comparisons |
| Saved-checkpoint float metrics | PSNR 21.73 dB · SSIM 0.809 · LPIPS 0.167 |
| Model / compute | **1,099,537 Gaussians** · 30,000 steps · one Tesla T4 |
| Runner duration | **71.92 minutes**, including setup/download/training/evaluation/export; queue and local download excluded |

This is **our own training run**. The complete capture supplies COLMAP cameras, initial geometry and point colours, including information from reserved images. It is therefore a **many-view provided-SfM appearance benchmark**, not a strict unseen-image test or a reconstruction from four/five photos.

Train paint, lettering and much of the body structure are recognizable. Background vegetation, thin parts and ground remain blurred or stretched; free orbit can expose severe floaters and missing structure outside capture coverage. **This is not an accurate recovered mesh or a finished universal reconstruction engine.** All 38 pairs were inspected, including the poorest view (13.61 dB).

[Highest/lowest PSNR comparisons](./docs/assets/standard-gsplat/best-worst.png) · [Actual free-orbit limitations](./docs/assets/standard-gsplat/native-off-capture.png) · [Independent validation](./evidence/standard_gsplat_validation_2026-09-27.json) · [Visual review and runtime](./evidence/standard_gsplat_completed_2026-09-27.json) · [Animation provenance](./docs/assets/standard-gsplat/provenance.json)

## Object reconstruction examples

These previews come from saved experiments and the actual model viewer. Animations play in this README; interactive mouse-controlled rotation is available in the **local demo links below**. Lead with our trained railway scene above as the many-view result, then use the rhino mesh and Lego vehicle to explain the smaller-input experiments.

| Rhino: sharp shape preview | Lego vehicle: multi-angle appearance |
| --- | --- |
| ![Actual rotating four-image rhino mesh](./docs/assets/supervisor-showcase/rhino-mesh-rotation.gif) | ![Eight saved views of the reconstructed Lego vehicle](./docs/assets/supervisor-showcase/lego-views.gif) |
| **Four images → generative mesh.** Actual viewer rotation of the saved Hunyuan3D-2mv output. 376,028 vertices; untextured, 9 components and not watertight. Sharp appearance does not establish accurate geometry. | **Four images → 20,000 Gaussians.** All eight reserved camera renders from the earlier Lego trial. Known dataset cameras and masks were supplied; fine detail remains soft. This is a discrete view loop, not a smooth orbit recording. |

### Real-photo Gaussian appearance

![Eight saved views of the four-photo rhino Gaussian density trial](./docs/assets/supervisor-showcase/rhino-gaussian-views.gif)

The rhino density experiment exported **28,069 Gaussians** from four images using known dataset cameras and masks. The animation includes **all eight reserved views**. It shows photo-derived appearance, with remaining wisps/spikes and blur. It is an appearance asset, not a printable mesh or a successful reconstruction from arbitrary phone photos.

| Result | Evidence you can defend |
| --- | --- |
| Rhino mesh | Tesla T4 inference 326.07 s; surface F-score **0.274 at 1% / 0.462 at 2%** of scan diagonal under the recorded oracle-assisted alignment. [Mesh experiment](./MESH_BASELINE.md) · [Scan check](./NAVI_SCAN_GEOMETRY.md) |
| Lego Gaussian | Eight reserved views: **18.642 dB PSNR / 0.926 silhouette IoU**. Synthetic cameras/masks and initialization were supplied. [Experiment record](./EXPERIMENT_LOG.md#23-september-2026--gaussian-appearance-feasibility-on-lego) |
| Rhino Gaussian | Eight reserved views: **19.045 dB PSNR / 0.870 silhouette IoU**. More contrast, with extra artifacts; known cameras/masks. [Density experiment](./RENDERER_DETAIL_ABLATION.md) |

**Present it as:** “We implemented the capture/review/cloud/viewer workflow and evaluated several reconstruction adapters. These are our clearest shape and appearance demonstrations. Camera assumptions, blur and geometric errors are measured and disclosed; broad phone-photo reconstruction is still being improved.”

**Source credit:** Lego uses the NeRF Synthetic benchmark (Mildenhall et al., ECCV 2020; [original project](https://www.matthewtancik.com/nerf)). Rhino uses NAVI v1.0 (Jampani et al., NeurIPS 2023; [official dataset](https://github.com/google/navi)); the generative adapter is Tencent Hunyuan3D-2mv. [Animation provenance](./docs/assets/supervisor-showcase/provenance.json) records every source frame and asset hash, display crop, resizing, timing and premultiplied-RGB compositing. No AI-generated presentation frames, sharpening or interpolated views were added. These selected development results are not the complete product acceptance test.

### Interactive viewing

On the computer containing the downloaded private result files:

```powershell
python scripts/run_local_app.py
```

- [Rotate the rhino mesh](http://127.0.0.1:8000/demo/rhino-mesh)
- [Rotate the rhino Gaussian asset](http://127.0.0.1:8000/demo/rhino-densified)
- [Open the earlier Lego point cloud](http://127.0.0.1:8000/viewer/) and choose **Load local Lego trial**. This is the earlier VGGT point representation, not the Gaussian model shown in the animation.

These links run on the local computer; they are not externally hosted. The README animations work without the local app. The full trained assets and benchmark photographs remain in private local storage. [Access/setup details](./ACCESS_RESULTS.md).

For **our train model**, on that same computer with `results/standard_gsplat/trial_v3/output` already downloaded, start the native viewer in a separate terminal:

```powershell
python scripts/fetch_native_gaussian_viewer.py
python scripts/serve_native_gaussian.py results/standard_gsplat/trial_v3
```

Then [drag to rotate the train](http://127.0.0.1:8012/). This localhost link works only on the computer running the viewer; GitHub visitors can always watch the animation at the top of this README.

### Build a standalone railway viewer

With the same verified trial files and renderer dependencies, create a new directory and serve it locally.

```sh
python scripts/build_static_train_viewer.py results/standard_gsplat/trial_v3 results/railway-site
python -m http.server 8020 --bind 127.0.0.1 --directory results/railway-site
```

Open [the standalone viewer](http://127.0.0.1:8020/). The builder copies the full PLY by default. If you have the recorded trial_v3 conversion, append `--compressed path/to/train-v3.spz` to the build command. The bundle includes the model and renderer notices. Check redistribution rights before sharing it.

## Results you can inspect

### Five-photo reconstruction — actual GPU output

![Five saved views of the same reconstructed flower paperweight](./docs/assets/readme-results/paperweight-approved-five-views.png)

**These are actual saved renders of one 20,000-Gaussian asset**, trained from five NAVI paperweight photos and explicitly approved foreground masks. The images use the five training-camera viewpoints; they are **not unseen-view tests** or five separate successful objects. Crops are enlarged for readability, so the remaining blur is visible.

| Verified result | Outcome |
| --- | --- |
| Hardware | NVIDIA Tesla T4 |
| Photos / approved mask revisions | 5 / `2, 2, 2, 2, 4` |
| Gaussian asset | 20,000 Gaussians; loaded and rotated in the actual browser viewer |
| Saved-file validation | 19 artifacts passed, including exact approved-mask pixels |
| Reconstruction script runtime | 23.2 minutes; excludes queue, upload and environment startup |
| Visual-quality gate | **Failed:** blur, stretched geometry and overlapping details remain |

[GPU and validation evidence](./evidence/approved_reconstruction_gpu_2026-09-27.json) · [Mask-review workflow](./MASK_REVIEW.md) · [Remaining product gates](./PRODUCT_COMPLETION.md)

### Mask correction — actual saved versions

![Predicted and corrected foreground masks for paperweight photos four and five](./docs/assets/readme-results/mask-review-before-after.png)

The predictions omitted parts of the object. The editor saved corrections at the original photo dimensions, retained prior versions, and required approval before reconstruction. These corrections are **AI-assisted approximate development annotations, not human ground truth**. Better mask coverage did not resolve the blurry 3D result.

**Image source:** NAVI v1.0 development object, Jampani et al., *NAVI*, NeurIPS 2023 ([official dataset](https://github.com/google/navi)). Figures show our saved reconstruction renders and mask-review outputs. [Figure provenance and source hashes](./docs/assets/readme-results/provenance.json) record the crops, display resizing and correct premultiplied-RGB compositing. No generated mock results or sharpening are used.

### Training resolution — completed comparison

The matched 1024-pixel training run passed all 19 artifact checks, but retained blur and stretched geometry in the actual rotating model. Mean foreground PSNR changed **22.2680 → 22.1492 dB** across the five training views; four views declined. Saved cameras, depth and initial Gaussians were exactly identical. **512 remains the default.** This is one development object and one seed, not unseen-view quality evidence.

[Inspect all five reference/baseline/candidate rows](./docs/assets/readme-results/training-resolution-comparison.png) · [Protocol, runtime and visual findings](./TRAINING_RESOLUTION.md) · [Completed evidence](./evidence/training_resolution_comparison_2026-09-27.json)

The workflow produces validated assets; useful reconstruction quality and independent final validation remain open.

The [evidence audit](./EVIDENCE_AUDIT.md) independently rescored 104 saved Gaussian render pairs, checked 136 aggregate values and reproduced the rhino scan geometry result. Its versioned numeric snapshot records exactly what was checked and what remains unverified.

Start with [the project blueprint](./DESIGN.md). The recommended research benchmark begins with **rigid, tabletop objects photographed from four or five views**. The product can accept more categories through separate reconstruction adapters and must explain unsupported cases. A human body requires a specialist branch.

Source, model-checkpoint and dataset terms for the current experiments are recorded in [THIRD_PARTY.md](./THIRD_PARTY.md).

[The Antigravity review](./ANTIGRAVITY_REVIEW.md) records accepted improvements and corrects unsupported quality, award and physics claims. The capture page includes a suggested five-view plan; it does not measure camera angles or establish image overlap. Mask correction is implemented and GPU-tested; independent real-phone validation and reconstruction quality remain open.

The project aims to let a user photograph one object, receive advice on the next useful view, generate an interactive 3D asset, and see which surface regions were directly observed versus inferred. Its research question is whether guidance and evidence display improve the reliability of a four or five image workflow compared with fixed-angle capture and baseline reconstruction.

The first execution gate is a two-week feasibility study. It determines which reconstruction engine and output type the available hardware can actually support.

Initial runnable tools:

```powershell
python scripts/probe_compute.py
python scripts/check_capture.py path/to/photo1.jpg path/to/photo2.jpg path/to/photo3.jpg path/to/photo4.jpg
```

A private local capture session can be created with `python scripts/capture_session.py create`; then add photos with `python scripts/capture_session.py add SESSION_ID photo.jpg`, review after four or five photos with `python scripts/capture_session.py report SESSION_ID`, and remove all stored photos with `python scripts/capture_session.py delete SESSION_ID`. This is the storage/quality prototype behind the planned browser upload flow.

The browser capture page now gives specific provisional retake advice and lets you replace one photo without deleting the other four. Uploads lock conflicting controls, reject batches over the five-photo limit, and preserve the original if replacement decoding fails. See [the capture-flow verification record](./CAPTURE_RETAKE_FLOW.md) for the tests and remaining limits.

The page also lets you [draw one rough object box per photo](./CAPTURE_OBJECT_BOX.md). Each box is tied to the exact stored photo version, and a retake clears it. These are manual prompts used by the integrated experimental SAM2/VGGT/Gaussian pipeline; the boxes themselves are not masks.

The private [capture-to-foreground package](./CAPTURE_SEGMENTATION_PACKAGE.md) exports four or five photo/box pairs for a pinned SAM 2.1 Tiny cloud job. On four reused NAVI rhino development photos, the real T4 run returned four masks with **0.964 mean IoU** against locally held official masks. This verifies the package-to-mask path for that object; new-object, real-phone and downstream 3D validation remain open.

The browser capture page now downloads that private package once all four or five photos have current boxes. A real Edge flow verified the downloaded ZIP with the GPU input validator; this is a packaging check, not a 3D completion claim.

Session uploads now apply phone EXIF rotation/mirroring before saving 8-bit PNGs, so a portrait JPEG is checked in its displayed orientation. The normalized session copy drops other EXIF fields; keep phone model, focal setting and calibration notes in the private capture log. High-bit-depth images are rejected instead of silently truncating them.

The capture checker is an early quality gate, not a complete 3D reconstruction system. Its thresholds are provisional and must be calibrated on the pilot dataset. It needs `numpy` and `opencv-python`.

For cloud hardware, upload [notebooks/00_compute_probe.ipynb](./notebooks/00_compute_probe.ipynb) to Colab or Kaggle, enable a GPU, run the single code cell, and keep the JSON output with the experiment record.

Direct private Kaggle trials and measured results are documented in [EXPERIMENT_LOG.md](./EXPERIMENT_LOG.md).

A new three-category public-scene pilot on drums, ficus and ship is recorded in [SYNTHETIC_CAMERA_TRANSFER.md](./SYNTHETIC_CAMERA_TRANSFER.md). Input-only ORB/SIFT overlap diagnostics, four-input VGGT cameras, and a frozen held-out visual-hull comparison are complete. With estimated input cameras, eight-view silhouette IoU was 0.702/0.430/0.937 versus 0.713/0.633/0.947 with annotated cameras. Ficus is a clear failure case for this mask-based shape proxy; photorealistic 3D and phone-photo validation remain open.

An [exploratory replication](./SYNTHETIC_CAMERA_EXTENSION.md) adds chair, hotdog and mic with the same four-input camera and eight-view hull protocol. Estimated-camera IoU was **0.852/0.893/0.460** versus **0.869/0.963/0.817** with annotated cameras. All 24 reserved views lost silhouette IoU. These three scenes were used earlier for viewpoint-policy development; this extension is not an untouched final test.

A [fifth-photo follow-up](./FIFTH_PHOTO_CAMERA_TEST.md) reran VGGT and the held-out hull on drums, ficus and ship with their previously selected fifth inputs. Estimated-camera IoU changed by **+0.033/+0.023/−0.007** respectively. Ficus remained a large failure and ship worsened even though its input pose fit improved, so another photo alone is not a reliable camera fix.

An [alpha-background ablation](./SYNTHETIC_BACKGROUND_ABLATION.md) also tested black and white compositing before camera inference. White improved ficus's input pose fit but **reduced** held-out silhouette IoU on all three scenes; black was worse still. A post hoc annotated-focal substitution recovered much of the white-variant loss on ficus and ship, pointing to camera intrinsics as an important next controlled test, not a completed phone solution.

A separately frozen [reflective Materials stress test](./SYNTHETIC_MATERIALS_STRESS.md) compared raw and white-composited four-image VGGT cameras on an unused synthetic scene. Held-out hull IoU fell **0.761→0.542** under white compositing on all eight views; using exact annotated focal improved white to **0.666**, still below raw. This scene contains reflective spheres, uses oracle masks and camera alignment, and does not validate ordinary phone-photo capture.

A matched Gaussian appearance trial has now scored all eight reserved views of each scene. Annotated versus VGGT input cameras gave **17.61→16.75 dB** PSNR on drums, **19.76→14.48 dB** on ficus and **16.64→14.79 dB** on ship. All 24 paired held-out views declined in both PSNR and silhouette IoU. The annotated-camera previews also show blur and missing thin detail; these are research baselines, not finished assets. Source photos and all-view comparisons are kept in ignored local/private storage.

[DATASET_COVERAGE.md](./DATASET_COVERAGE.md) lists the public image categories already used, the measurements available for each and the remaining validation gates. Current benchmark work uses public data.

The [CO3D apple eight-view extension](./CO3D_APPLE_EXTENSION.md) checks the existing four-photo partial point cloud against eight reserved real views. It remains recognizable in some projections but clips badly in two and does not form a complete surface. Its 0.378 mean silhouette IoU uses an unvalidated red-pixel proxy, not official CO3D masks.

The current real-photo benchmark uses a fixed rhino object from NAVI with four frozen input images and eight held-out views. See [NAVI_BENCHMARK.md](./NAVI_BENCHMARK.md) for source, crop/camera protocol, private GPU jobs, evaluation, and the distinction between estimated cameras and oracle annotated cameras.

A [second NAVI real-object check](./NAVI_SECOND_BENCHMARK.md) uses a decorative flower paperweight selected by source archive order, then freezes four input and eight reserved views from camera metadata only. Its four-mask hull scored **0.909** heldout IoU with annotated cameras versus **0.733** with VGGT cameras, a decline on all eight views. It adds one category of evidence, while still using oracle masks and input-center alignment rather than an end-to-end phone workflow.

On that same paperweight, a [focal-only diagnostic](./NAVI_PAPERWEIGHT_FOCAL.md) substituted annotated input focal length while keeping VGGT poses fixed. Heldout hull IoU rose only **0.733→0.744**, leaving most of the camera gap. The annotated focal is an oracle, so this does not validate phone calibration.

The next predeclared real-phone feasibility gate and two-person work split are in [NEXT_EXPERIMENT.md](./NEXT_EXPERIMENT.md).
An [image-only foreground pilot](./NAVI_FOREGROUND.md) tested SAM 2.1 Tiny with fixed center prompts on eight original NAVI inputs. Mean mask IoU was **0.312**, and both four-mask hulls became empty. Whole-object prompting and mask review are needed before this baseline can replace the current oracle masks.
A [prompted follow-up](./NAVI_BOX_FOREGROUND.md) used rough whole-object boxes on those same images and reached **0.963 mean mask IoU**; the fixed-camera four-mask hulls were close to the annotated-mask controls. The boxes were manually placed after seeing the first failure, so this is assisted development evidence, not proof of automatic segmentation or new-object performance.
An independently selected [third NAVI object](./NAVI_THIRD_FOREGROUND.md) then tested the frozen capture-to-SAM 2 box workflow once: four manually boxed photos scored **0.971 mean mask IoU**, with every image above **0.968**. It passed the predeclared mask gate. Foreground evidence alone cannot establish fine openings, camera accuracy or 3D quality.
A [mask-only eight-view hull diagnostic](./NAVI_THIRD_MASK_HULL.md) on that object scored **0.830→0.842** mean silhouette IoU when replacing annotated input masks with frozen SAM 2 masks under the same oracle annotated cameras. A subsequent [four-RGB camera diagnostic](./NAVI_THIRD_VGGT_CAMERA.md) scored **0.864** with VGGT cameras versus **0.842** with annotated cameras after oracle input-center alignment; six of eight views improved. These are exploratory silhouette results. The separate [matched appearance experiment](./NAVI_THIRD_APPEARANCE.md) completed at **21.337→20.194 dB** full-frame PSNR with shared initialization; foreground PSNR fell **16.372→12.223 dB**, with zero of eight views improved. Rotation exposes distorted surfaces and blur. It preserves the oracle assumptions explicitly; the reconstruction quality gate remains open.
The two-reviewer visual pass/fail anchors and disagreement procedure are in [EVALUATION_RUBRIC.md](./EVALUATION_RUBRIC.md).
The camera-centered crop diagnostic on the existing NAVI development scene is frozen in [CAMERA_CROP_ABLATION.md](./CAMERA_CROP_ABLATION.md); it investigates whether preprocessing contributes to the blurry estimated-camera result.
The controlled Gaussian density trial is frozen in [RENDERER_DETAIL_ABLATION.md](./RENDERER_DETAIL_ABLATION.md); it tests whether adaptive splitting/pruning improves detail under annotated cameras before changing the estimated-camera pipeline.
An exploratory four-input generative mesh baseline, its input-only alignment, held-out shape check and failed vertex-color pilot are recorded in [MESH_BASELINE.md](./MESH_BASELINE.md). The mesh is a sharper, untextured shape preview; it is not a faithful or watertight recovered object.

A [registered-scan geometry check](./NAVI_SCAN_GEOMETRY.md) now compares that same frozen four-view rhino mesh with the official NAVI surface. Its mean bidirectional sampled distance is **2.80% of the scan bounding-box diagonal** and its F-score is **0.274 at 1% / 0.462 at 2%**. This confirms substantial missing or misplaced surface despite the sharp preview; it remains an oracle-aligned, one-object diagnostic.

The first four-view synthetic object trial has completed on Kaggle. It confirms that VGGT can provide a camera/point-cloud initializer within a single T4's memory, while its sparse output still needs a separate rendering or surface reconstruction stage. The preview is at `results/lego_object_trial/preview.png` in this workspace.

If the private Kaggle link says “page not found,” use [ACCESS_RESULTS.md](./ACCESS_RESULTS.md) to open the downloaded local outputs. The first held-out, known-camera silhouette baseline is also recorded there and in [EXPERIMENT_LOG.md](./EXPERIMENT_LOG.md).

The follow-up camera experiment found a large gap between known and estimated cameras on one synthetic object. The controlled 518-pixel comparison scored 0.905 silhouette IoU with known cameras, 0.674 with VGGT cameras, and 0.813 when only the predicted focal length was replaced with the known focal length. See the experiment log for the exact controls and limits. Camera calibration is now an early engineering priority.

A held-out colored-point rendering baseline scored 10.04 dB full-frame PSNR and 0.405 silhouette IoU on the same eight Lego views. Its visible gaps confirm that the point cloud alone is not the intended final asset. Subsequent Gaussian trials evaluate appearance separately from the known pose limitation.

The first frozen three-scene view-selection check did **not** establish that our guidance improves quality: with five images, a fixed orbit averaged 0.789 silhouette IoU, versus 0.770 for angular guidance and 0.774 for hull-coverage guidance. These are synthetic, known-camera policy tests. The full per-scene results, rejected unfair initial comparison, and limitations are in [EXPERIMENT_LOG.md](./EXPERIMENT_LOG.md).

A first oracle-assisted Gaussian trial scored 18.64 dB corrected PSNR and 0.926 silhouette IoU on Lego held-out renders, but the preview remains visibly blurred. A 512-pixel, 3,000-step follow-up looked sharper yet produced spiky artifacts and lower held-out PSNR, so appearance quality remains an open gate. Real CO3D apple and THU-MVS Dog four-photo runs produced partial point clouds, not finished assets. The full results and camera assumptions are in [EXPERIMENT_LOG.md](./EXPERIMENT_LOG.md).

On a different **real**, fixed-object NAVI rhino scene, a known-camera/mask Gaussian run rendered eight unseen views at 19.38 dB mean PSNR and 0.878 silhouette IoU after 3,000 steps. The matching VGGT-camera/hull run scored 13.83 dB and 0.616 IoU. Both are recognizable in one view but show soft or duplicated details. The corrected PSNR compositor handles gsplat's premultiplied RGB; the comparison is a combined camera and initialization result with oracle masks and input-center alignment, not an end-to-end phone claim. See [NAVI_BENCHMARK.md](./NAVI_BENCHMARK.md).

For a phone-camera pilot, follow [CAMERA_CALIBRATION.md](./CAMERA_CALIBRATION.md). The calibration and undistortion scripts keep personal photos in ignored local folders.

To rotate the downloaded point cloud in a browser, serve this folder locally:

```powershell
python scripts/run_local_app.py
```

Open `http://127.0.0.1:8000/` for the local photo-capture check and `http://127.0.0.1:8000/viewer/` for the point-cloud viewer. In the viewer, click **Load local Lego trial** and drag to rotate. You can also choose any ASCII PLY file. The viewer reads the file in your browser and does not upload it. Its gaps and point sampling are visible by design; it does not turn the points into a mesh.

To rotate the **actual Gaussian appearance** from the NAVI rhino GPU trial, first fetch the pinned MIT WebGL renderer and export a downloaded checkpoint:

```powershell
python scripts/fetch_splat_viewer.py
python scripts/export_gaussian_splat.py results/navi_rhino/gsplat_kaggle/navi_rhino_gsplat_checkpoint.pt results/navi_rhino/gsplat_kaggle/rhino_oracle.splat
python scripts/run_local_app.py
```

Open `http://127.0.0.1:8000/demo/rhino-oracle`. The equivalent estimated-camera route is `/demo/rhino-estimated` after exporting that checkpoint to `results/navi_rhino/estimated_gsplat_kaggle/rhino_estimated.splat`. Both splats are ignored local files served on loopback; they are renderable appearance assets, **not editable meshes**. The route uses a reserved annotated view to set a useful initial camera, not as a training input.

For the **less blurry shape preview** produced from the same four source views, run `python scripts/fetch_mesh_viewer.py` and open `http://127.0.0.1:8000/demo/rhino-mesh` after the private `results/navi_rhino/mesh_kaggle/rhino_multiview_mesh.glb` has been downloaded. Drag to rotate. It has no photo texture and its frozen eight-view silhouette IoU is 0.665, so it is a clear exploratory shape rather than a verified reconstruction. The mesh uses a Tencent community/noncommercial model; source and asset terms are in [THIRD_PARTY.md](./THIRD_PARTY.md).

To compare a **sharper but spikier Gaussian** variant, open `http://127.0.0.1:8000/demo/rhino-densified` after exporting the private density-trial checkpoint to `results/navi_rhino/densify_kaggle/rhino_densified.splat`. It improves foreground edge contrast but lowers held-out full-frame PSNR and SSIM. The estimated-camera view remains the crucial unsolved phone-workflow case; the crisp mesh does not validate those estimated cameras.

To calculate and inspect photo support on the downloaded point cloud, run `python scripts/build_evidence_map.py` after the four-view trial data is present, then reload the viewer and select **Show photo support**. This colors predicted points by the number of input views where they project inside the object mask without another sampled point blocking them. Most current Lego points come from the same four photos, so high support is expected and is **not** proof of complete or accurate 3D geometry. The script and report live in `results/evidence_map/` locally and are not uploaded to GitHub.

## Integrated photo-only baseline

[Capture reconstruction](./CAPTURE_RECONSTRUCTION.md) connects the private photo-and-box export to pinned SAM2, VGGT camera/depth inference, input-only hull initialization and Gaussian training. Its first four-photo GPU trial produced a rotatable 20,000-Gaussian asset in 22.2 minutes; saved artifact provenance and initialization were checked locally. Training fit is not unseen-view quality, and blur/warping remain visible. It has no annotated-camera initialization during inference and no measured real-phone quality pass.

## Integrated capture and current quality result

The [photo-only engineering baseline](./CAPTURE_RECONSTRUCTION.md) accepts a validated four/five-photo box package and produces a Gaussian asset through pinned SAM2 and VGGT, depth-bounded hull initialization and fixed training. Its actual four-photo T4 trial produced a checked 20,000-Gaussian rotatable asset without annotated masks, cameras or geometry during inference. A [five-photo integrated paperweight run](./FIVE_PHOTO_PAPERWEIGHT.md) now produced a verified asset and passed 19 artifact checks, but broken masks and missing body shape make it a visual-quality failure. A later approved-mask run completed the full segmentation → review → reconstruction workflow and passed file validation, but still failed visual quality; its actual renders are shown above. Both four and five inputs are GPU-tested; final reconstruction quality remains open.

The [eight reserved-view evaluation](./PHOTO_ONLY_RESERVED.md) scored that unchanged asset at **20.57 dB full-frame / 12.44 dB foreground PSNR / 0.843 IoU**, with explicit evaluation-only annotated input-center alignment. All eight pixel rescores passed. Warped faces and blurry fine hardware remain; the independent three-object phone-photo quality gate remains open.

A [surface initialization experiment](./NAVI_THIRD_SURFACE.md) lost quality and was rejected. A [controlled intrinsic-matrix diagnostic](./NAVI_THIRD_INTRINSICS.md) recovered foreground PSNR but worsened SSIM and still trailed annotated cameras. These failures and oracle assumptions are part of the evidence, not completed product improvements.

Use the local app's `/experiments/photo-only/`, `/experiments/photo-only-reserved/` and `/experiments/navi-intrinsics/` pages to inspect actual images and scores. Source photos, model weights, checkpoints and complete 3D exports remain private and excluded from Git; compact result figures are shown above.
