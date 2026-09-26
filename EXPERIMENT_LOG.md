# Experiment log

All runs are feasibility checks until the object list, input views, metrics and baselines are frozen. Artifacts and downloaded images are in ignored `data/` and `results/` folders. The notebooks submitted to Kaggle are private.

## 23 September 2026 — cloud access and hardware

- Kaggle CLI authenticated successfully after using the Windows certificate store in the project virtual environment.
- Private kernel: https://www.kaggle.com/code/hasnatkhan010/veriview3d-compute-probe
- Runtime: Python 3.12.13; PyTorch 2.10.0+cu128; two Tesla T4 GPUs, each 14.56 GB VRAM; 19.5 GB free disk at probe time.
- Consequence: a single unmodified model must fit one 14.56 GB device. The two memory pools do not add together automatically.
- Machine-readable result: `results/compute_probe/compute_probe.json` (ignored from Git).

## 23 September 2026 — VGGT four-view pipeline smoke test

- Private kernel: https://www.kaggle.com/code/hasnatkhan010/veriview3d-vggt-four-view-smoke
- Source: VGGT commit `a288dd0f14786c93483e45524328726ab7b1b4ce`, public LLFF flower example frames 0, 6, 12, 18.
- Result: completed on one T4; 7.509 GB peak allocated VRAM; 44.86 seconds from model load to export; four camera poses; 6,370 exported points after subsampling and confidence filtering.
- Interpretation: the cloud pipeline and VGGT inference work. This is **not** an object accuracy or mesh result. The sparse preview shows visible point-cloud fragments, which is expected from point subsampling and not evidence of a complete surface.
- Local artifacts: `results/vggt_smoke/smoke_report.json`, `four_view_points.ply`, `preview.png` (ignored from Git).

## 23 September 2026 — synthetic Lego object trial

- Private kernel: https://www.kaggle.com/code/hasnatkhan010/veriview3d-lego-four-view-trial
- Source: original NeRF synthetic Lego scene mirrored at https://huggingface.co/datasets/phuckstnk63/nerf-synthetic ; mirror commit `68ab61d46f109b192f9a519c4bc5a646e1669db0`. Redistribution license needs verification before publishing images.
- Input view IDs: 0, 89, 32, 17 from the training sequence. These were chosen by farthest-camera-center sampling **using known ground-truth poses for this controlled feasibility test**; the eventual phone guidance cannot use ground-truth poses.
- Eight other train views (10, 20, 30, 40, 50, 60, 70, 80) were downloaded locally and reserved for later quality evaluation; subsequent sections report those results.
- Planned measurements: foreground point count, one-GPU VRAM, elapsed time, and predicted camera-center RMS after similarity alignment to synthetic ground truth.
- Result: completed; 7.871 GB peak allocated VRAM on one T4; 174.92 seconds from model load to output; 7,923 filtered foreground points.
- Predicted camera-center RMS after Sim(3) alignment: 0.0423 times the ground-truth camera-rig radius on these **four input views**. This is an in-sample pose consistency check, not held-out view or surface accuracy.
- Qualitative inspection: the Lego object and its base are recognizable in the point cloud, but the sample is sparse and has gaps. This is a point-cloud initializer, not the final realistic preview or an editable mesh.
- Local artifacts: `results/lego_object_trial/lego_report.json`, `lego_four_view_points.ply`, `preview.png` (ignored from Git).

## 23 September 2026 — capture quality edge case

- Running the first quality checker on the four RGBA Lego frames flagged the transparent background as severe darkness.
- The checker now excludes transparent pixels from exposure scoring, and composites a neutral gray background for blur and duplicate-image checks. The same four frames are provisionally accepted, with no warning.
- This is still a basic capture gate: same-subject validation, viewpoint overlap and surface coverage are not implemented yet.

## 23 September 2026 — held-out visual-hull baseline

- Four input Lego alpha silhouettes: 0, 89, 32, 17. Eight held-out train views: 10, 20, 30, 40, 50, 60, 70, 80.
- This baseline deliberately uses the dataset's **ground-truth camera poses** for both carving and evaluation. It does not use the VGGT camera estimates and cannot be cited as the end-to-end phone-photo result.
- A 128³ voxel grid over [-1.5, 1.5]³ is carved with four silhouettes. The surviving 114,660 voxels are projected into held-out views with a fixed 5×5 pixel splat.
- Mean held-out binary silhouette IoU: **0.90459**; range **0.86504–0.92788** over eight views. This is a single synthetic object with favorable masks and camera geometry; it does not establish general performance or true 3D surface accuracy.
- Reproducible script: `scripts/evaluate_visual_hull.py`. Local outputs: `results/visual_hull_baseline/report.json` and per-view error overlays. Green means silhouette agreement, red extra hull, blue missed object.
- Next comparison must hold the input views and output metric fixed while replacing the oracle cameras with estimated poses, then test novel-view rendering and additional objects.

## 23 September 2026 — estimated-camera and focal-length ablations

- Kaggle private kernel version 2 re-ran VGGT on the same four input views and exported OpenCV camera-from-world matrices and 518-pixel camera intrinsics to `results/lego_object_trial_v2/camera_estimates.json`. The kernel's own predicted-camera visual hull used a point-derived bounding box and scored **0.66970** mean held-out silhouette IoU. Its bounds differ from the earlier oracle run, so it is not the controlled comparison.
- The local controlled comparison used the **same 128³ voxel grid over [-1.5, 1.5]³, four alpha masks at 518-pixel resolution, eight held-out views, 5×5 splat, and ground-truth held-out cameras**. Predicted world coordinates were aligned to the synthetic ground-truth frame by a similarity transform fitted to the four input camera centers. This alignment itself uses ground truth and is only for benchmarking.

| Input cameras | Input focal length | Mean held-out silhouette IoU | Surviving voxels |
|---|---|---:|---:|
| Ground truth | Ground truth | 0.90529 | 114,792 |
| VGGT estimate | VGGT estimate | 0.67421 | 183,250 |
| VGGT estimate | Ground-truth focal (oracle ablation) | 0.81299 | 113,907 |

- VGGT estimated input focal lengths around 599–613 pixels versus the synthetic ground-truth focal length of 719.44 pixels at the same 518-pixel size. Changing only focal length increased IoU by **0.13878** on this object. A **0.09230** gap remains against known cameras, which includes pose and alignment effects.
- These are silhouette scores only. They do not measure texture, realistic novel-view rendering, mesh quality, or real-phone generalization. One favorable synthetic object cannot establish average performance.
- Reproducible commands:

```powershell
python scripts/evaluate_visual_hull.py --input-resolution 518
python scripts/evaluate_visual_hull.py --input-resolution 518 --estimated-cameras results/lego_object_trial_v2/camera_estimates.json
python scripts/evaluate_visual_hull.py --input-resolution 518 --estimated-cameras results/lego_object_trial_v2/camera_estimates.json --use-gt-focal
```

- Decision: camera intrinsics calibration and a phone-photo pilot become early gates. For real captures, test calibrated focal length or reliable metadata before spending effort on surface polishing. Keep the ground-truth focal experiment labeled as an oracle diagnostic.

## 23 September 2026 — local point-cloud viewer and guidance baseline

- `viewer/` now reads ASCII PLY locally, rotates and zooms the 7,923-point Lego output without a framework or upload. A headless Chrome check loaded the sample and rendered it; the screenshot stays in ignored `results/`.
- `src/veriview3d/view_guidance.py` proposes a next camera direction from current camera centers, requiring at least 20° novelty and no more than 70° to the nearest existing view by default. It is a deterministic geometry baseline, not a validated coverage or feature-overlap estimator.
- The view policy still needs object-center estimation, orientation mapping to a phone user interface, capture testing, and a fixed-versus-guided benchmark before any improvement claim.

## 23 September 2026 — calibration module smoke test

- Added a checkerboard calibration and undistortion workflow for a future phone-photo pilot. It rejects unreadable/mismatched calibration frames, reports per-view reprojection error, refuses aspect-ratio changes when scaling intrinsics, and preserves an effective camera matrix per undistorted image.
- A physically consistent synthetic 9×6 inner-corner checkerboard rendered from a 950 px focal camera at varied poses yielded 12/12 detected views, 0.0628 px calibration reprojection RMS, and estimated focal lengths of 950.95/950.97 px. This verifies the script mechanics on ideal images, **not** accuracy on a real phone.
- The next validation must use the team's actual phone, varied checkerboard poses, held-out checkerboard frames and real object photos. The current VGGT adapter has not yet consumed the calibrated matrix end to end.

## 23 September 2026 — colored-point novel-view baseline

- Reprojected the 7,923 VGGT colored foreground points from four inputs into the same eight unseen synthetic Lego camera views. The fixed renderer draws 3-pixel-radius points with depth ordering and transparent background, then evaluates against the reserved RGBA references on white.
- The point cloud was similarity-aligned using the **known ground-truth centers of the four input cameras**, an oracle benchmark aid. This is not an end-to-end real-photo workflow.
- Mean full-frame PSNR **10.038 dB**, mean foreground PSNR **6.217 dB**, mean full-frame SSIM **0.583**, and mean silhouette IoU **0.405**. Full-frame SSIM can look generous because much of the image is white background; foreground PSNR and the rendered PNGs show obvious gaps and color errors.
- Reproducible command: `python scripts/evaluate_point_splat.py`. Local report: `results/point_splat_baseline/report.json`.
- Decision: the VGGT point cloud is a useful initializer and camera diagnostic, but a separate appearance optimization or surface model is mandatory for the realistic rotatable preview. A private `gsplat` GPU compatibility probe is the next feasibility check. No Gaussian-splatting quality is claimed yet.

## 23 September 2026 — private local capture prototype

- Added a localhost-only browser page for creating an object session, uploading one to five images, reviewing provisional blur/exposure/duplicate warnings, and deleting the session with its stored photos. The server exposes only explicitly listed viewer files and a sample PLY; it does not serve the private `data/` directory.
- Inputs are capped at 15 MB and 36 million decoded pixels, stored under random IDs and numbered names, and re-encoded as PNG to avoid trusting uploaded filenames or metadata. API routes check local Host and Origin values. The session can report `awaiting_more_photos` before the fourth image.
- A local API smoke test created a session, uploaded one Lego image, returned its report, and deleted the session. Headless Chrome rendered both capture and viewer pages. These checks establish prototype operation, not a security audit or a full reconstruction upload flow.

## 23 September 2026 — photo-support overlay prototype

- A point-level visibility module projects the VGGT cloud through its four predicted input cameras, checks foreground masks, and uses a nearest-depth buffer to reject occluded points. An ASCII PLY with `support_count` and a report are generated by `python scripts/build_evidence_map.py`; the local viewer can toggle a red/amber/green display.
- On the 7,923-point Lego cloud, 99.684% of sampled points have support from at least one input view and 98.549% from at least two. This is **not a quality result**: VGGT constructed these points from these same photos, and the count omits missing surfaces entirely. It tests the projection/display mechanism. The planned validation must compare predicted coverage against known geometry and held-out error on multiple objects.
- A synthetic occlusion/mask test verifies that points behind the z-buffer or outside a foreground mask do not count as observed.

## 23 September 2026 — Gaussian-splatting compatibility probe

- `kaggle/gsplat_probe/` tests whether `gsplat==1.3.0` can render and backpropagate on the available Kaggle T4 environment. Version 1 failed during a 19-job CUDA compilation when a compiler process was killed (exit 137), consistent with host RAM exhaustion. Version 2 limited compilation to one job and T4 compute capability 7.5. It **completed** a 256×256 render and backward pass on a Tesla T4, with finite mean and color gradient norms 0.02232 and 0.00467. Total elapsed time was **1327.52 s**, almost all from first-run compilation. Its 0.002 GB allocated VRAM is for only two test Gaussians and is not a full-training memory estimate. The JSON report is at ignored `results/gsplat_probe/gsplat_probe.json`.
- The completed 500-step appearance experiment and its held-out metrics are reported below.

## 23 September 2026 — development scenes for viewpoint policy

- A separate NeRF Synthetic mirror, pinned at dataset commit `ba2938ee53ed123b179e1fc1b1adad58ae83c97e`, supplied chair, hotdog and microphone as **development scenes**. Only images needed for selected views and eight reserved held-out views were downloaded into ignored `data/`. The script is `scripts/benchmark_view_guidance.py`.
- The first attempt used train frame 0 as the shared start. That frame was nearly overhead on hotdog (79° elevation), so a fixed orbit at the same elevation performed poorly for an artificial reason. Those initial scores were discarded. The corrected protocol chooses each scene's available starting frame nearest azimuth 0°/elevation 20°, then compares a fixed 90° orbit, the angular-novelty policy, and a new partial-visual-hull coverage policy. All methods use the same start, image budget, 96³ grid, 400 px input masks, 800 px held-out rendering, and eight held-out IDs (10, 20, ..., 80).
- The coverage policy chooses its second photo from the fixed orbit, then uses only masks from already selected photos and the dataset's candidate camera poses to pick views exposing the most currently unobserved hull samples. It does not inspect a candidate's image or mask before choosing it. Its 20–100° novelty/overlap window and 10% support-overlap floor are fixed in code. The known candidate poses and true masks are oracle aids; this is a policy-isolation simulation, not a phone-camera result.

| Development scene | Fixed 4 | Angular 4 | Coverage 4 | Fixed 5 | Angular 5 | Coverage 5 |
|---|---:|---:|---:|---:|---:|---:|
| Chair | 0.86892 | 0.85192 | 0.87194 | 0.87435 | 0.88790 | 0.88250 |
| Hotdog | 0.96340 | 0.94780 | 0.90743 | 0.96371 | 0.96033 | 0.96391 |
| Microphone | 0.81669 | 0.78911 | 0.77204 | 0.83720 | 0.79997 | 0.82471 |
| Mean of three scenes | **0.88300** | 0.86294 | 0.85047 | **0.89175** | 0.88273 | 0.89037 |

- Metric: mean silhouette IoU over each scene's eight unseen views, using **known input and held-out cameras**. These are not texture, realism, mesh or real-photo scores. The three scene means are too few for statistical claims. Here, a simple fixed orbit outperforms both tested guidance rules on average. The proposed guidance benefit is **unproven**; do not present the policy as an improvement.
- The exact current policy and hyperparameters are frozen for an untouched evaluation set: drums, ficus and ship. Record all results, including failures, before any further tuning. Source meshes carry different original attributions; no dataset images are committed or redistributed.

## 23 September 2026 — frozen viewpoint-policy evaluation scenes

- The script and hyperparameters above were committed as `0a65d75` **before** scoring the reserved drums, ficus and ship scenes. The same eight held-out frame IDs and three policy definitions were used. All six scene-policy combinations completed for both four and five inputs; no failure was dropped.

| Untouched evaluation scene | Fixed 4 | Angular 4 | Coverage 4 | Fixed 5 | Angular 5 | Coverage 5 |
|---|---:|---:|---:|---:|---:|---:|
| Drums | 0.71268 | 0.69758 | 0.70061 | 0.74332 | 0.70774 | 0.71291 |
| Ficus | 0.63321 | 0.66204 | 0.63736 | 0.66653 | 0.66065 | 0.65958 |
| Ship | 0.94725 | 0.92858 | 0.94393 | 0.95811 | 0.94265 | 0.94935 |
| Mean of three scenes | **0.76438** | 0.76273 | 0.76063 | **0.78932** | 0.77035 | 0.77395 |

- Paired four-view difference against fixed: angular −0.01510, +0.02883, −0.01867; coverage −0.01207, +0.00415, −0.00332 for drums, ficus, ship. At five views, both policies scored below fixed on all three scenes. This is a negative result for the current policy, **not proof that all active view selection fails**.
- With only three evaluation scenes and silhouette IoU as the sole metric, do not claim statistical significance, novel-view appearance gains, user retake reductions, or real-phone performance. The likely mechanism is that a fixed orbit covers the full azimuth range while the angular policy's overlap constraint restricts spread; the coverage policy can chase errors in its partial visual hull. Those are hypotheses for follow-up ablations, not measured causal explanations.

## 23 September 2026 — Gaussian appearance feasibility on Lego

- Private Kaggle run `veriview3d-gsplat-lego-four-view`, version 1, completed on a Tesla T4. It fit 20,000 Gaussians for 500 Adam steps using **ground-truth synthetic poses, alpha masks and a ground-truth-camera visual hull** from four Lego views. Training images were 256×256; eight held-out outputs were rendered at 800×800. This is an oracle-assisted appearance ceiling, not the deployable four-phone-photo pipeline.
- A first-use `gsplat==1.3.0` CUDA compile occupied roughly 20 minutes of the 1228 s job. The actual 500-step optimization after compilation took only a few seconds. The recorded 0.044 GB peak is PyTorch allocated tensor memory, not total GPU usage; no full-process VRAM claim is made.
- With the same eight held-out view IDs as the earlier point renderer, the Gaussian trial scored corrected mean **18.642 dB full-frame PSNR, 14.502 dB foreground PSNR, 0.782 SSIM and 0.926 silhouette IoU**. The earlier colored-point baseline scored 10.038 dB, 6.217 dB, 0.583 and 0.405, respectively. The Gaussian trial also uses oracle cameras, masks and a different initialization, so the numerical gap is not a controlled model-only ablation.
- Visual review of held-out frames confirms the object is recognizable and its silhouette is much better, but studs, edges and texture are substantially blurred. This is **not yet a photorealistic final preview**. The later detail ablation tests higher training resolution, more steps and two initial splat sizes; densification remains untested.
- Local ignored artifacts: `results/gsplat_lego_trial/gsplat_report.json`, `evaluation.json` and eight `r_*.png` renders. Reproduce metrics with `python scripts/evaluate_renderings.py data/nerf_lego/heldout results/gsplat_lego_trial --premultiplied-rgb --output results/gsplat_lego_trial/evaluation.json`.

## 23 September 2026 — first real photographs

- Four real JPEG frames (40, 80, 120, 160) of one CO3D apple sequence were downloaded from an **unofficial mirror**, pinned at commit `fff2fa3a993cfe93d4534df44a0e85aaa477bae3`. The associated sequence camera annotations were used only to diagnose the four input camera centers. Source data and derived point clouds remain private/ignored; official CO3D usage terms must govern publication.
- Private Kaggle VGGT run completed in 40.75 s from model load with 7.871 GB peak allocated VRAM. A provisional red-pixel filter plus confidence threshold exported 6,958 points. The four predicted camera centers had **0.04556 normalized RMS after Sim(3) fitted to those same four annotated input centers**. This is an in-sample oracle alignment, not held-out pose accuracy.
- A three-angle preview reveals an apple-like partial shell with many holes. The background was not masked for model inference, the red-pixel filter is heuristic, and no realistic rendering, mesh, physical dimensions or hidden surface recovery is claimed. Local artifacts: `results/co3d_apple_trial/apple_red_points.ply`, `apple_preview.png`, and `co3d_apple_report.json`.
- A second controlled real-photo pilot uses the [THU-MVS Dog dataset](https://www.aoki.ecei.tohoku.ac.jp/mvs/). Its RGB archive has 72 images. A private CPU Kaggle job retrieved the 173 MB archive, selected 12 spread-out frames and exported 1024-pixel copies to ignored `results/thu_mvs_dog_small/`. The RGB ZIP contains no camera metadata; a separate ground-truth scan was retrieved later for an archive audit but has not been aligned to a reconstruction.
- Private Kaggle `veriview3d-thu-mvs-dog-four-view` version 1 ran VGGT on real frames 1, 14, 27 and 40. It exported 6,744 points after a provisional blue-background and confidence filter, using 7.509 GB peak PyTorch allocated VRAM and 40.4 s from model load. Frames 7, 20, 33, 46, 59 and 72 remain reserved for future evaluation. A three-angle inspection shows a sparse, distorted partial surface, **not a usable complete Dog model**. These resource measurements establish that inference runs on a second real object; there is still no validated mask, held-out render, aligned ground-truth mesh or geometry score. Local ignored artifacts are `results/thu_mvs_dog_vggt/thu_mvs_dog_report.json`, `dog_foreground_points.ply` and `dog_preview.png`.
- The [official THU-MVS description](https://www.aoki.ecei.tohoku.ac.jp/mvs/) clarifies that Dog has **36 turntable angles at each of two camera heights**, for 72 frames. Thus the first trial's IDs 1, 14, 27 and 40 crossed heights and were not four evenly spaced same-height views. The static blue backdrop also creates a scene-motion mismatch for a moving-camera reconstruction model. These are plausible causes of failure, not established causal effects.
- A private same-height pilot using IDs 1, 10, 19 and 28 completed with two variants differing only in provisional blue-background replacement before VGGT inference. The original-background variant exported 6,971 sampled foreground points, and the masked variant 7,020. Three-angle visual inspection shows sparse, distorted partial surfaces in **both**; masking alone did not visibly resolve the quality problem. The masking threshold and point filters are heuristics; no aligned mesh metric or held-out rendering is available, so no quantified improvement is claimed. This input set differs from trial 1; only the two variants within this pilot form a controlled mask comparison. Local artifacts: ignored `results/thu_mvs_dog_mask_ablation/` report, PLYs and previews.
- A private audit fetched the official 15,958,428-byte `dog_ground-truth.zip` and found one 30,437,015-byte PLY scan; SHA-256 `f8ab573a82521bdb4551c3c7abbfac3364b479e2111cdb99889885b7c2003d99`. The archive contains no camera calibration file. No Chamfer or F-score is reported without an independently justified mesh alignment and surface sampling protocol.
- The current capture quality gate marked Dog frames 1, 14, 27 and 40 `provisionally_accepted` because they passed resolution, blur, exposure and duplicate checks. A separate tentative ORB diagnostic using a blue-background exclusion mask found only **0–16 RANSAC fundamental-matrix inliers per pair**. This is a concrete false accept for the current gate's overall usefulness. Counts cannot yet serve as a universal accept/reject threshold: wide-baseline views and weak texture can also yield few matches, while a shared background can yield misleading matches. `scripts/diagnose_overlap.py` reports the pair counts without changing the gate.

## 23 September 2026 — apple held-out point projection

- `scripts/evaluate_co3d_apple_points.py` uses the **annotated centers of all four input cameras** to fit a similarity transform from the VGGT point-cloud coordinates into CO3D coordinates. It then projects the 6,958 red-filtered points into two photos excluded from model input, frames 1 and 200, using the CO3D camera annotations and a radius-two colored-point renderer. The camera convention follows the [official CO3D annotation format](https://github.com/facebookresearch/co3d/blob/main/co3d/dataset/data_types.py) and [PyTorch3D camera description](https://github.com/facebookresearch/pytorch3d/blob/main/docs/notes/cameras.md); the downloaded mirror omits `intrinsics_format`, so the script assumes legacy `ndc_norm_image_bounds`.
- A **heuristic** red-pixel reference mask yielded projected-mask IoU **0.22976** on frame 1 and **0.35509** on frame 200. Frame 1 has the apple cropped at the top of the image and only 916 projected points in-frame; frame 200 shows a recognizable but hole-filled apple shell with 6,957 projected points. The rendering uses a white background instead of the actual table, so image PSNR/SSIM would be misleading and are not reported. These numbers are a rough visibility diagnostic, not validated segmentation or end-to-end accuracy. Local outputs are ignored under `results/co3d_apple_heldout/`.

## 23 September 2026 — Lego Gaussian detail ablation

- Private Kaggle `veriview3d-gsplat-detail-ablation` version 1 completed in 1295.13 s on a T4, mostly first-use CUDA compilation. It held fixed the four oracle-camera/mask Lego inputs, a 20,000-point visual-hull initialization, 512×512 training, 3,000 Adam steps per variant, and the same eight 800×800 held-out views. The **only within-run variable** was initial Gaussian scale, 0.035 or 0.012. The 0.035 run reports 1265.91 s including compilation; the 0.012 run took 9.20 s with compiled kernels cached. PyTorch peak allocated VRAM 0.062/0.056 GB excludes runtime and compiler memory.

| Initial scale | Held-out PSNR dB | Foreground PSNR dB | SSIM | Silhouette IoU |
|---|---:|---:|---:|---:|
| 0.035 | **18.570** | **14.564** | **0.777** | 0.939 |
| 0.012 | 18.225 | 14.550 | 0.760 | **0.942** |

- The smaller splats yielded a lower last recorded training loss (0.007394 versus 0.010822) but **lower held-out full-frame PSNR and SSIM**. Visual inspection of held-out frame 20 shows sharper outlines than the earlier 256-pixel/500-step trial, alongside severe spiky texture, floaters and wrong details. Neither variant meets a photorealistic target. The earlier trial's corrected 18.642 dB PSNR is descriptive context only: training resolution and step count also changed, so comparison to it does not isolate either factor.
- This points toward a generalization and initialization problem, not simply insufficient pixel resolution or iterations. Densification/pruning, surface constraints, regularization and more overlapping photos are candidate follow-ups; none is proven by this one scene. Local ignored results and evaluations are under `results/gsplat_detail_ablation/`. Reproduce with `python scripts/evaluate_renderings.py data/nerf_lego/heldout results/gsplat_detail_ablation/scale_0_035 --premultiplied-rgb --output results/gsplat_detail_ablation/scale_0_035/evaluation.json` and replace `035` with `012` for the second variant.

## 24 September 2026 — fixed-object, moving-camera NAVI rhino pilot

- Switched to the [official NAVI v1.0 multiview data](https://github.com/google/navi), which describes a fixed object photographed as cameras move. The first scene streamed from the 16 GB archive was `schleich_african_black_rhino/multiview-08-pixel_4xl`. The fetcher selected only 32 scene RGB images, 32 binary masks and annotations while reading about 30 MB of compressed archive. Original photos and derived crops stay out of Git.
- Committed the exact four input IDs **6, 13, 14, 22** and eight held-out IDs **17, 18, 23, 25, 27, 28, 29, 30** before inference (`bbb074f`). We use a custom split, not an official NAVI task. A 1.5× mask-bounding-box square crop at 512 pixels keeps the small object visible; intrinsics were transformed with the crop. Oracle masks are part of preprocessing. A four-mask visual-hull geometry check found 25,392 occupied cells in a 160³ grid, with the annotated origin projected inside every input mask. This validates the camera convention mechanically, not pose quality.
- The private T4 VGGT run compared original cropped background with the same photos composited on white. Both exported **5,721** foreground/confidence-filtered points. Similarity alignment fitted to the **same four annotated input camera centers** gave normalized center RMS **0.05247** with original background and **0.19503** with white background. The original-background point cloud looks like a rhino from multiple preview angles, but is thin, hole-filled and lacks a usable mesh. The white variant appears more distorted. These pose figures are in-sample diagnostics, not held-out camera accuracy.
- A fixed three-pixel-radius point renderer, using the **annotated four input camera centers for similarity alignment** and the eight annotated held-out cameras for projection, scored all eight reserved 512-pixel views:

| VGGT input background | Mean full-frame PSNR | Foreground PSNR | SSIM | Silhouette IoU |
|---|---:|---:|---:|---:|
| Original crop | **14.056 dB** | **8.311 dB** | **0.813** | **0.606** |
| White composite | 9.726 dB | 6.431 dB | 0.615 | 0.280 |

- All four metrics favor the original crop on this object; no radius, mask or view was tuned using the held-outs. The render still has conspicuous point gaps, missing detail, and projected shape errors. The white-composite failure means masking alone is not a reliable cure; it does **not** prove backgrounds generally improve VGGT. White-area dominance can inflate full-frame SSIM, so foreground PSNR and visible results matter. The fixed-radius point renderer is deliberately basic; its scores are not a ceiling for VGGT with a better surface model.
- Private Kaggle kernel: `hasnatkhan010/veriview3d-navi-rhino-four-view-trial`, version 2. Ignored local artifacts: `results/navi_rhino/vggt_kaggle/navi_rhino_vggt_report.json`, two PLYs and previews; `results/navi_rhino/point_heldout/report.json` and eight renders per variant. Reproduce local scoring with `python scripts/evaluate_navi_points.py`. The known-camera Gaussian job is recorded separately when its held-out evaluation finishes.

### Four-mask silhouette and camera diagnostic

- Before this local evaluation, the 128³ grid bounds (±1.5 in each normalized object coordinate), eight frozen references, four source masks and fixed 5×5 projected-voxel dilation were taken from the existing Lego hull baseline. Every branch uses the same grid and oracle source masks; estimated-camera branches additionally use a similarity fit to **all four annotated input camera centers**. The eight held-out cameras/masks are used only for scoring.

| Input camera branch | Surviving voxels | Mean eight-view silhouette IoU |
|---|---:|---:|
| Annotated poses and intrinsics | 12,949 | **0.78288** |
| VGGT original background, predicted intrinsics | 12,390 | 0.60287 |
| VGGT white background, predicted intrinsics | 21,775 | 0.28740 |
| VGGT original poses, substituted annotated intrinsics | 5,144 | 0.25030 |
| VGGT white poses, substituted annotated intrinsics | 689 | 0.07660 |

- The annotation branch is a four-silhouette oracle baseline, **not ground-truth 3D geometry**: a visual hull can include unseen concavities and the rasterizer is approximate. Both VGGT camera branches score lower, showing substantial pose/intrinsic sensitivity on this scene despite oracle alignment. The intrinsics substitutions are not independent focal-length experiments: the cropped photos have strongly off-center annotated principal points (input horizontal centers about 149–405 px), while VGGT predicts centered principal points at 259 px in 518-pixel images. Its poses may compensate for that mismatch. Replacing the whole intrinsic matrices while keeping poses fixed can therefore break a jointly estimated solution; no claim that calibrated intrinsics inherently worsen reconstruction follows.
- The overlays visibly show false-positive hull regions (red) and missed silhouette regions (blue), including substantial missing legs. This is a single-scene geometric diagnostic and does not prove superiority for real phone photos. Reproduce with `python scripts/evaluate_navi_hull.py --resolution 128`; full ignored report and overlays are in `results/navi_rhino/visual_hull_128/`.

### Known-camera Gaussian appearance on eight unseen real views

- Private Kaggle `hasnatkhan010/veriview3d-navi-rhino-oracle-gsplat` version 1 completed on a Tesla T4. It initialized 20,000 fixed-count Gaussians from 25,392 cells surviving a 160³ **annotated-camera/mask** visual hull, then fit the four 512-pixel source photos for 3,000 Adam steps. The 500- and 3,000-step checkpoints were specified before training. All eight frozen held-out photos were excluded from fitting; their **annotated cameras** were used to render outputs for evaluation. This is an oracle-assisted upper bound, not an end-to-end four-phone-photo result.

| Checkpoint | Mean full-frame PSNR | Foreground PSNR | SSIM | Silhouette IoU |
|---|---:|---:|---:|---:|
| 500 steps | 19.345 dB | 17.845 dB | 0.889 | 0.867 |
| 3,000 steps | **19.376 dB** | **17.963 dB** | **0.889** | **0.878** |

- On the same four inputs and setup, 2,500 extra steps lowered the last training-view loss from 0.01327 to 0.00805, but improved mean held-out full-frame PSNR by only **0.080 dB** and silhouette IoU by **0.011**; foreground PSNR fell slightly. The step-3,000 PSNR ranges from **15.249 dB** to **24.303 dB** across views. Inspecting rear and front held-outs shows a recognizable rhino and better detail than step 500, with soft surfaces, wrong leg details, shiny spikes/floaters and shape errors. This is not photorealistic and does not establish a complete or editable mesh.
- The run took **1264.67 s** total; its recorded 500-step checkpoint time of 1235.61 s includes first-use CUDA compilation, while the subsequent 2,500 steps and rendering added 17.54 s to the 3,000-step checkpoint time. The recorded **0.067 GB peak is PyTorch allocated tensor memory only**, not total compiler, process or GPU memory. The colored-point baseline and Gaussian run have different camera and initialization oracles; their score gap is descriptive, not a controlled architecture-only comparison.
- Local ignored artifacts: `results/navi_rhino/gsplat_kaggle/navi_rhino_gsplat_report.json`, `evaluation.json`, 16 held-out renders and checkpoint. Reproduce the eight-view scoring with `python scripts/evaluate_navi_gsplat.py`. The next controlled gate is Gaussian fitting with VGGT-estimated cameras and the same four photos, masks, image size and 3,000-step budget; input-center alignment would remain an oracle gauge for evaluating held-out views.
- `scripts/export_gaussian_centers.py` exported 14,501 centers at opacity ≥0.1 from the 20,000-Gaussian oracle checkpoint for rotation in the existing local PLY viewer. Its three-angle point preview is sparse and visibly unlike the smoother Gaussian rendered images because it discards splat scale, orientation and alpha blending. The center cloud is a debug artifact, **not** the final rotatable appearance asset or a geometry-quality metric.

### Estimated-camera Gaussian preflight and run status

- Chose the **original-background VGGT** variant based on the earlier four-camera and point-rendering pilot; this choice is part of development, so the rhino remains a development object, not an untouched test object. The derived VGGT report/PLY were uploaded to a separate **private** Kaggle dataset `hasnatkhan010/veriview3d-navi-rhino-vggt-v1` (verified `isPrivate: true`). No source photos were included in that derived dataset.
- Before GPU fitting, a 160³ visual-hull preflight in VGGT's own coordinates used the 1st–99th percentile PLY bounds expanded by 35%, the four predicted input poses/intrinsics, and four annotated source masks. It found **306,389** surviving cells versus **25,392** in the annotated-camera 160³ hull. The coordinate boxes differ, so cell counts are not directly comparable as physical volume; the oversized estimated hull nevertheless flags a possible floater risk. A four-input-center Sim(3) gauge changed sample camera coordinates by at most **1.9×10⁻⁷** after the corresponding scale, verifying the alignment implementation.
- Projecting that exact estimated-camera initialization hull into the eight reserved annotated views with the fixed 5×5 rasterizer gave mean silhouette IoU **0.59225**. An example overlay has a large false-positive region beside the rhino and missed parts of its back/legs. This is an approximate mask diagnostic, not the Gaussian fit result; the latter may learn to hide excess voxels or produce different artifacts. Full ignored overlays and score are at `results/navi_rhino/estimated_hull_preflight_160/`.
- The estimated-camera Gaussian job keeps 20,000 Gaussians, 512-pixel images, the same loss/optimizer, and 500/3,000 steps. Relative training poses and intrinsics come from VGGT; four **annotated input centers** fix the global gauge/scale, annotated input masks guide initialization/loss, and annotated held-out cameras render the eight reserved predictions. Camera errors change the initial visual hull too, so this is a combined pose/intrinsics/initialization comparison with the known-camera run.
- Private Kaggle `hasnatkhan010/veriview3d-navi-rhino-vggt-camera-gsplat` version 1 stopped before training because the runner expected 4×4 VGGT camera matrices, while VGGT exported valid 3×4 matrices. Version 2 corrected the shape check and completed. This failed setup attempt is retained in the record.

### Estimated-camera Gaussian result and local appearance viewer

- Version 2 completed on a Tesla T4 in **1339.24 s**, including first-use CUDA compilation. Its 500-step timestamp was 1308.40 s and its 3,000-step timestamp 1326.44 s. The **0.070 GB** peak is PyTorch allocated memory only; it excludes compiler and process memory. The 160³ VGGT-camera hull yielded 306,389 candidate cells, from which 20,000 fixed-count Gaussians were initialized.
- All eight reserved views were scored by the same `scripts/evaluate_navi_gsplat.py` program. With the corrected gsplat alpha compositing described below, at 500 steps mean full-frame PSNR was **13.894 dB**, foreground PSNR **10.473 dB**, SSIM **0.835**, silhouette IoU **0.615**. At 3,000 steps they were **13.827 dB**, **10.298 dB**, **0.828**, **0.616**. The matched 3,000-step annotated-camera pipeline gave 19.376 dB, 17.963 dB, 0.889 and 0.878. This is a combined camera/intrinsics/initialization contrast with oracle masks and four-center gauge in both branches, not a pure pose ablation.
- Frame 29 visually retains a recognizable rhino but has duplicated lower head/leg structure, displaced outline and softer texture than the annotated-camera branch. Training loss fell from 0.018044 to 0.009535 across checkpoints while held-out image quality slightly worsened. One object and eight neighboring views cannot establish a general failure rate. The poor result makes camera calibration and cross-view consistency the main engineering gate before claiming a useful four-photo pipeline.
- Exported both 20,000-Gaussian checkpoints to 640,000-byte `.splat` appearance assets using `scripts/export_gaussian_splat.py`. A pinned MIT WebGL viewer fetched by `scripts/fetch_splat_viewer.py` rotated the known-camera asset in a local Chrome smoke test. These are blended appearance assets, not polygon meshes or evidence of correct unseen geometry. All photos, checkpoints, splats and screenshots remain ignored under local `data/` and `results/`.

### Camera-centered crop negative result

- Following the pre-run specification in `CAMERA_CROP_ABLATION.md` (commit `689ca9d`), a new private four-input-only NAVI dataset and T4 VGGT job compared principal-point-centered crops against the existing object-centered crops. The same four source photos, natural backgrounds, VGGT checkpoint, point filter, and eight reserved evaluation silhouettes were used. The new crop used annotated principal points and masks, so it is an oracle preprocessing diagnostic.
- In-sample four-input-center Sim(3) RMS changed from **0.05247** to **0.06968** (worse), while mean camera-forward error changed from **7.197°** to **2.750°** (better). The fixed 128³ visual-hull held-out mean IoU changed from **0.60287** to **0.55115** (worse). The new variant exported 4,406 filtered points versus 5,721. A better orientation fit did not translate into better held-out shape on this object.
- Under the frozen gate, no new Gaussian run is justified from these cameras. Four input crops only were mounted for VGGT; evaluation masks were used locally afterward. The private outputs and per-view overlays are ignored under `results/navi_rhino/principal_vggt_kaggle/` and `results/navi_rhino/visual_hull_128/principal_crop_estimated_intrinsics/`.

### Gaussian density and generative-mesh blur diagnostics

- A controlled known-camera gsplat density run grew from 20,000 to 28,069 Gaussians using the same four training photos and eight held-out views. It raised held-out foreground detail contrast on all eight views and corrected foreground PSNR from **17.963** to **18.038 dB**, but reduced corrected full-frame PSNR from **19.376** to **19.045 dB**, SSIM from **0.889** to **0.881**, and silhouette IoU from **0.878** to **0.870**. Wispy/spiky edges remain. See `RENDERER_DETAIL_ABLATION.md` for the frozen gate and full method. This is a mixed result, not a completed blur fix. A local rotatable `.splat` is served at `/demo/rhino-densified`.
- An input-only four-view Hunyuan3D-2mv pilot produced a visually crisper but untextured rhino GLB. The first private Kaggle kernel failed *after* exporting because of a report-only `trimesh` argument error; the GLB was recovered. A corrected second run completed in **438.2 s** total on a T4, with **5.684 GB** peak PyTorch allocated VRAM. Local inspection finds **376,028 vertices**, **752,060 faces**, **9 components** and a **nonwatertight** surface. A similarity fit committed before scoring used only four input silhouettes and reached **0.69518** input IoU; frozen eight-view point-raster silhouette IoU was **0.66508**. This falls short of a high-fidelity shape claim. The local viewer `/demo/rhino-mesh` uses the ignored GLB; see `MESH_BASELINE.md`.
- Frozen input-only vertex-color projection colored **70.493%** of mesh vertices, but rotating the GLB revealed broad pale gaps and abrupt seams. The plain untextured mesh remains the viewer default. The colored GLB is an ignored negative artifact under `results/navi_rhino/mesh_color_pilot/`; four source photos only were used.

### Three-category public-scene input overlap

- Reused fixed four- and five-view selections from the earlier synthetic viewpoint-policy study for **drums, ficus and ship**. The frozen new protocol and an input-only private Kaggle package are in `SYNTHETIC_CAMERA_TRANSFER.md` and `benchmarks/synthetic_camera_transfer_v1.json`; all eight held-out frames per scene are excluded from the package.
- A foreground-masked ORB/RANSAC diagnostic measured mean four-view pair inliers **9.50, 1.83 and 5.50** respectively. Under an exploratory eight-inlier edge rule, four-view graphs had **1, 3 and 2 components**. Their previously chosen fifth views changed the counts to **1, 4 and 2**: none repaired an existing disconnection. This is a feature-overlap diagnostic, not proof of 3D reconstruction failure or a validated retake threshold.
- Initial VGGT submission was delayed because Kaggle CLI 2.2.4 returned HTTP 404 even for status checks on a prior kernel on 24 September 2026. Access recovered later that day; the completed camera-estimation results are recorded below.
- A clearly labeled retrospective audit of cached non-held-out fifth-photo candidates found no candidate that reduced the four-view component count under the same exploratory ORB rule (8/7/7 candidates for drums/ficus/ship). A second, masked-SIFT diagnostic gave four-view component counts **1/4/2** and five-view counts **1/5/2**, consistent with the qualitative ORB finding that the fixed fifth did not repair the weak ficus or ship graph. Both diagnostics are method- and candidate-set-dependent; they do not prove 3D reconstruction impossibility.
- The prior **known-camera/mask** visual-hull study on these same fixed selections did show five-view held-out silhouette gains: drums **+0.03064**, ficus **+0.03332**, ship **+0.01086** IoU. That contrast prevents a mistaken claim that sparse ORB/SIFT matches make the fifth photo useless: camera recovery and silhouette constraints are different mechanisms. The phone pipeline must obtain reliable poses before expecting those oracle hull gains.
- Kaggle API access recovered later on 24 September 2026. Verified private dataset `hasnatkhan010/veriview3d-synthetic-camera-transfer-v1` held exactly 12 input PNGs and a manifest, with no reserved views. Private kernel `hasnatkhan010/veriview3d-three-scene-camera-transfer` version 1 completed on a Tesla T4 in **60.85 s** total script time. All three scene rows were `ok`: drums/ficus/ship normalized **four-input-center** RMS after input-center Sim(3) were **0.00316/0.04963/0.00805**; mean input-forward errors were **0.180°/3.268°/0.592°**. Per-scene inference took **3.47/1.70/1.71 s**, and peak PyTorch allocated VRAM was about **7.87 GB**. These are in-sample camera diagnostics using four annotated input centers for gauge, not held-out 3D scores. The next gate is frozen eight-view reconstruction with these estimated cameras. Full ignored output: `results/synthetic_camera_transfer/gpu_v1/synthetic_camera_transfer_report.json`.
- The separately committed `benchmarks/synthetic_estimated_hull_v1.json` froze a 96³ four-mask visual-hull comparison before scoring held-out images. The new script reproduced the prior annotated-camera eight-view per-scene scores exactly. With VGGT input poses/intrinsics, drums fell **0.71268→0.70157**, ficus **0.63321→0.43014**, and ship **0.94725→0.93687** mean held-out silhouette IoU. All eight views in every scene were lower than the annotated-camera counterpart. The estimated ficus hull had 11,695 surviving cells versus 8,044 annotated, and its overlays show both excess and missed regions. This is a combined estimated-pose/intrinsics effect with **oracle four input masks and center-gauge alignment**, not an end-to-end reconstruction.
- A clearly **post hoc** diagnostic replaced only the estimated input focal lengths with annotated focal lengths. Ficus improved to **0.46737**, still **0.16584** IoU below its annotated-camera hull. Drums and ship reached **0.70267** and **0.93697**. This suggests ficus's focal error contributes but does not fully explain the loss under this geometry proxy. Reports and overlays remain ignored under `results/synthetic_camera_transfer/estimated_hull_v1/` and `estimated_hull_gt_focal_v1/`; the script checks the camera convention and reproduces the original input pose diagnostic.

### Gaussian render encoding correction

- The gsplat runners store the rasterizer's **premultiplied** RGB beside alpha. The earlier general evaluator treated those PNGs as straight-alpha and multiplied edge RGB by alpha a second time. A new dedicated evaluator composites gsplat RGB as `RGB + (1 − alpha)`, with a synthetic half-transparent-pixel test. The unchanged NAVI rhino PNGs were re-scored at both checkpoints for annotated, VGGT and densified branches. Corrected values replace the main tables above; earlier 3,000-step full-frame PSNRs of 19.182/13.804 dB are now **19.376/13.827 dB**. The Lego 500-step trial changed from 18.572 to **18.642 dB**; its 3,000-step scale-0.035/0.012 variants changed from 18.486/18.117 to **18.570/18.225 dB**. Silhouette IoU is unchanged. The known versus estimated gap, blur and mixed density conclusion remain.

### Matched synthetic Gaussian appearance result

- The separately committed `benchmarks/synthetic_appearance_transfer_v1.json` fixed three scenes, four training images each, eight local held-out images each, two input-camera variants, 160³ hull, 20,000 initial Gaussians, 512-pixel training, 800-pixel rendering, seed 42 and 3,000 steps. The private Kaggle training job mounted **no held-out RGB or masks**; it used a verified-private derived-camera JSON dataset for evaluation poses and four-input VGGT estimates. All six variants completed on a Tesla T4 in **1,407.68 s** total, dominated by first-use CUDA compilation in the first fit. The reported 0.058–0.067 GB peak is PyTorch allocated tensor memory only.
- Locally scored eight-view, corrected white-composited full-frame PSNR for annotated versus VGGT input cameras was **17.613→16.747 dB** (drums), **19.756→14.476 dB** (ficus), and **16.645→14.794 dB** (ship). Silhouette IoU was **0.851→0.804**, **0.713→0.438**, and **0.960→0.927**. Every one of the 24 paired held-out views lost both PSNR and IoU. The matched design keeps four photos, masks, optimizer, steps, Gaussian count and seed fixed, but camera estimates also alter the initial hull; it measures a combined camera/intrinsics/initialization effect.
- All-eight-view sheets under ignored `results/synthetic_appearance_transfer/gpu_v1/` show a substantially enlarged/distorted ficus in the estimated branch. Even with annotated cameras, ship water/rigging and drums cymbals/stands remain soft or smeared. High ship silhouette IoU coexists with low texture fidelity. This is a multi-category synthetic negative result, not a complete 3D product or a real-phone generalization claim. Reproduce the local score with `python scripts/evaluate_synthetic_appearance_transfer.py` and the visual sheets with `python scripts/visualize_synthetic_appearance_transfer.py`.
- A later **post hoc, input-only** leave-one-mask-out visual-hull consistency probe ranked ficus's source-view self-consistency (**0.55982 IoU**) above drums (**0.52193**), despite ficus's much larger held-out PSNR loss; ship scored **0.76300**. It used VGGT input cameras and source alpha masks only, with no annotated centers or reserved images. The result rejects that simple self-consistency score as an already-validated capture gate. Method and limits are in `SYNTHETIC_CAMERA_TRANSFER.md`; ignored details are in `results/synthetic_camera_transfer/input_consistency_posthoc.json`.

### Additional three-scene camera and hull replication

- Before the new camera job or reserved-view scoring, `benchmarks/synthetic_camera_extension_v1.json` fixed chair, hotdog and mic inputs, the eight reserved IDs and hull rasterization. These scenes were used for earlier viewpoint-policy development, so this is **exploratory replication**, not an untouched final test. The private input dataset was verified `isPrivate: true` and lists exactly 12 input PNGs plus a manifest. Private Kaggle T4 kernel `hasnatkhan010/veriview3d-three-scene-camera-extension` version 1 completed without mounting reserved images.
- Four-input-center normalized RMS was **0.00622 chair, 0.00602 hotdog, 0.04139 mic**; average input-forward errors were **0.316°/0.265°/2.418°**. These use annotated input centers for an in-sample Sim(3) and do not measure held-out geometry. The local hull evaluator recomputed the deterministic fixed-four selection, checked camera projection conventions and reproduced the GPU input fits before scoring all eight reserved masks per scene.
- Held-out annotated→estimated input-camera hull IoU was **0.86892→0.85224 chair, 0.96340→0.89325 hotdog, 0.81669→0.45986 mic**. All **24 paired reserved views** declined. Masked-ORB mean four-input pair inliers were **12.83/11.00/4.33** and eight-inlier graph component counts were **1/1/2**. Mic is weak on both, but hotdog loses **0.07015** IoU despite an excellent in-sample pose fit, so this does not validate a quality gate. Full method and reproduction commands are in `SYNTHETIC_CAMERA_EXTENSION.md`; data and per-view reports remain ignored/private.

### CO3D apple eight-view real-photo point check

- `benchmarks/co3d_apple_eight_view_v1.json` committed four existing input IDs and eight reserved IDs before the six additional photos were downloaded or scored. It reuses the original 6,958-point VGGT cloud without retraining. The frozen mirror revision, scene, inputs and point count were checked against the original GPU report.
- Across the eight reserved annotated cameras, in-frame projected points ranged from **916 to 6,958**. The original red-pixel mask heuristic gave a descriptive IoU range of **0.22976–0.46996**, mean **0.37781**. Frames 1 and 20 clipped most of the cloud. Visual inspection of all eight references and projections finds a recognizable but hole-filled apple; it is not a complete 3D surface.
- The mirror did not provide official foreground masks for this local subset. The color threshold is unvalidated and these numbers are **not official CO3D silhouette scores**. Four annotated input centers supply Sim(3) alignment and annotated reserved cameras supply projection. Full report, local contact sheet and limitations are in `CO3D_APPLE_EXTENSION.md` and ignored `results/co3d_apple_eight_view/`.

### Fifth-photo camera and hull follow-up

- `benchmarks/synthetic_fifth_camera_v1.json` froze pre-existing fixed-five IDs for drums/ficus/ship and the original eight reserved IDs before the new GPU run. The scenes were chosen **after** seeing their four-photo failures, so this is a hypothesis-driven follow-up. The verified-private dataset held 15 input PNGs plus a manifest and no reserved images. The five-photo VGGT T4 job completed in **72.36 s** total. It fitted Sim(3) to only the first four annotated input centers, identical gauge information to the four-photo run; the fifth annotated center was excluded from fitting.
- The fixed-grid five-photo known-camera hull exactly reproduced prior mean IoUs **0.74332/0.66653/0.95811**. Five-photo estimated-camera hull IoUs were **0.73418 drums, 0.45360 ficus, 0.93021 ship**, versus four-photo estimated values **0.70157/0.43014/0.93687**. Estimated gains were **+0.03261/+0.02346/−0.00666**; all-eight-view paired improvements occurred in **8/4/1** views respectively. In contrast, known-camera fifth-photo hulls improved **8/7/8** views. Ficus still has a **0.21293** gap to its five-photo known-camera control, and ship worsens despite a better first-four input pose fit. Ship's large water/base silhouette dominates its score and says little about thin rigging detail. Thus a fifth photo is not a guaranteed remedy for camera errors. Full protocol and results are in `FIFTH_PHOTO_CAMERA_TEST.md`; raw reports and overlays remain ignored.

### Synthetic alpha-background camera ablation

- `benchmarks/synthetic_background_camera_v1.json` froze black and white alpha-composited variants on the original four inputs before the new private T4 job. The old raw RGBA-to-RGB conversion is the baseline. The job mounted only the original 12-input dataset and completed both variants for drums/ficus/ship in **74.60 s**. The anticipated report filename was corrected in the two scoring specs after inference but before reserved-view scoring; no metric or input rule changed.
- Estimated-camera eight-view hull IoU for **raw / alpha-black / alpha-white** was **0.70157 / 0.44751 / 0.69717** drums, **0.43014 / 0.39349 / 0.41096** ficus, and **0.93687 / 0.78202 / 0.80305** ship. The predeclared white-minus-raw contrast was negative in all three scenes, scene-balanced **−0.05247**. Ficus's four-input-center RMS improved **0.04963→0.02599** under white compositing while its held-out hull worsened, another failure of that in-sample metric as a quality gate. All per-view outcomes and caveats are in `SYNTHETIC_BACKGROUND_ABLATION.md`.
- A **post hoc oracle-focal** substitution in the white branch raised ficus to **0.57887** and ship to **0.94082** IoU (drums **0.69841**). White predicted focal lengths at VGGT scale were **583.28/637.53 px** for ficus/ship versus **719.44 px** annotated. This implicates intrinsic error in this specific hull diagnostic but does not supply a calibrated phone solution. It motivates a separately evaluated calibrated-intrinsics experiment.

### Reflective Materials camera and focal stress test

- Before fetching images or running the new camera job, commit `58de838` froze the previously unused NeRF Synthetic Materials scene, four fixed-orbit inputs **90/1/41/76**, eight reserved views **10/20/30/40/50/60/70/80**, raw-versus-white primary contrast and preselected exact/±10% oracle-focal diagnostics. Commit `d5cb493` froze the two matching hull specs before any reserved-view scoring. The source is pinned to `ba2938ee53ed123b179e1fc1b1adad58ae83c97e`. This is a single reflective multi-object synthetic scene, not an independent real-object test.
- The verified-private four-input dataset contained no reserved view. Private Kaggle kernel `hasnatkhan010/veriview3d-materials-camera-stress` version 1 completed both VGGT variants on a Tesla T4 in **67.03 s** total. Four-input-center normalized RMS was **0.00602 raw** versus **0.02246 white**; mean forward error **0.326°→1.538°** and predicted horizontal focal **788.96→644.15 px** at 518-pixel scale, versus annotated **809.38 px**. These in-sample camera figures use annotated input centers for alignment and are not held-out quality scores.
- The 96³ annotated-camera mask hull scored **0.79164** mean IoU on all eight reserved views. Raw estimated cameras scored **0.76064**, while white-composited cameras scored **0.54239**: **−0.21825** primary contrast, with **0/8** views improving. The white hull retained **39,901** voxels versus **26,839** raw and shows broad false-positive regions in view 60; the annotated hull had **25,738** voxels. This is a silhouette proxy with oracle four input masks and annotated held-out evaluation cameras, not a geometry or appearance guarantee.
- With predicted poses fixed, exact annotated focal raised raw to **0.77666** and white to **0.66626** IoU. Preselected white 0.9×/1.1× focal gave **0.62744/0.61542**. Thus focal error is consistent with part of the white regression, but even exact focal leaves white **0.09438** below unmodified raw. No student-phone focal was measured, and this does not validate calibration. Full protocol, per-view deltas, limitations and reproduction are in `SYNTHETIC_MATERIALS_STRESS.md`; input images and detailed reports remain ignored/private.

### Official NAVI scan geometry check

- Commit `0d06fc6` froze the registered-scan source, existing generated GLB and four-input-only alignment hashes, frame sanity gate, two surface sampling seeds, 50,000 points per mesh and 1%/2% reference-diagonal thresholds **before distance scoring**. The official scan OBJ was streamed into ignored local storage with SHA-256 `4decf4d5fe5ae90d1acd0d2da6ef8985b081285e64263148eff71bff684dc043`. No ICP, scan-based alignment or held-out-view retuning was used.
- The official scan's point projection into the four annotated input masks scored **0.82562** mean IoU, above the frozen **0.5** frame sanity gate. The fixed four-photo generated GLB then scored mean generated→scan / scan→generated nearest-surface distances **0.024087 / 0.031852** of the scan bounding-box diagonal (bidirectional mean **0.027969**). At **1%** diagonal, precision/recall/F-score were **0.30514/0.24828/0.27379**; at **2%**, **0.51270/0.42066/0.46214**. Surface sampling and the scan itself are approximations/reference oracles, so these are one-object development measurements, not an end-to-end phone or all-category quality score. Protocol, evaluator and caveats are in `NAVI_SCAN_GEOMETRY.md`.

### Second NAVI real-object camera transfer

- Commit `232ab07` froze selection and crop rules before the new source-order scene was extracted; commit `c092685` froze the paperweight object, exact four input IDs **0/11/15/13**, eight reserved IDs **10/12/4/7/9/2/19/18**, source annotation checksum and scoring settings before GPU inference or reserved-view scoring. The first non-rhino multiview scene in the official archive was `paper_weight_flowers_showpiece/multiview-02-pixel_6pro` with 20 images/masks. This is a source-order exploratory transfer object, not an untouched final test category.
- The private Kaggle dataset was verified `isPrivate: true` and listed exactly four input RGB PNGs plus a manifest, no reserved photos/cameras. The private T4 VGGT kernel version 1 completed in **63.05 s** total, including **3.01 s** inference after setup. In-sample four-input-center normalized RMS was **0.06408** and mean forward error **5.23°**. Kaggle assigned a longer title-derived kernel slug than initially requested; commit `79097b9` corrected only that link before report download or reserved scoring.
- The 128³ four-mask visual hull scored **0.90852** mean IoU across eight reserved views with annotated input cameras and **0.73275** with VGGT input cameras, a **−0.17577** loss; all **8/8** views declined. Surviving voxels were **24,582** and **16,109** respectively. In heldout view 18, the estimated hull misses a broad object region on the right. Both branches still use oracle input masks and annotated input-center alignment, and the estimated cameras change the hull initialization. This is a combined camera/intrinsics/initialization diagnostic, not appearance or an end-to-end phone result. Full protocol, per-view deltas and reproduction are in `NAVI_SECOND_BENCHMARK.md`; media and outputs remain ignored/private.

### Paperweight focal-only oracle intervention

- Commit `2828ef8` froze exact annotated focal and 0.9×/1.1× sensitivity interventions **before** those reserved views were rescored. The scorer first reproduced the predicted-focal baseline **0.73275** and annotated-camera control **0.90852** exactly. Mean predicted versus annotated input horizontal focal at the 518-pixel VGGT scale was **764.109 vs 666.214 px**.
- The predeclared exact-focal branch reached **0.74369** heldout IoU, only **+0.01094** above predicted focal and still **0.16483** below the annotated-camera control. It improved **5/8** views. Preselected 0.9×/1.1× focal scored **0.70823/0.73919**; neither closed the gap. This is a post hoc oracle diagnostic on one real object, with VGGT poses and principal points fixed and oracle masks/center alignment retained. A summary-script filename mismatch for the exact-factor report was corrected after scoring; no score was changed. Details and all per-view outcomes are in `NAVI_PAPERWEIGHT_FOCAL.md`.


## 26 September: third NAVI appearance and photo-only integration

- Frozen three-arm appearance version 1 completed on T4. Primary eight-view full-frame PSNR: annotated/shared 21.33685, estimated/shared 20.19366, estimated/own 20.24970 dB. Foreground PSNR: 16.37155, 12.22339, 12.27533 dB. Both estimated arms improved zero of eight foreground/SSIM/IoU scores. Independent saved-pixel audit passed all 48 renders. See NAVI_THIRD_APPEARANCE.md and committed evidence. This invalidates transferring the earlier silhouette-hull success to appearance.
- Photo/box-only integration version 1 completed in 1333.881 seconds. SAM2 masks and VGGT camera/depth predictions drove bounds, hull and Gaussian training without reference masks/cameras during inference. All 16 artifact hashes and reconstructed initialization were checked. 325241 hull voxels, 20000 Gaussians, 640000-byte splat. Four training fits near 31 dB are not unseen-view scores. Rotation exposes warped surfaces and blur. See CAPTURE_RECONSTRUCTION.md.
- Initial exact re-export check failed across Torch 2.10 and 2.14: tied priority order differs and exponentiated scales differ by one float32 ULP; canonical centers/RGBA/rotations are exact. Original GPU hashes remain checked. The validator bounds scale differences to two ULPs and records the discrepancy explicitly.
- Viewer orbit testing found the fixed distance incompatible with normalized photo-only coordinates. Served navigation now reads a bounded object-distance setting; original downloaded MIT source remains unchanged. The actual model stays visible during turning. The version-1 CPU initialization memory row inherits the preceding camera/depth peak; UI and method notes disclose this reporting limitation.
- Surface initialization follow-up completed on the same studied object with known cameras. It tests volume-average, boundary-average and boundary/front-visible colors. A pre-result addendum corrects inherited camera-study descriptions; training and original hashes are unchanged. Volume/surface-average/surface-visible PSNR: 21.32614/20.83817/20.67948 dB. Both candidates lost mean quality; all 48 saved renders passed independent pixel rescore. Retain volume initialization. It cannot count as blind generalization or a phone gate.

## 26 September 2026: input intrinsics appearance diagnostic

Frozen three-arm, same initialization and estimated poses: annotated intrinsic matrices recovered +0.49381 dB full-frame and +2.57349 dB foreground PSNR, with all eight foreground/IoU views improving. SSIM worsened in seven of eight and the annotated control still leads. All 48 render hashes and independent pixel rescores passed; actual browser loaded all 48 selections. Explicit oracle assistance and already studied development object; no phone-only improvement or final quality pass. See `NAVI_THIRD_INTRINSICS.md`.

## 26 September 2026: photo-only reserved-view audit

Unchanged integrated checkpoint rendered at all eight reserved cameras after a single Sim(3) fit only to four annotated input centers. No heldout RGB/masks on GPU, no retraining, no parameter changes. All eight render hashes and independent pixel rescores passed. Means: 20.57340 full-frame PSNR, 12.43879 foreground PSNR, 0.89648 SSIM, 0.84331 IoU. Actual browser loaded all eight comparisons. The ~31 dB training fits do not transfer to fine unseen hardware or shape; explicit annotated evaluation assistance and quality gate remains open. See `PHOTO_ONLY_RESERVED.md`.


## 2026-09-26 — Predicted-depth initialization V2

Three frozen 20,000-Gaussian variants completed on a private T4 job. Input-only V1 feasibility failure preserved; V2 uses predeclared per-input foreground confidence medians. Independent 48-render/24-mean audit passed. Depth-average improved primary mean PSNR by 0.16716 dB over the contemporaneous hull control; source-photo colors reduced foreground PSNR. All eight views still show blur/warped hardware; no production default changed. All browser combinations and three rotating assets verified. See PHOTO_ONLY_DEPTH.md and evidence/photo_only_depth_*_v2_2026-09-26.json.


## 2026-09-26 — Five-photo integrated paperweight

Second public object, five full RGB/manual-box inputs, no annotated inference cameras or masks. Saved 20k Gaussian asset and 19 files passed local consistency checks; all five browser selections and rotation verified. Actual masks and model are fragmented and lose body shape. Functionality pass, visual-quality failure; no five-versus-four benefit or unseen-view quality claim. See FIVE_PHOTO_PAPERWEIGHT.md.
