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
- Eight other train views (10, 20, 30, 40, 50, 60, 70, 80) were downloaded locally but have not yet been used for quality evaluation.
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

## Pending — Gaussian-splatting appearance feasibility

- `kaggle/gsplat_probe/` tests whether `gsplat==1.3.0` can render and backpropagate on the available Kaggle T4 environment. Version 1 failed during a 19-job CUDA compilation when a compiler process was killed (exit 137), consistent with host RAM exhaustion. Version 2 limits compilation to one job and T4 compute capability 7.5 and has been submitted privately. No rendering success claim is made while it is running.
- `kaggle/gsplat_lego_trial/` is a prepared 500-step, four-view Gaussian-fitting trial using ground-truth synthetic cameras and masks. It has **not** been executed or scored yet. Its purpose is to test appearance optimization separately from the known camera-estimation limitation.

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
