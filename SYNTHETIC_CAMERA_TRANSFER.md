# Three-category camera transfer pilot

This experiment reuses the previously frozen fixed four-view choices from the six-scene NeRF Synthetic viewpoint-policy study. It tests the camera stage on three visually different objects: drums, ficus and ship. They are synthetic and may not predict phone-photo performance. The 12 source images are packaged into a **private** Kaggle dataset; eight reserved views per scene are excluded from inference.

The selection IDs, source revision, model and input-only pose measures are fixed in `benchmarks/synthetic_camera_transfer_v1.json` before GPU inference. The existing fixed-view selection study chose those IDs without seeing this camera-estimation result. VGGT takes the four original RGBA files converted to RGB, using the same source commit and pretrained model as the NAVI pilot. A Sim(3) fitted to each scene's **four annotated input camera centers** fixes gauge; report normalized center RMS and camera-forward angular error on those same four views. These measures are in-sample and cannot demonstrate held-out accuracy. Record runtime, GPU and allocated VRAM, and report every scene including errors. Do not select the best-looking object as the result.

After this camera diagnostic, evaluate a separately frozen held-out silhouette or rendering method before claiming that camera transfer improves 3D reconstruction. The original NeRF Synthetic dataset, mirror terms and generated output rights must be verified before sharing images or assets. Keep media and model weights outside Git.

Before the GPU run, record a separate input-only overlap diagnostic: ORB features are detected inside an eroded alpha mask in each of the same four images; Lowe-ratio matches and fundamental-matrix RANSAC inliers are counted for all six pairs per scene. This is descriptive evidence about image overlap, not a quality threshold or pose error measure. No reserved images enter the calculation.

The earlier fixed-five-view policy also selected a fifth frame per scene, frozen in the benchmark JSON. Apply the exact same overlap diagnostic to its four new pairs. Report whether that frame connects to at least one earlier view with eight or more inliers, while clearly labeling eight as an exploratory graph threshold rather than a validated capture decision rule.

## Local input-overlap result

The frozen masked-ORB diagnostic completed without using any held-out images:

| Scene | Mean inliers across four-view pairs | Four-view graph components | Fifth frame | Inliers to the four earlier views | Five-view graph components |
|---|---:|---:|---:|---|---:|
| Drums | 9.50 | 1 | 3 | 7, 11, 7, 10 | 1 |
| Ficus | 1.83 | 3 | 71 | 7, 7, 0, 0 | 4 |
| Ship | 5.50 | 2 | 89 | 9, 7, 7, 8 | 2 |

An edge requires at least eight RANSAC inliers for this **exploratory** graph. On ficus, the fixed fifth view has no such connection; on ship it attaches to an already connected group but leaves another frame isolated. Thus a fifth photograph did not repair the measured connectivity here. This does **not** prove those images cannot support a neural 3D model: ORB may miss usable signals, the threshold is not calibrated, and these synthetic views were selected for angular coverage rather than feature overlap. The full six-pair and fifth-pair counts are in ignored `results/synthetic_camera_transfer/input_overlap.json` and reproduce with `python scripts/measure_synthetic_input_overlap.py`.

On 24 September 2026, Kaggle CLI 2.2.4 initially returned HTTP 404 for both a new private dataset upload and the status of an earlier existing kernel. Access later recovered. The private dataset `hasnatkhan010/veriview3d-synthetic-camera-transfer-v1` was created and verified `isPrivate: true`, with only 12 input PNGs and the manifest. Kernel `hasnatkhan010/veriview3d-three-scene-camera-transfer` version 1 completed; its report is checked below. The local overlap result stands independently.

## Four-input VGGT camera diagnostic

The private T4 run used the exact four frozen images per scene and no reserved views. Its report lists `overall_status: ok`, the pinned source/model revisions and all three scene IDs. A separate Sim(3) fitted to the **four annotated input centers** per scene fixes gauge; both metrics below are measured on those same inputs.

| Scene | Normalized input-center RMS | Mean input-forward error | Per-scene inference time | Peak PyTorch allocated VRAM |
|---|---:|---:|---:|---:|
| Drums | 0.00316 | 0.180° | 3.47 s | 7.871 GB |
| Ficus | 0.04963 | 3.268° | 1.70 s | 7.870 GB |
| Ship | 0.00805 | 0.592° | 1.71 s | 7.870 GB |

Total kernel script time was **60.85 s**, including source/model setup. VRAM here is peak PyTorch allocated memory, not whole-process or GPU-system usage. Ficus is the weakest of these three pose fits and also had poor local feature connectivity, but three scenes are too few to establish a predictive relationship. These numbers do **not** show that an estimated-camera mesh or Gaussian renders unseen views correctly. The frozen next gate is held-out reconstruction with these estimated cameras, scored on all eight reserved views per scene. The private full report, including predicted pose and intrinsics arrays, is ignored at `results/synthetic_camera_transfer/gpu_v1/synthetic_camera_transfer_report.json`.

## Frozen estimated-camera shape gate

Before scoring reserved views, `benchmarks/synthetic_estimated_hull_v1.json` fixes a direct replication of the earlier visual-hull rasterization: a 96³ grid over [-1.5, 1.5] on each axis, masks reduced to 400 pixels for carving, 800-pixel evaluation, and seven-pixel projected-voxel dilation. It compares the original annotated-camera four-view hull with a hull carved from the **same four alpha masks** using VGGT extrinsics and intrinsics. Intrinsics reported at 518 pixels are scaled to 400 pixels for carving. A Sim(3) fitted to the four annotated **input** centers maps the estimated hull into dataset coordinates. Eight reserved masks and their annotated cameras are used only for final scoring. Report all per-view IoUs, surviving voxel counts, per-scene means and estimated-minus-annotated differences, including failures. This is a mask-based geometry proxy with oracle input masks and gauge, not the full product pipeline.

The fixed comparison reproduced the prior annotated-camera per-view scores exactly, and recomputed the GPU report's input-center/forward metrics before evaluating estimated cameras. All three scenes completed:

| Scene | Annotated input cameras, held-out IoU | VGGT input cameras, held-out IoU | Change | Surviving voxels, annotated → VGGT |
|---|---:|---:|---:|---:|
| Drums | 0.71268 | 0.70157 | −0.01111 | 21,242 → 21,060 |
| Ficus | 0.63321 | 0.43014 | −0.20307 | 8,044 → 11,695 |
| Ship | 0.94725 | 0.93687 | −0.01038 | 121,677 → 113,166 |

Every reserved view scored below its annotated-camera counterpart in every scene. Ficus lost between 0.15119 and 0.28695 IoU across its eight views. Its overlay shows both excess hull beside the plant and missed leaves/pot, consistent with misregistration, though that picture alone cannot identify which camera parameter caused it. Exact per-view scores and ignored diagnostic overlays are in `results/synthetic_camera_transfer/estimated_hull_v1/`. Reproduce with `python scripts/evaluate_synthetic_estimated_hull.py`.

**Post hoc focal-length diagnostic:** After seeing the ficus drop, a separate run replaced only VGGT's input focal lengths with the annotated focal length, keeping its predicted poses, principal points, masks, grid and scoring fixed. At 518 pixels, ficus's mean predicted horizontal focal was 615.68 px versus 719.44 px annotated. The oracle-focal diagnostic raised ficus held-out IoU only to **0.46737**; drums changed to **0.70267**, ship to **0.93697**. Thus the focal error explains part, but not all, of ficus's loss under this specific hull method. This is an explanatory oracle ablation, not a deployable fix or an untouched benchmark. Reproduce with `python scripts/evaluate_synthetic_estimated_hull.py --gt-focal`; its ignored report and overlays are under `results/synthetic_camera_transfer/estimated_hull_gt_focal_v1/`.

The result makes camera quality a scene-dependent failure gate. Four-view pose metrics alone were insufficient: even ficus's 3.268° average input-forward error accompanied a large unseen-view silhouette loss. The current comparison still uses annotated **input masks, four input centers and held-out evaluation cameras**. It cannot certify a phone capture workflow, photorealistic appearance, or editable mesh.

## Frozen appearance follow-up

`benchmarks/synthetic_appearance_transfer_v1.json` predeclares a matched 3×2 Gaussian appearance run on the same four inputs, comparing annotated versus VGGT-estimated input cameras for each scene. Each variant starts from 20,000 samples of a 160³ four-mask visual hull, uses the same 512-pixel training images, 3,000 steps, optimizer and seed, and renders the eight held-out cameras at 800 pixels. The estimated branch uses only four annotated **input centers** for Sim(3); source alpha masks remain oracle aids in both branches. No held-out RGB or masks are mounted in the Kaggle job; local scoring after download will report full-frame and foreground PSNR, SSIM and silhouette IoU. This is a combined camera/intrinsics/initialization comparison, not a pure pose ablation. The protocol was committed before training or held-out appearance scoring.

### Completed private appearance comparison

The private camera-metadata dataset `hasnatkhan010/veriview3d-synthetic-appearance-metadata-v1` was verified `isPrivate: true` and its file list contained only one JSON file. The other mounted private dataset contained only the 12 input RGBA images and its manifest. Kernel `hasnatkhan010/veriview3d-three-scene-appearance-transfer` version 1 completed all six variants on a Tesla T4. It rendered 48 reserved camera views without mounting any reserved RGB or mask. The downloaded renders were scored locally with `python scripts/evaluate_synthetic_appearance_transfer.py`. Its gsplat PNGs store **premultiplied RGB**, so the scorer composites on white as `RGB + (1 − alpha)`; a dedicated test rejects ordinary straight-alpha PNGs on this path.

| Scene | Full-frame PSNR, annotated → VGGT | Foreground PSNR, annotated → VGGT | SSIM, annotated → VGGT | Silhouette IoU, annotated → VGGT |
|---|---:|---:|---:|---:|
| Drums | 17.613 → 16.747 dB | 13.987 → 13.032 dB | 0.818 → 0.790 | 0.851 → 0.804 |
| Ficus | 19.756 → 14.476 dB | 13.422 → 10.590 dB | 0.875 → 0.796 | 0.713 → 0.438 |
| Ship | 16.645 → 14.794 dB | 14.959 → 12.176 dB | 0.637 → 0.622 | 0.960 → 0.927 |

VGGT cameras reduced both PSNR and silhouette IoU on **all 24 paired reserved views**. The scene-balanced descriptive means were **18.004 → 15.339 dB** PSNR and **0.841 → 0.723** silhouette IoU. Ficus lost **5.280 dB** and **0.275** IoU on average. The known-camera ship silhouette remained high at 0.960, yet its PSNR was only 16.645 dB and the all-view sheet shows blurred, smeared texture and missing thin rigging. Drums also has soft cymbals and stand detail in the annotated-camera branch. Thus a good outline is not enough evidence of a high-fidelity asset. These three synthetic scenes and correlated orbit views do not establish a population failure rate.

Total kernel script time was **1,407.68 s**. The first annotated-drums fit reports **1,323.46 s** including first-use CUDA compilation; the remaining fits took **11.94–13.25 s** each with compiled kernels cached. Peak PyTorch allocated tensor memory was **0.058–0.067 GB**, excluding compiler, process and system GPU use. The full per-view report is ignored at `results/synthetic_appearance_transfer/gpu_v1/evaluation.json`. `python scripts/visualize_synthetic_appearance_transfer.py` generates **all eight** reference/annotated/VGGT comparisons for each scene in ignored local contact sheets; no best-looking view is chosen for display. Source media and rendered images remain outside Git.

This result supports two parallel engineering needs: improve input camera reliability on objects such as ficus, and improve the appearance/surface representation even when cameras are supplied. It still uses annotated input masks, annotated input centers for gauge, and annotated evaluation cameras. It is not a casual-phone, complete-body, watertight-mesh, or missing-surface correctness result.

### Exploratory input-only consistency negative result

After seeing the held-out losses, `scripts/diagnose_synthetic_input_consistency.py` tested a **post hoc** self-consistency measure that uses only the four source alpha masks and VGGT cameras, with no annotated pose or reserved image. It triangulates a coarse object center from mask-bounding-box center rays, sets a 64³ grid from the input mask angular extent, carves with three masks and projects into the omitted fourth input. Mean leave-one-input-out silhouette IoU was **0.52193 drums, 0.55982 ficus, 0.76300 ship**. Ficus ranked *above* drums despite losing far more held-out appearance quality. The diagnostic is object-shape and mask dependent, and jointly wrong cameras can be internally consistent. It therefore **does not justify a retake threshold or a calibrated quality warning**. The ignored full report is `results/synthetic_camera_transfer/input_consistency_posthoc.json`.

## Retrospective fifth-view upper bound (post hoc)

The fixed fifth view failed to repair disconnected input graphs, so a **new exploratory** diagnostic will inspect every additional image already cached locally for the earlier policy study, excluding the four inputs and all eight held-out IDs. Each candidate's photo is used to compute the same masked-ORB pair inliers to the four inputs. Rank candidates first by the resulting connected-component count at eight inliers, then by total pair inliers, then by lowest frame ID. This is *not* a deployable next-view selector because it reads the candidate photo before choosing it, and the cache is not the full source scene. Report candidate counts and all outcomes, including if none bridges the original components. Do not call this an untouched benchmark or tune the inlier threshold to improve it.

Because ORB is only one detector, a separate **post hoc robustness check** will repeat the four/five-view pair diagnostic using SIFT with the same eroded alpha masks, 0.75 ratio test, 2-pixel fundamental-matrix RANSAC and exploratory eight-inlier graph rule. The fixed input IDs stay unchanged. Divergent SIFT results would show the ORB graph is method-dependent; neither method alone validates 3D feasibility.

The cached-candidate audit covered **8 drums, 7 ficus and 7 ship** eligible non-held-out photos. None reduced the original component count. Drums was already connected; its strongest cached alternative (frame 43) matched the four inputs with 10, 67, 7 and 7 inliers, much stronger than the fixed fifth on one pair but with no connectivity change. For ficus, the best cached candidate (frame 23) left three components, versus four with the fixed fifth. For ship, the fixed fifth was the best cached candidate under the frozen ranking and still left two components. This is a narrow **post hoc upper bound over cached photos only**, not evidence that no better view exists in the full dataset or that a neural estimator must fail.

The SIFT check produced four-view component counts **1 (drums), 4 (ficus), 2 (ship)** and five-view counts **1, 5, 2**. It agrees with ORB that ficus has weak pairwise correspondence and the selected fifth does not bridge it, though exact counts differ. These sparse correspondence graphs are a reason to measure capture overlap; they are not a calibrated 3D quality metric. Reproduce the retrospective and SIFT outputs with `python scripts/audit_synthetic_fifth_candidates.py` and `python scripts/measure_synthetic_sift_overlap.py`. Full ignored reports are `results/synthetic_camera_transfer/fifth_candidate_audit.json` and `sift_overlap.json`.

Crucially, the **earlier** fixed-view, known-camera/mask visual-hull study used these same input IDs and found that the fifth view *improved* eight-held-out-view silhouette IoU for every scene: drums **0.71268→0.74332**, ficus **0.63321→0.66653**, ship **0.94725→0.95811**. That is a descriptive cross-check from `results/view_guidance_policy/report.json`, not a controlled comparison of ORB and visual-hull algorithms. It shows why we must keep camera-estimation overlap separate from silhouette information: the extra photo can constrain a hull when its pose/mask are supplied, while still failing to connect a sparse feature-matching graph. No such oracle poses are available in the intended phone workflow without calibration or estimation.

Run `python scripts/compare_synthetic_fifth_evidence.py` to verify the source revision, held-out IDs and all frozen four/five-view IDs agree across the prior policy, ORB and SIFT reports. It writes an ignored combined JSON report and prints the graph/IoU comparison; it does not train or score a new 3D model.
