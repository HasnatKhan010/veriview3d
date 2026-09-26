# Next locked experiment: real phone-orbit feasibility

Drafted 23 September 2026 from the completed feasibility trials; updated 24 September with the NAVI rhino benchmark. Freeze this sheet before collecting the first phone-photo set; report deviations with dates and reasons.

## Decision this experiment must answer

Can the two-student team produce a **recognizable, freely rotatable object preview** from four or five real photos of one stationary rigid object, using available T4-class compute, while identifying missing surfaces and failed captures? This is a feasibility gate for the FYP scope. It does not promise an editable mesh or a full human body.

The current evidence is insufficient: the synthetic Lego Gaussian model has a reasonable outline but blurred or spiky detail, and the real apple and Dog point clouds are incomplete. A matched drums/ficus/ship Gaussian study found estimated-camera PSNR losses of 0.866/5.280/1.851 dB across eight held-out views per scene, while annotated-camera renders still blurred thin parts. On the NAVI rhino, the 3,000-step Gaussian run fell from 19.376 dB corrected PSNR and 0.878 silhouette IoU with annotated cameras to 13.827 dB and 0.616 with VGGT cameras and their larger starting hull. A later third-object NAVI **mask-hull** diagnostic found VGGT cameras at 0.86353 versus annotated cameras at 0.84206 mean held-out silhouette IoU, with six of eight views improved; it still required oracle alignment to annotated input camera centers and did not transfer to rendered appearance: the subsequent matched Gaussian trial lost 4.148 dB foreground PSNR under estimated cameras, with zero of eight foreground views improved. Camera recovery and appearance quality remain separate engineering gates; two tested guidance policies did not beat a fixed orbit. See [NAVI_THIRD_VGGT_CAMERA.md](./NAVI_THIRD_VGGT_CAMERA.md) and [EXPERIMENT_LOG.md](./EXPERIMENT_LOG.md).

## Capture protocol

1. Choose three rigid, matte, opaque objects before examining results: one textured, one mostly textureless and one with thin structures. Record dimensions and a photo of each object. Do not select replacement objects because an output looks poor.
2. Keep the object fixed on a textured matte surface. Move the same phone's **main camera** around it. Lock exposure and focus where possible, keep zoom and resolution fixed, use diffuse stable light, and do not use portrait/depth effects. Photograph a printed checkerboard separately for calibration.
3. Capture a full set of at least 13 positions per object, with azimuth and elevation notes. Reserve eight positions as unseen evaluation views **before** running reconstruction. Use four approximately 90°-spaced images as the first baseline; use the fifth at a documented elevation or weakly covered side. Include overlapping neighboring captures for an optional high-view reference, but do not feed them into the four/five-view model.
4. Keep original files and metadata private under ignored `data/`. Record phone model, native image size, focal length if known, capture distance range, lighting, and any retakes. Use the existing local capture app to retain both accepted and rejected outcomes.
5. Exclude moving people, pets, mirrors and glass from the primary three-object gate. Document them as later stress cases with distinct criteria.

## Fixed comparisons

| Question | Paired variants | Shared controls |
|---|---|---|
| Are cameras limiting quality? | Annotated/calibrated camera path where available versus VGGT-estimated camera path | Same object, four photos, mask, renderer, training budget and held-out views |
| Do masks help? | Original cropped images versus the same images composited on white with verified object masks | Same four photos and all other processing; keep the original-background arm because the NAVI rhino pilot favored it; record mask failures |
| Does a fifth view help? | Four views versus five views | Same engine and hyperparameters; fifth view preselected before looking at output |
| Can appearance improve without overfitting? | Current fixed-Gaussian baseline versus one densification/pruning candidate | Same images, poses, 20,000 initial samples, output size, compute cap and evaluation |

The known-camera branch is an **oracle reference control** when annotations are unavailable at product time; it is not a guaranteed upper bound for an imperfect renderer and optimization process. A calibration board gives intrinsics, not ground-truth extrinsics. If reliable real camera poses cannot be obtained, restrict that comparison to a public dataset with annotated poses and report the phone pilot descriptively.

## Results to record for every object and run

- Reproducibility: object ID, input and held-out image IDs, SHA-256 of local originals, preprocessing, model/checkpoint and code commits, random seed, GPU, job URL, runtime and peak allocated VRAM. Do not put personal images or paths in public-facing logs.
- Capture behavior: blur/exposure/duplicate warnings, tentative feature inliers, segmentation failure and any retake; count false accepts like the first Dog set.
- Output: whether an asset was produced, whether the viewer opens it, obvious holes, floaters and invented regions. Save four standardized screenshots and a plain-language failure reason.
- Quantitative metrics **only when justified**: held-out PSNR/SSIM and silhouette IoU with aligned cameras and a verified reference mask; pose error with independent pose references; Chamfer/F-score only with a properly registered ground-truth surface. Include all failed runs in the completion-rate denominator.

## Gate and pivot

The feasibility gate passes only if a four- or five-view **real phone** set yields a rotatable asset on at least two of the three preselected objects, with recognizable shape from the eight unseen directions and no severe floaters or missing main parts on more than two of those directions. Both students independently score every view using the fixed anchors and pass rule in [EVALUATION_RUBRIC.md](./EVALUATION_RUBRIC.md); retain both raw ratings and disagreements. This is a practical pilot rule, not a statistical claim. If it fails, narrow the FYP title to *guided capture and evidence-aware sparse reconstruction assessment* and keep realistic rendering as an experimental output, not a guaranteed feature.

Do not tune view guidance on these three gate objects and then claim them as an untouched guidance test. The frozen three-scene synthetic evaluation already found no mean improvement; a new policy must be developed on separate objects and evaluated on a new, predeclared real set before claiming a benefit.

## Two-person division

- Student A: capture app, calibration, masks, quality/overlap diagnostics, privacy and UI.
- Student B: reconstruction adapter, viewer/export, benchmark scripts, run manifests and resource logging.
- Both: preregister scene splits, review each failure, verify held-out scores, write report and rehearse the defense. Swap code review so neither module is known by only one student.

Public dataset work can continue without student-supplied photos. The team's **own** phone-orbit photo set and campus/supervisor rubric are required for the later real-phone product claim and formal submission, not for the current public benchmark. Public CO3D, THU and NAVI images remain useful diagnostics but do not substitute for that gate; THU's turntable setup is especially different from the intended capture workflow.
