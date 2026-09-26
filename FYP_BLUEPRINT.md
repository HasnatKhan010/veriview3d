# VeriView3D: FYP blueprint and decision record

Version 0.3 — 26 September 2026. This is a working design, not a claim of completed research.

## 1. Decision in one page

**Problem.** People with a phone can take a few photos of an object, but four or five views often have weak overlap and leave surfaces unseen. Existing reconstruction tools may produce attractive models without saying which regions are supported by the photos. A user also has little feedback about which photo to take next.

**Proposed solution.** Build an object-centric capture and reconstruction system that (1) checks image quality and coverage, (2) recommends the next camera viewpoint within a five-photo budget, (3) reconstructs and exports an interactive 3D representation, and (4) highlights observed and weakly supported regions and reports an honest quality assessment.

**Research question.** Under a fixed budget of four or five input images, does guided view selection improve held-out-view quality, surface coverage, and completion rate over a fixed capture sequence, and can a coverage display help users recognize unsupported regions?

**Current evidence.** A frozen three-scene synthetic evaluation with known cameras and masks found that the first angular and hull-coverage guidance rules did not beat a fixed orbit on average. The improvement hypothesis remains open. In a later matched four-input Gaussian run on drums, ficus and ship, replacing annotated cameras with VGGT estimates reduced held-out full-frame PSNR by **0.866, 5.280 and 1.851 dB** respectively; all 24 paired reserved views declined in both PSNR and silhouette IoU. The supplied-camera assets still blur fine structure and texture. On the moving-camera NAVI rhino, a known-camera/mask Gaussian preview scored 19.38 dB corrected PSNR/0.878 silhouette IoU, versus 13.83 dB/0.616 with VGGT cameras and a different starting hull. On a third NAVI object, a separate four-mask visual-hull diagnostic scored 0.86353 mean held-out silhouette IoU with VGGT cameras versus 0.84206 with annotated cameras, after oracle alignment to the four annotated input camera centers. The subsequent matched appearance trial lost 4.148 dB foreground PSNR with estimated cameras and improved zero of eight foreground views. The silhouette result therefore did not transfer to appearance. A separate photo-only integration baseline has produced a 20,000-Gaussian asset on the studied NAVI box without annotated cameras or masks during inference. Its saved artifacts and initialization have been checked, and actual browser rotation works, but unseen surfaces remain warped and fine detail blurred. It has no reconstruction-quality or independent real-phone pass. Camera reliability, appearance fidelity and an end-to-end real-phone asset remain open. See [NAVI_THIRD_VGGT_CAMERA.md](./NAVI_THIRD_VGGT_CAMERA.md) and [EXPERIMENT_LOG.md](./EXPERIMENT_LOG.md) for assumptions and failures.

**Recommended scope.** One rigid tabletop object at a time: toys, shoes, small tools, crafts, or similar opaque items. A phone camera, stationary object, stable light, and an orbit of camera positions. Textured or fiducial background may be used as a controlled capture aid, but the photographed object must remain the target of the reconstruction. Exclude transparent, mirrored, moving, extremely thin, and heavily occluded objects from primary success claims. Evaluate these separately as stress cases.

**Broader product vision.** The interface may accept everyday object, person, and difficult-material photos and route them to separate specialist backends or a clear diagnostic. This is not one universal model. The controlled object benchmark remains the primary research claim. A human branch needs a body model and its own consent, pose, clothing and metric-accuracy tests; a scene or animal branch would likewise need a separate benchmark. Supporting an input means processing it honestly, even when that means requesting more views or reporting that the five-photo budget is insufficient.

**User-visible result.** A web interface shows capture guidance, a rotatable model, a per-region coverage overlay, images used, a reconstruction status, and a downloadable asset when export quality permits. The default demo aims for a realistic rotatable preview. An editable mesh is offered and scored separately when its geometry checks pass. If the five photos are inadequate, the system says so and gives a reason; it does not call invented geometry a measured reconstruction.

**Decision after the multi-category pilot.** Treat an **input-only reliability warning and actionable recapture guidance** as a core research module, alongside the rotatable preview. The current ORB/SIFT overlap and capture checks are diagnostics; they are not yet calibrated predictors of reconstruction quality. Develop a warning rule on separate development objects, freeze it, then measure false accepts, false rejects and completion rate on new objects. A photo-count or inlier threshold alone must not be presented as a proven quality score. Retain the fixed-orbit baseline: the first guidance policies failed to improve its mean score.

**Key distinction.** Photorealistic novel views, a metrically accurate surface mesh, and a rigged human body are different outputs. A Gaussian splat can look convincing but does not by itself provide a reliable printable mesh. We will specify the output format after the feasibility study. If mesh quality fails, the core deliverable will be a rotatable visual 3D asset with an explicit limitation; if the department requires a mesh, the mesh branch becomes a gate before proposal approval.

## 2. Why this is a strong BSCS FYP

This is a combined engineering and experimental project, not a wrapper around a pretrained model. The student-owned contributions are the capture quality logic, five-view selection policy, visibility/coverage computation, integration and failure handling, evaluation protocol, and user study. The reconstruction backbone may be an open implementation, with version, license, compute requirements, and contribution clearly disclosed.

The proposal addresses the kinds of criteria published by NUST SEECS: problem statement, literature review, methodology, presentation, and work division. FAST's FYP material emphasizes a working tested demonstration and report. COMSATS Lahore publishes separate templates for development and research-and-development FYPs. These are **reference standards, not the student's binding university rules**. Obtain the actual campus template and supervisor sign-off before formal submission.

Potential local use case: digital display of small Pakistani craft objects for a shop or museum. Do not claim commercial suitability or cultural impact until a real partner and permission exist.

## 3. Critical feasibility assessment

| Idea | Feasibility | Decision |
|---|---|---|
| Accurate arbitrary object from any four random photos | Low: missing surfaces and camera ambiguity | Do not promise it |
| Rotatable appearance of a rigid object from 4–5 guided photos | Plausible for selected cases; must benchmark | Core experiment |
| Mesh faithful enough for dimensions or 3D printing | Uncertain with five RGB views | Stretch goal with explicit geometry tests |
| Full human body, clothing and identity from 4–5 images | Different specialized pipeline, privacy and pose issues | Separate optional track |
| Train a new large 3D foundation model | Beyond normal BSCS compute/data budget | Exclude |
| Reuse a public reconstruction model and add guidance, coverage, evaluation | Feasible if compute works | Recommended |

Important failure modes: little overlap, textureless areas, shiny/transparent material, shadows that move, background mistaken for object, camera calibration errors, missing backside, and overfitting to the input views. Better looking unseen surfaces may be plausible *guesses*. Directly observed surface coverage must be distinguished from true surface accuracy.

## 4. Proposed architecture

```mermaid
flowchart LR
    A[Phone or browser capture] --> B[Image quality checks]
    B --> C[Segmentation and camera estimation]
    C --> D[Coverage map and next-view recommendation]
    D --> A
    C --> E[Reconstruction adapter]
    E --> F[Asset and view renderer]
    C --> G[Observed-region estimator]
    F --> H[Viewer, export, quality report]
    G --> H
    H --> I[Benchmark logger]
```

Architecture rule: keep the reconstruction engine behind an adapter. The team can compare a classical baseline and a modern sparse-view model without rewriting the product. Store the original images, masks, camera estimates, model metadata, and evaluation output separately. The browser sends capture photos to a local Python service; it should not assume a GPU is available in the browser. Processing may run on a local or rented GPU; the user-facing viewer can run in a standard desktop browser.

### Modules and ownership

1. **Capture and session management:** create object session, upload 4–5 photos, enforce one object, preserve image order and metadata, allow deletion.
2. **Image quality gate:** detect blur, severe exposure, resolution, duplicate viewpoints, and insufficient overlap; show a specific retake instruction. Thresholds are calibrated on a pilot set, not guessed as universal constants.
3. **Foreground masks and pose:** obtain masks and camera intrinsics/poses, show failures and uncertainty; allow manual mask correction if automation fails.
4. **Next-view policy:** estimate already seen angular regions and choose the most useful remaining view among simple candidate directions; compare to fixed-angle and random capture under the same budget.
5. **Reconstruction adapter:** run a selected baseline/model, log runtime and failure, return splat, point cloud, or mesh with metadata.
6. **Evidence/coverage map:** project each output surface element into the known input cameras and mark whether it is visible, unoccluded, and inside a valid mask. Show coverage as a fraction, not as a calibrated accuracy probability. If camera pose is unreliable, flag the map as unreliable.
7. **Viewer/export:** orbit/zoom, toggle input camera positions and coverage overlay, download validated output, show that GLB and Gaussian PLY have different use cases.
8. **Evaluation/reproducibility:** scripted four/five-view splits, held-out views, masks, ground-truth geometry where available, baselines, ablations, run manifests, and per-case reports.
9. **Privacy/security:** consent for any human image; default local processing and automatic removal settings; input size/type limits, no public gallery by default.

### Technology candidates, subject to feasibility gate

- Frontend: React/TypeScript and Three.js for mesh viewing; use a compatible splat viewer only if splats are selected.
- Backend: Python API (FastAPI is a practical candidate), background job queue, local file/object storage, structured run metadata.
- Calibration/geometry baseline: COLMAP; it needs overlap and texture and may fail on only a few views.
- Pose/depth candidate: VGGT, which predicts cameras, depth and point maps from a few views. Model license/checkpoint terms must be checked for the selected version.
- Sparse-view reconstruction reference: GaussianObject, which specifically reports four-view object rendering. Reproducing it is an ambitious baseline, not the originality claim.
- Single-image comparison: SAM 3D Objects. Its model may infer unseen surfaces; verify its license and hardware before using it.
- Human branch candidate: SAM 3D Body. It estimates a parametric body and pose, which is different from a photorealistic scan of clothing and hair.
- Do not equate a Gaussian PLY export with a clean polygon mesh. A mesh branch needs separate extraction, texture, and geometry evaluation.

**Compute decision after checking official documentation on 23 September 2026.** Start with Colab/Kaggle for experimental notebooks, but save checkpoints and run manifests because availability and quotas change. Kaggle's documentation describes a weekly GPU quota and P100/T4 class hardware; Colab does not guarantee a particular GPU or fixed limits. SAM 3D Objects' official setup calls for **at least 32 GB VRAM on Linux**, so it is a comparison only if a suitable paid or institutional GPU is available; it cannot be the required primary path on a typical free notebook. The full GaussianObject pipeline also includes per-object optimization and diffusion LoRA repair, so it is a research baseline rather than the quickest MVP. The first pilot compares a feasible pose/depth method such as VGGT with a classical baseline and selects the rendering/export approach from measurements. Do not pay for compute until the free-tier probe identifies the exact bottleneck.

Pin versions for executed experiments and record the hardware, while avoiding a premature production-stack commitment or paid compute purchase. The current workspace has Python 3.14 and no detected local `nvidia-smi`; many 3D research repositories specify older Python and CUDA stacks. Use a separate compatible environment or a GPU machine, not the system Python.

## 5. Scientific evaluation

**Datasets.** Use a small, predeclared sample of real-scanned objects with ground-truth mesh. OmniObject3D provides multi-view renders; Google Scanned Objects provides meshes from which we can create documented, fixed-camera renders ourselves. Add a held-out real-photo set for practical behavior. CO3D can supply real camera paths and held-out view images but its estimated point clouds should not be described as exact mesh ground truth. Record dataset licenses and exact object IDs. Avoid choosing only attractive successes.

**Pilot, before committing the title.** Select 10 objects across easy/hard textures and shapes. For each, run four and five input views, keep at least eight unseen evaluation views, and record GPU memory, runtime, failures, and output. Use a small local phone-photo set to check domain shift. The pilot is a feasibility test, not a statistically persuasive performance claim.

**Final protocol.** Freeze object IDs and viewpoint splits before tuning. Use at least 30 diverse objects if compute permits, and report the actual N and category mix. Compare (A) fixed-angle capture with the chosen reconstruction engine, (B) guided capture with the same engine and view budget, (C) a classical reconstruction baseline where it completes, and optionally (D) a single-view model. If different engines are compared, report that separately from the view-selection experiment. Include failures in summary statistics.

**Measures.** Held-out rendered-image PSNR, SSIM and LPIPS where consistent rendering/camera alignment exists; silhouette IoU; surface Chamfer distance and F-score only where trustworthy ground-truth mesh and scale alignment exist; observed coverage; processing time, peak VRAM, and completion rate. Report mean/median and per-category results with uncertainty intervals. For a user study, measure whether users can identify a weakly supported region and whether guidance reduces retakes; get consent and predefine questions.

**Ablations.** Fixed vs guided view choice; quality gate on/off; masks on/off if the chosen backend uses them; four vs five images; evidence overlay on/off for the user task. Change one factor at a time. Do not claim an ablation for a component the final engine does not use.

**Success criteria.** First require a reproducible end-to-end run on the pilot, a viewable export, and honest failures. The primary research result is an improvement over fixed capture on held-out views or coverage at the same photo budget. Set a numeric target only after the baseline pilot gives a credible reference; preregister it before final experiments. A negative result can still make a rigorous FYP if the limits and failure conditions are measured well.

**Coverage validity.** Coverage computed from a predicted mesh is a statement about visibility *on that predicted mesh*, not proof that its shape is correct. The displayed legend must say this. Validate the visibility calculation first on known synthetic geometry, then test whether its low-coverage regions correlate with higher geometric/rendering error on ground-truth objects. If correlation is weak, label it a view-coverage map rather than an accuracy/confidence map.

**Statistics discipline.** Use paired comparisons on the same objects, viewpoints, model version and compute budget. Present the full distribution and confidence intervals, not just selected screenshots. If a method fails to produce an asset, include that failure in completion rate and never silently remove it from quality tables.

## 6. Functional and nonfunctional requirements

| ID | Requirement | Verification |
|---|---|---|
| F1 | A user can create a session and submit 4 or 5 photos of one object | End-to-end demo |
| F2 | Each photo receives a specific accept/retake reason | Golden example set |
| F3 | After the first views, system recommends a next direction | Logged guidance result |
| F4 | The system creates a rotatable asset or reports why it failed | Valid and difficult cases |
| F5 | The viewer distinguishes observed and unsupported regions | Projection tests plus visual QA |
| F6 | The output can be exported in a named format with its limitations | Open in an independent viewer |
| F7 | An evaluator can rerun frozen benchmark splits | Reproduction script and manifest |
| N1 | Input and output metadata include model version, run settings, and timings | Manifest inspection |
| N2 | Invalid input cannot crash the worker or expose another user's photos | API checks |
| N3 | Processing cost and duration are reported, not hidden | Run log |
| N4 | Human images are opt-in and deletable; primary benchmark uses objects | Data handling review |

## 7. Execution plan — start now

| Stage | Target duration | Gate and deliverable |
|---|---:|---|
| 0. Clarify scope and resources | 1–2 days | Object vs human, group size, GPU access, supervisor template |
| 1. Reproduce one reference pipeline | Week 1 | One public object turned into a viewable 3D asset; actual runtime/VRAM recorded |
| 2. Five-view pilot and engine selection | Week 2 | Ten-case matrix, failures, selected backend/output; stop or pivot if unacceptable |
| 3. Capture MVP and asset viewer | Weeks 3–4 | End-to-end upload, process, view and error display |
| 4. Quality gate and guidance | Weeks 5–6 | Fixed-vs-guided prototype and logged decisions |
| 5. Evidence map and export | Weeks 7–8 | Coverage overlay verified on synthetic geometry; export opened independently |
| 6. Frozen benchmark and ablations | Weeks 9–10 | Reproducible results, failure analysis, cost table |
| 7. Report, defense and polish | Weeks 11–12 | SRS, diagrams, poster, slides, demo video and defense Q&A |

The 12-week plan is an aggressive path to a defensible core, not a guarantee. The remaining FYP calendar can strengthen data, user study, mesh quality, and robustness. A private Kaggle T4 has now run the foundation-model and Gaussian pilots, but the real-photo Gaussian success still used annotated cameras. Stage 1 closes only when the estimated-camera path is assessed and a freely rotatable real-object asset is demonstrated. If the selected reconstruction model is too slow or unreliable, pivot early to a narrower capture-assessment and sparse-reconstruction benchmark rather than claiming arbitrary high-fidelity meshes.

### Two-week stop/pivot rules

- **Green:** 4–5 images of controlled objects produce repeatable viewable results on available compute. Continue full plan.
- **Yellow:** only appearance is convincing, geometry is poor. State a novel-view/visualization FYP; drop dimension/printability claims.
- **Red:** pose or reconstruction fails on most pilot cases, or no viable GPU exists. Narrow to active capture assessment with a 3D preview from a simpler method, or increase permitted image count with supervisor agreement.

## 8. Work division (adapt to actual team)

**Confirmed group: two students.** Student A owns capture UI, image quality, view recommendation and usability study. Student B owns camera estimation, reconstruction adapter, evidence map and export. Both jointly own benchmark design, experiment review, integration, report, poster and defense. The tasks are balanced by complexity, not by line count. Both students should be able to explain camera geometry, the selected model, limitations, metrics and ablations. AI assistance may speed implementation and writing, but students must verify code, cite methods and personally defend every claim.

## 9. Defense questions to prepare

1. **Can four views recover the whole object?** No, not uniquely. Unseen surfaces require prior assumptions; we display coverage and evaluate held-out views/geometry.
2. **What did the team invent?** The capture guidance, evidence display and evaluation protocol; the reconstruction backbone is cited and measured as a dependency.
3. **Why not just use a single-image 3D model?** It is a baseline. The experiment tests whether additional real observations and guided viewpoints improve faithfulness.
4. **Why Gaussian splatting?** It is a candidate for novel-view rendering, not automatically a high-quality mesh. The feasibility gate chooses output honestly.
5. **How do you know it works?** Frozen inputs, held-out views, geometry ground truth when available, baselines, ablations, failure rate, cost, and reproducible code.
6. **What happens on transparent or moving objects?** Explicit capture rejection or low-confidence output; these are stress tests, outside primary success claims.
7. **What if your pretrained model fails or license changes?** Adapter boundary permits a documented replacement; preserve baseline and run manifests.
8. **Can it reconstruct humans?** Human reconstruction needs a specialized body model, pose consistency, consent and separate evaluation. It is a future track, not an implied object-system capability.

## 10. Open decisions requiring student input

1. The first research benchmark is rigid objects; a human branch remains optional. Which object categories and physical props can the team collect for the three-object phone gate?
2. The group has two students and access to a Kaggle T4. What phone model(s), camera settings, campus lab GPU/credits and paid-compute budget are actually available for the independent real-phone study?
3. Exact university/campus, supervisor, proposal deadline and required template.
4. Whether a polygon GLB mesh is mandatory or a splat-based rotatable asset is acceptable for the FYP assessment.

## 11. Primary references

- COLMAP capture and reconstruction guidance: https://colmap.github.io/tutorial
- GaussianObject paper and code (four-view object reconstruction): https://arxiv.org/abs/2402.10259 and https://github.com/chensjtu/GaussianObject
- VGGT official implementation: https://github.com/facebookresearch/vggt
- SAM 3D Objects official implementation: https://github.com/facebookresearch/sam-3d-objects
- SAM 3D Body official implementation, for a separate human track: https://github.com/facebookresearch/sam-3d-body
- OmniObject3D dataset: https://github.com/omniobject3d/OmniObject3D
- CO3D dataset: https://ai.meta.com/datasets/CO3D-dataset/
- NAVI dataset and official annotation format: https://github.com/google/navi
- Google Scanned Objects: https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/
- NUST SEECS FYP guide (published older guide; verify current local rules): https://seecs.nust.edu.pk/wp-content/uploads/2020/06/FYP_Guidelines_02_11_2017_v1.4.pdf
- FAST FYP handbook and Lahore FYP page: https://nu.edu.pk/public/downloads/FYP-Handbook-2023.pdf and https://lhr.nu.edu.pk/fsc/fyp/
- COMSATS Lahore FYP templates: https://lahore.comsats.edu.pk/cs/fyp/Downloads.aspx
