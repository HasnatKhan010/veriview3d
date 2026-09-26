# Review of Antigravity's recommendations

Reviewed all five supplied documents against the repository, saved experiment records and primary research on 26 September 2026. The originals are external suggestions, not verified project evidence. Award predictions, university rankings and hypothetical defense answers must not become project claims.

## Decisions

| Suggestion | Decision and correction |
| --- | --- |
| Connect guidance to the capture UI | Accept the gap. Add an explicitly suggested five-view capture plan now. It does not estimate or verify camera directions. Pose-aware next-view selection remains separate research. |
| ORB overlap warning at fewer than 30 matches | Defer the threshold. Foreground/background, resolution, texture and repeated patterns alter counts. Evaluate foreground-restricted, geometrically verified correspondences on positive and negative captures before choosing a threshold. No measured pose or same-object claim from a match count. |
| Interactive mask inspection/correction | Accept as the next core implementation gate. Separate segmentation from expensive reconstruction; show every original photo and mask, allow edits, pin mask versions, then explicitly approve reconstruction. |
| One-click fill holes/closing | Offer only as an undoable candidate edit with an overlay. Handles and genuinely hollow objects have real holes. Closing can merge separate parts. Never automatically replace all masks or claim guaranteed silhouettes. |
| Joint pose refinement | Already tested in draft PR #29. Mean held-out PSNR improved 0.21890 dB and foreground PSNR 0.23730 dB on one object/seed. Warping remains. Keep experimental until repeated, visible quality benefit is demonstrated; do not promise subpixel alignment or elimination of blur. |
| Latency and cloud resilience | Accept. Separate cold compilation from inference/training/queue timing; record real status and interruption/recovery. Provide a clearly labeled previously computed fallback demo. Never present cached output as live reconstruction. |
| Real-phone gate | Accept. Three distinct objects are a minimum feasibility study, not a statistical claim about arbitrary objects. Freeze inputs/reserved photos and selection before testing; record camera/lens, object dimensions where needed, failed runs and independent scores. Public phone datasets are not the team's independent captures. |
| Evidence map wording | Accept. It measures visibility/support within predicted cameras, masks and geometry. It does not prove a real ray hit a correct physical surface, establish uncertainty calibration or validate unseen surfaces. |
| Mesh export as a stretch goal | Accept. Gaussian files are not triangle meshes. Poor registered scan scores show poor geometric agreement; they alone do not establish the precise cause of every error as hallucination. |
| Reframing negative results | Report results plainly. No claim that a fixed orbit mathematically maximizes coverage, or that guidance helps occlusions, unless those hypotheses are actually tested. |
| 8.5/10, top 1–2%, best-project guarantee | Reject as evidence. No externally validated rubric, comparison cohort or jury outcome supports these claims. Completing three captures does not imply a perfect grade. |

## Corrections to the proposed defense answers

1. Classical feature matching can fail with wide baselines, weak texture and poor overlap; it does not universally fail at 70–90 degrees. Four or five arbitrary photos also do not establish those angles.
2. Do not say all three reconstruction families were evaluated if no comparable NeRF run exists. Browser FPS must be measured on specified devices and scenes. Cold-start duration is not a training-method comparison.
3. Estimated-camera comparisons indicate sensitivity, not proof that pose is the sole or primary remaining cause. Known-camera controls also blur; representation, masks, initialization, rendering and optimization matter.
4. Original engineering, reproducible evaluation and integration can be contributions. Do not claim established techniques as new algorithms without a literature comparison. Evidence mapping is not physically verified observation.
5. Boxes improved one benchmark but did not guarantee segmentation: the five-photo paperweight is a counterexample. Input diagnostics do not yet reliably detect every moving, transparent or mirrored object.
6. The two-student module division is a proposed allocation. Neither commits produced with assistance nor a plan prove either student's completed work. Each student must implement, understand and defend their actual contribution.

## `idea.md`: physics and articulation proposal

**Do not adopt the full PhysTwin3D scope as the current FYP.** It combines casual monocular reconstruction, part tracking, articulation discovery, collision geometry, physical parameter identification, browser simulation and robotics export before the static workflow works reliably. Its 18-month roadmap and claimed minutes-to-live-demo performance are estimates, not results.

The area is already researched. [PhysTwin (2025)](https://arxiv.org/abs/2503.17973) combines physics, shape models and Gaussian appearance for deformable digital twins; its official raw data includes depth and calibration. [VideoArtGS (2025)](https://arxiv.org/abs/2509.17647) studies articulated reconstruction from monocular video and explicitly identifies joint camera/part motion as ill-posed. [Ditto (2022)](https://arxiv.org/abs/2202.08227) studies articulated geometry and joint estimation through interaction. These are related work, not evidence that our proposed pipeline already works. Avoid the confusable PhysTwin name and any claim to pioneer the whole field.

Further technical corrections:

- A static walk-around cannot identify unobserved joint motion. Record deliberate articulation with a stationary camera first. SAM 2 provides prompted tracking, not guaranteed mechanical-part decomposition.
- Monocular reconstruction requires scale calibration for metric size. Appearance-derived material classes give priors, not measured mass, density, friction or restitution. Identifying physical parameters needs sufficiently informative motion, known scale and constraints on applied forces/contact. Hidden contents and hollow interiors invalidate simple density-times-visible-volume estimates.
- Gaussian opacity is not mass density. Inertia requires meaningful solid geometry and a mass distribution. Rendering splats does not establish collision surfaces.
- Observed motion extrema are observed angle ranges, not necessarily mechanical joint limits. Screw-axis fitting needs coherent 3D tracks, proper rigid transforms, gauge handling and sufficient excitation; not every centroid trajectory identifies a unique axis.
- The suggested hinge constraint only aligns anchor positions. A hinge also constrains relative orientation while permitting one rotation. The displayed XPBD update omits accumulated multipliers and proper mass weighting; it is not a complete solver or an unconditional stability guarantee. See the authors' [XPBD formulation](https://matthias-research.github.io/pages/publications/XPBD.pdf).
- A browser can render a computed result and run a simplified simulator. That does not mean reconstruction/inverse physics runs in real time in every browser. Verify engines, deployment targets and performance separately.
- Do not assume dataset labels include measured mass/friction. [SAPIEN describes PartNet-Mobility](https://sapien.ucsd.edu/) in terms of articulated objects, motion annotations and rendering materials, which does not establish measured physical labels. Inspect actual dataset schemas and licenses before defining metrics. URDF joint/collision export and USD/USDZ scene export are different deliverables.

### Optional extension after the static product passes

One opaque, two-part object with one revolute hinge; fixed-camera video; visible reference for metric scale; manually reviewed part masks; estimate and validate one joint axis against measured reference. Export the approved parts and hinge to an existing browser physics engine. Use explicitly user-entered simulation mass/friction, without claiming their visual recovery. Compare axis direction error, axis position error after scale calibration, angle error, part geometry and run time on frozen tests. A new-name articulation prototype is a stretch module, not a substitute for useful static reconstruction.

## Implementation order accepted

1. Complete and verify the private job/result flow, including interrupted submission recovery.
2. Split segmentation into a reviewable stage; add versioned correction and approval before reconstruction.
3. Improve the reconstruction adapter on one frozen development comparison; adopt changes only after visible and measured benefit.
4. Test independent real objects and failure conditions using a frozen protocol.
5. Complete the report, students' contribution records, honest defense and labeled offline fallback.

The capture plan added with this review is usable guidance immediately. Mask correction, calibrated overlap, real-phone testing and articulation remain unfinished until separately implemented and verified.
