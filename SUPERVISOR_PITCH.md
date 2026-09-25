# Supervisor pitch — VeriView3D

**Proposed title:** Guided 3D Reconstruction of Small Objects from Four or Five Images with Visibility-Aware Quality Assessment

**Project type:** Research and development for a two-student team, with a working web demonstration and a reproducible comparative study.

## Abstract

Creating a 3D model from a handful of phone photos is appealing to small sellers, museums and students, but a four- or five-image set often lacks enough overlap and does not show every surface. Modern methods can create visually plausible models, yet a user may not know which parts were measured from photographs and which were inferred. This project will build a guided image-capture and sparse-view reconstruction application, with a rigorous first benchmark on rigid tabletop objects. It will assess image quality, recommend remaining camera viewpoints, generate a rotatable 3D preview using an evaluated reconstruction backend, and display the visible support of the input photographs on that asset. Editable mesh output will be assessed separately and offered when geometry checks pass. We will compare guided and fixed-angle capture using the same four/five-photo budget, held-out views and ground-truth geometry where available. The system will report failures and resource cost. The expected contribution is a more reliable, explainable sparse-view workflow and an evidence-based evaluation, not a newly trained foundation model.

## Objectives

1. Implement capture checks and a next-view recommendation policy for a five-photo limit.
2. Integrate and document at least one reproducible sparse-view 3D reconstruction backend.
3. Build a viewer that shows input cameras, the 3D result, and regions supported by the captured views.
4. Compare against fixed-angle capture and published reconstruction baselines using held-out renders, ground-truth shape where available, runtime, and failures.
5. Deliver source code, SRS/design documentation, dataset manifest, experiment scripts, report, poster, slides and video demo in the format required by our own university.

## What is deliberately outside the core promise

Guaranteed complete hidden surfaces, medical/anthropometric measurements, and 3D-print-ready meshes. The interface may accept difficult object or human photos, but it will route them to separately evaluated specialists or give a specific failure reason. Human body and clothing reconstruction cannot inherit the rigid-object benchmark claim.

## Feasibility gate

In the first two weeks, reproduce one published pipeline, then run a ten-object pilot using four and five views. Record visual quality, held-out quality, geometry where known, failure rate, runtime and GPU memory. Choose the final backend and output format only from those measurements. If the five-view setting does not work reliably, revise the claim and scope with the supervisor before final proposal submission.

## Pilot evidence and research decision, 24 September 2026

The team has already run a three-category synthetic four-input study and one moving-camera real-object NAVI pilot using private Kaggle T4 jobs. In the matched synthetic Gaussian study, estimated input cameras lowered eight-view PSNR by **0.866 dB on drums, 5.280 dB on ficus and 1.851 dB on ship** compared with annotated input cameras; all 24 paired reserved views lost PSNR and silhouette IoU. Supplied-camera renders still blur thin structure and texture. On the real NAVI rhino, the corrected annotated/estimated-camera 3,000-step PSNRs were **19.376/13.827 dB**, with oracle masks and input-center gauge. The first tested view-guidance policies also did not beat a fixed orbit on average.

These results justify a focused contribution: **warn when a four/five-photo set is likely to fail, recommend a useful recapture, and show photo support on the resulting rotatable preview**. The warning and recapture policy must be developed on separate objects and tested for false accepts, false rejects and benefit over fixed capture; today's ORB/SIFT counts are exploratory. The current renders and mesh are prototypes, not a finished general-purpose reconstruction product. Public datasets support continued development now; later team-owned phone captures are required before claiming the intended user workflow works.

## Requested supervisor decisions

Confirm whether the scope may be rigid objects, whether a rotatable 3D asset is acceptable if a high-quality mesh proves infeasible, the required FYP template/evaluation rubric, and available GPU resources.

Full methods, modules, evaluation and references: [FYP_BLUEPRINT.md](./FYP_BLUEPRINT.md).
