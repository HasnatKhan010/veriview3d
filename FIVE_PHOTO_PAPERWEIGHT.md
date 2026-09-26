# Five-photo paperweight integration test

## Frozen method

This is an engineering test on the already studied NAVI flower paperweight. Inputs are frames 0, 11, 15, 13 and 1. The original four selections used annotated camera separation; the fifth is the lowest remaining nonoccluded train ID. This is not blind selection or a paired four-versus-five quality comparison.

The selection was committed before inspecting the new full RGB set. The package contains full decoded RGB photos converted losslessly to PNG and manual boxes chosen from those RGB photos. It contains no annotated masks, camera parameters, geometry or reserved photos. No photos were cropped with annotated masks. Eight earlier reserved IDs remain separate.

The unchanged inference algorithm uses SAM2 foreground, VGGT camera/depth estimates, pooled foreground confidence bounds, silhouette intersection, 20,000 fixed Gaussians and 3,000 optimization steps. No candidate from the concurrent depth experiment is substituted. Versions and exact input hashes are frozen in `benchmarks/capture_reconstruction_paperweight_five_v1.json` and the package ledger.

The generic runner and artifact validator now accept an explicit protocol. Their previous default is retained. A specified input-manifest hash is checked before CUDA model loading, with a test that rejects a different valid five-photo package. The original generated runner is regenerated from its source; earlier GPU reports retain their original source provenance.

## Status

Five-photo package validation passed locally. Private dataset and private GPU-enabled notebook have been verified remotely. Submitted notebook source exactly matches the local normalized source. Kernel `hasnatkhan010/veriview3d-paperweight-five-photo-trial` version 1 is submitted; output verification is complete. No faithful model or unseen-view quality pass is claimed. A failed hull or GPU run will be recorded as a failure without automatic substitution.

On success, all 19 artifacts must match their GPU hashes. Camera normalization, predicted depth initialization and checkpoint-to-splat export must be verified locally, followed by real browser rendering and rotation. Training image agreement is not unseen-view quality.

The unchanged runner's initialization-stage GPU memory high-water mark inherits the previous camera stage. It is not a measurement of CPU initialization memory. The original report remains unchanged.

The independent real-phone three-object gate and human quality assessments remain outstanding.


## CI correction after submission

Initial CI failed because the new rejection test imported PyTorch before checking the manifest, although the lightweight CI environment intentionally omits PyTorch. Local orchestration now validates the input contract before importing PyTorch or creating Kaggle temporary directories. The default generated runner is regenerated. The already submitted five-photo version 1 runner remains a frozen snapshot of commit 5aa2042; its remote/local submitted-code hash verification remains valid. No model, input, loss or inference-setting change and no GPU resubmission were made.


## Actual result and quality failure

Private T4 version 1 produced 20,000 Gaussians from 49,102 surviving hull voxels. All 19 artifact hashes, full-RGB preprocessing, predicted camera normalization and seeded hull initialization passed local consistency validation. Canonical splat centers, RGBA and rotations match the checkpoint exactly; scale exponentiation differs by at most one float32 ULP (within the declared two-ULP tolerance). No reserved-view quality score is claimed.

All five RGB/mask/training-render selections loaded in the actual browser and the saved 640,000-byte model rendered and rotated. Visual inspection shows broken foreground masks and an incomplete, fragmented paperweight body. This is a functionality pass and a visual-quality failure. Training-view PSNR spans 27.06–30.15 dB, but silhouette IoU against its own predicted masks spans .360–.958. Neither measure proves real object correctness; especially the fifth view has a poor silhouette fit.

The pipeline must add mask inspection/correction and validate the reconstruction engine before a final product-quality claim. Adding a fifth photo did not establish an improvement because this is not a paired four-versus-five comparison. This public run does not pass the independent real-phone gate.
