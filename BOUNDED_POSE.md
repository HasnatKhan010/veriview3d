# Bounded pose refinement experiment

## Frozen purpose

The repeated development box still has warped faces under multiple initialization rules. This tests whether modest input-only camera-pose corrections improve reserved-view rendering. It does not establish that pose error is the cause, or that optimized poses are true poses.

The protocol was frozen before training in commit f1bb150. Both arms start from the original hull initialization and identical four predicted camera/intrinsic estimates. One arm keeps cameras fixed. The other adds camera-frame proper rotations and translations to three cameras, retaining the first camera exactly. Rotation magnitude is bounded to 3 degrees; translation to .05 per axis in normalized model units. These are predeclared experimental bounds, not calibrated physical error estimates.

Pose updates occur only at steps 501 through 2500, at Adam learning rate .002, with a .001 mean-squared bounded-parameter prior. All Gaussian settings, image order, RGB/alpha loss and 3,000 primary / 500 diagnostic checkpoints are unchanged. Intrinsics remain frozen. The original reserved evaluation cameras remain frozen; no post-refinement evaluation alignment is fitted.

The private frozen depth package is reused to avoid another data copy. Both arms read its original hull initialization, four input RGBA images and predicted cameras. The package also has two unused depth initializations; neither is selected. It contains no reserved RGB/masks or annotated initialization/training inputs. Annotated camera-center alignment and reserved rendering cameras are disclosed evaluation assistance.

The pinned gsplat v1.3.0 implementation exposes pose gradients in its projection backward function, while its rasterization documentation says intrinsics are not differentiable. Sources are recorded in the protocol. CPU tests verify proper rotation, exact anchoring, hard bounds and projection gradients against finite differences. These do not verify CUDA renderer gradients; the GPU run must record a finite nonzero gradient at step 502 or fail without fallback.

## Status

Protocol and CPU checks completed; Private GPU kernel `hasnatkhan010/veriview3d-bounded-pose-trial-v1` version 1 is submitted. Remote privacy/GPU settings and exact submitted source are verified. Quality results are pending. This is a two-arm exploratory study on an already examined development object. It cannot supply an independent confirmation or universal reconstruction claim. Existing production defaults remain unchanged.

All 32 reserved renders, both checkpoints and saved training cameras must be verified. Camera bounds and frozen intrinsics/first camera must be checked. Independent saved-pixel scoring and actual browser inspection are required before merging a result claim. First-branch timings include CUDA compilation and are not a fair training-speed comparison.
