# Third NAVI object: matched Gaussian appearance diagnostic

## Question and scope

The third object's estimated-camera mask hull had higher held-out silhouette overlap than its annotated-camera control. Does that observation transfer to rendered photo appearance? This is an exploratory follow-up on the same development object; it is not a blind generalization test or a phone-product success claim.

The protocol in `benchmarks/navi_third_appearance_v1.json` was committed before preparing the GPU job. It fixes four inputs (`0, 10, 5, 4`), eight reserved views (`17, 20, 18, 1, 7, 23, 13, 19`), the seed, all three comparisons, and the final 3,000-step checkpoint. Step 500 is diagnostic and cannot replace the primary checkpoint after inspecting scores.

## Three comparisons

| Branch | Training cameras | Initial points and colors | Interpretation |
| --- | --- | --- | --- |
| `annotated_shared_init` | NAVI annotations | 20,000 seeded samples from annotated-camera SAM2 hull | Assisted reference control |
| `estimated_shared_init` | Frozen VGGT estimates | Exact same file as first branch | Camera effect under matched oracle initialization |
| `estimated_own_init` | Frozen VGGT estimates | 20,000 samples from estimated-camera SAM2 hull | Coupled camera and initialization diagnostic |

All branches share the four frozen SAM2 box masks, 512-square full-frame RGB inputs, seed 42, initial Gaussian scale 0.035, Adam learning rates, cyclic image order, RGB L1 plus 0.2 alpha L1, constant per-Gaussian color, `gsplat==1.3.0`, and 3,000 steps. No densification, pose refinement, held-out loss, hyperparameter selection, or best-checkpoint selection is performed. This is a simple Gaussian baseline, not a reproduction of a complete sparse-view research method.

The estimated cameras use a similarity alignment to the four annotated **input** camera centers. The shared initialization additionally uses the annotated-camera hull. All held-out render cameras are annotated. These are oracle aids. The GPU package contains four masked RGBs, two initialization files, and camera metadata; it contains **no held-out RGB photos or masks**. Reserved RGBs and official masks stay local until scoring.

## Reproducibility

The package builder reproduced the earlier hull counts exactly: 180,344 annotated and 131,649 estimated voxels. Rebuilding the package reproduced every file hash. The manifest hash is `83cc4c3e15d8eaa9be9cb11902cc20457554cc3f34955507a8dce474b1206a8d`; input and initialization hashes are in `benchmarks/navi_third_appearance_package_v1.json`. Tests check camera projection invariance under the similarity transform, Windows line-ending invariance of the protocol hash, and correct premultiplied-alpha display compositing.

The private dataset is `hasnatkhan010/veriview3d-navi-third-appearance-v1`; its private status was verified with the authenticated API. Kernel: `hasnatkhan010/veriview3d-navi-third-appearance`, version 1. The runner verifies the exact manifest and every packaged input before training, hashes its outputs, and reports each branch's checkpoint, loss trace, runtime, and allocated VRAM.

## Scoring and inspection

`python scripts/evaluate_navi_third_appearance.py` checks completion, the frozen package, initialization/checkpoint/render hashes, source annotations, and all eight filenames at both checkpoints. It reports full-frame PSNR, foreground PSNR, SSIM, and silhouette IoU. Prediction RGB is already premultiplied by alpha; it is composited on white as `RGB + (1-alpha)`. Reference photos use straight-alpha compositing. The local comparison images use the same convention to avoid misleading dark edges.

`python scripts/audit_evidence.py --third-appearance-only --output results/navi_third/appearance_evaluation_v1/independent_audit.json` independently recomputes PSNR, foreground PSNR, and silhouette IoU from all 48 saved renderings using separate PIL/NumPy code. It also checks metric means, paired deltas, splits, checkpoint choice, and matched initialization. SSIM is checked arithmetically, not independently recomputed. Passing these checks validates saved evidence consistency; it does not prove generalization or absence of all historical leakage.

After evaluation and checkpoint export, open `http://127.0.0.1:8000/experiments/navi-third/` with the local app running. It shows every reserved view, every comparison, both checkpoints, and links to the final rotatable Gaussian assets. No metrics are displayed when the local report is missing. The asset view starts from an annotated input camera for navigation only. Source photos, renderings, checkpoints, and splats stay in ignored private storage.

## Result status

The GPU job is running. No appearance score or visual-quality conclusion is available yet.
