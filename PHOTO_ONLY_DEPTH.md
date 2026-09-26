# Predicted-depth initialization experiment

This exploratory follow-up targets blurred faces and hardware in the integrated NAVI box pipeline. It reuses the frozen four-photo inference artifacts, including predicted depth/confidence, camera estimates and SAM2 masks. Annotated masks, geometry and input camera parameters are not used to initialize or train any arm. Reserved annotated cameras are transformed into the original normalized coordinate system only for evaluation rendering, using the already declared input-center alignment.

## Frozen comparisons

All three arms use 20,000 Gaussians, identical predicted training cameras, four RGB/mask inputs, seed 42, gsplat 1.3.0, the fixed optimizer/loss and 3,000-step primary checkpoint (500 diagnostic):

- `hull_average`: original photo-only initialization NPZ, byte for byte.
- `depth_average`: predicted foreground depth samples, with the same all-input projected-color averaging.
- `depth_source`: exactly the same sampled depth XYZ, colored from each point's source photo.

Primary: depth-average minus hull-average. This changes the initialization rule, including equal per-photo allocation, and does not isolate depth from sampling distribution. Secondary: source-photo minus averaged colors under identical positions. Combined candidate versus hull is also reported. Source-photo colors do not prove exact surface geometry or observed hidden texture.

## Version 1 input failure is preserved

Protocol V1 was committed as `1d18e58` before packaging. Its frozen pooled confidence cutoff was 2.6496892. Eligible point counts were 28,638, 30,814, **271**, and 22,977, while the rule required 5,000 from each input. It failed before GPU submission and no fallback was applied. All input eligibility counts and the failed status are committed in `evidence/photo_only_depth_preflight_failure_v1_2026-09-26.json`.

Foreground confidence medians were 2.7802560, 2.6872861, 2.3393655 and 2.6521950. These are model scores, not calibrated accuracy probabilities. The input-only failure motivated a separately versioned rule, not a checkpoint or threshold chosen from held-out candidate results.

## Version 2 and execution status

V2 was committed as `c94b03a` before GPU training. Each input uses its own finite positive-depth foreground confidence median; the original depth-derived padded bounds and every other setting remain unchanged. Eligible counts become 19,040, 27,302, 13,636 and 22,723. Exactly 5,000 are sampled without replacement per input; cross-input geometric overlap is allowed. The original hull color averaging was reproduced exactly before uploading. Repeated package construction reproduced the identical manifest hash.

The dataset is private, verified through the authenticated API. Initial kernel submission received HTTP 409 because its title matched the dataset title. Changing only the kernel title resolved that infrastructure naming conflict; training/data/protocol are unchanged. Private kernel version 1 is running at `hasnatkhan010/veriview3d-depth-initialization-trial-v2`. Kaggle chose the slug from the distinct title; local metadata now uses that authoritative slug without resubmission. Remote metadata confirms privacy/GPU and the downloaded source matches the submitted runner exactly. GPU outputs and quality scores are pending. This is not a product improvement claim.

After outputs are available, run `scripts/evaluate_photo_only_depth.py --source-workspace path/to/private/workspace` and `scripts/audit_photo_only_depth.py --source-workspace path/to/private/workspace`. Both fixed checkpoints and all eight views must be retained. Evaluation verifies checkpoint/render hashes and source annotations before scoring. The independent saved-pixel audit covers PSNR, foreground PSNR and IoU; SSIM arithmetic only. Inspect all directions before interpreting averages. The independent real-phone gate remains open.

CPU tests verify balanced/repeatable sampling, source-versus-average colors, strict failure for empty/invalid inputs, uneven budgets, and the pooled-versus-per-input confidence distinction. The full local suite has 69 passing tests.
