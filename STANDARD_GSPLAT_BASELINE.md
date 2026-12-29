# Established Gaussian trainer: quality baseline

## Status: GPU completed; independent validation and visual review completed

Completed 27 September 2026. The corrected run produced a real native Gaussian railway model. Independent validation passed, all 38 reserved comparisons were inspected, and the actual model was freely rotated. This is a completed **many-view provided-SfM appearance benchmark**, with visible failures. It does not establish four/five-photo reconstruction quality. Product engine/defaults remain unchanged.

## Measured result and quality decision

| Measurement | Actual value and scope |
| --- | --- |
| Saved checkpoint | Step 29,999; reloaded before final metrics, renders, trajectory and export |
| Native model | 1,099,537 Gaussians; full degree-three spherical harmonics |
| Independent PNG PSNR | 21.7492 dB; all 38 reserved RGB-loss views |
| Float-render scores | PSNR 21.7298 dB / SSIM 0.8093 / Alex LPIPS 0.1670; reported by the saved-checkpoint GPU evaluation |
| Range of PNG PSNR | 13.6082–26.8068 dB; poorest view 00265, highest 00233 |
| Runner duration | 4,315.243 seconds (71.92 minutes), including input retrieval, dependency setup/fresh restart, CUDA compile, training, evaluation, trajectory and export; excludes queue/startup and local download |
| Training interval | 3,962.943 seconds (66.05 minutes), including compilation, training-time evaluations and trajectory generation |
| Memory | 1.926 GiB peak PyTorch-allocated memory; not total GPU memory |
| GPU | Tesla T4; Torch 2.10.0+cu128; 30,000 steps |

**Decision:** useful appearance baseline and interactive demonstration; **fails a claim of uniformly sharp, complete freely navigable geometry**. Many views preserve train paint, lettering, vents and major structure. Vegetation/sky/ground smear; thin couplers/railings soften; close view 00265 has severe blur/mismatch. Free orbit reveals obscuring floaters, streaked ground and poorly supported angles. Neither metric scores nor a Gaussian asset establish a watertight mesh or measurement accuracy. No matched sparse-input comparison has yet established an improvement of our product engine.

[Our actual camera-path animation](./docs/assets/standard-gsplat/trained-train.gif) · [Highest/lowest score pairs](./docs/assets/standard-gsplat/best-worst.png) · [Native-viewer proof](./docs/assets/standard-gsplat/native-reset.png) · [Off-capture failure](./docs/assets/standard-gsplat/native-off-capture.png).

Independent checks matched all 305 official input files, all 301 normalized camera poses/intrinsics/identities, all 182,686 initial SfM points/colours, ordered saved 263/38 indices, every native PLY parameter against the exact checkpoint, and all 49 saved artifact hashes. Every reserved reference half matches its original photo within one quantization level. Independent PNG PSNR differs from float PSNR by 0.0194 dB. SSIM/LPIPS are saved GPU-reported values, not independently recomputed here. The numeric validator deliberately leaves manual quality pending; the separate completed visual-review record supplies that inspection without altering original cloud reports.

[Numeric validation](./evidence/standard_gsplat_validation_2026-09-27.json) · [Completed identity/artifact/visual evidence](./evidence/standard_gsplat_completed_2026-09-27.json). Original data/checkpoint/PLY and all 38 full-resolution pairs remain in ignored local/private storage. Historical failures below remain part of the record.

The first run ended with Kaggle `ERROR`. Its saved log identifies a pip dependency conflict: [`nerfview==0.0.2` package metadata](https://pypi.org/pypi/nerfview/0.0.2/json) requires exactly `viser==0.2.1`, but our runner pinned `viser==0.2.7`. This was a setup error. Download and setup consumed 203.896 seconds inside the runner, excluding queue/startup. Training never started; there is no checkpoint, render, quality score or rotating railway reconstruction to inspect. All 305 cloud input hashes were independently matched to the local official files. [Failure evidence](./evidence/standard_gsplat_failure_2026-09-27.json) preserves report/log hashes.

The editable source now pins `viser==0.2.1`. A PyPI metadata audit checks every direct pin, requested extras and Linux Python 3.12 runtime markers, and finds no direct-pin conflict. Two regression tests reproduce the actual failure and check extras/platform requirements. This audit does **not** establish complete dependency resolution, imports, CUDA compilation or training success. The failed notebook and its frozen source remain intact. The first private CPU preflight (v2) caught local-package shadowing and a stale NumPy ABI import after installation. The revised CPU preflight (v3) marks the local upstream datasets package explicitly, verifies its import path, and starts the same script in a fresh interpreter after setup. It passed in 146.511 seconds, importing the actual trainer and loading every image; all 305 input files, six upstream source hashes and ordered 263/38 split were independently checked. This does not establish CUDA or training success. [CPU pass evidence](./evidence/standard_gsplat_preflight_pass_2026-09-27.json). [Environment recovery evidence](./evidence/standard_gsplat_environment_recovery_2026-09-27.json). After that gate passed, exactly one corrected private GPU notebook was submitted: `hasnatkhan010/veriview3d-standard-train-v3`, frozen SHA-256 `50b759836e6f1fd7292ff3383adb5f61dfd282d4e8721212492367c88e9f87ec`, reproducible from commit `f64ad170fe39bd926b5a2c51a8529ed0c49e66ac`. Its remote source/private/GPU settings were verified, and Kaggle subsequently reported COMPLETE. The verified trained result and metrics are recorded above. [Corrected submission](./evidence/standard_gsplat_corrected_submission_2026-09-27.json).

The preserved failed first GPU notebook is `hasnatkhan010/veriview3d-established-trainer-railway-baseline-v1`. Its source SHA-256 is `36323fe2678af788cd0b5a2bf6d0c9ecad08003bec0bc196510cc755803a2940`. The authenticated remote source, privacy, GPU setting and empty attached-dataset list were verified after submission. Kaggle assigned a slug from the initial title; the returned identity was recovered and verified without a second submission. Future prepared titles match the requested slug.

The independent official source retrieval is complete: 305 files, 301 photos, 301 decoded camera poses and 182,686 finite SfM landmarks. [Source evidence](./evidence/standard_gsplat_reference_2026-09-27.json) records the local manifest and camera/point hashes. The [viewer compatibility check](./evidence/native_gaussian_viewer_2026-09-27.json) loaded and freely rotated the earlier rhino model; it does not establish railway or reconstruction-quality success.

## One sequence toward a better engine

1. **Establish a quality ceiling:** train a maintained implementation with plentiful observations and reliable dataset cameras. Validate its saved checkpoint, reserved renders and actual rotating native asset.
2. **Compare engines on matching inputs:** after the ceiling passes, use the same object, training images, reserved references and cameras for our current adapter versus the established implementation. Do not call a different scene or larger input count a sparse-view improvement.
3. **Separate camera failure from appearance failure:** repeat the successful matched comparison with input-only estimated cameras and initialization. Avoid importing points triangulated from reserved RGB into a sparse-input claim.
4. **Adopt only a verified useful improvement:** retain the working capture/job/mask-review modules and replace or strengthen the reconstruction adapter after the matched quality gate passes. Extra-photo capture can be offered separately; the existing four/five-photo mode must expose its limits.

This is a bounded engine decision, not a new collection of unrelated demonstrations. No claim is made that this implementation is universally best or that arbitrary objects can be accurately reconstructed from four photos.

## Frozen many-view run

| Setting | Value |
|---|---|
| Dataset | Official 3DGS prepared Tanks and Temples `train` capture |
| Source | [Official implementation/dataset links](https://github.com/graphdeco-inria/gaussian-splatting) |
| Capture | 301 railway-scene photos plus provided COLMAP poses/points |
| Supervision | Sorted filenames; every eighth image reserved: 263 train / 38 reserved RGB views |
| Trainer | `gsplat` v1.3.0 `examples/simple_trainer.py`, commit `507f26e118afb78ef0224ad5e0d0701f1b973853` |
| Training | 30,000 steps, seed 42, original supplied image size, L1/SSIM loss |
| Representation | Degree-three spherical harmonics; adaptive Gaussian splitting/pruning |
| Resource choice | Single T4, packed rendering; pose and appearance-embedding optimization disabled |
| Source preservation | Six fetched upstream file hashes checked before imports; installed package versions recorded |
| Input preservation | Verified HTTPS ranges select only train images/cameras; ZIP CRC checks; every extracted file hash recorded |

The official prepared archive is 682,628,995 bytes. Selecting its train members avoids downloading unrelated truck and indoor scenes. The 305 selected files include 301 photos and four camera/point/configuration files. The original dataset poses, point geometry and point colours come from the complete capture, including reserved images. Reserved RGB is excluded from the Gaussian image loss, **but initialization can already contain information from those images**. This is a provided-SfM appearance ceiling, not a strict end-to-end unseen-image or input-only camera/geometry benchmark.

The original trainer saves before the final optimizer update. We reload that exact saved checkpoint and regenerate `verified_*.png` and metrics before exporting. This avoids accidentally showing one model while scoring another.

## Evidence gate before reporting success

- Verify remote source/private identity and saved output hashes.
- Independently retrieve the official scene and match every photo/camera file hash.
- Check the sorted 263/38 split, all saved normalized cameras and camera intrinsics against the original COLMAP binaries.
- Check every native PLY spherical-harmonic coefficient, position, log scale, opacity and rotation against the checkpoint.
- Inspect all 38 reserved reference/render pairs and independently recompute PSNR. PNG quantization can differ slightly from float-render scores.
- Load and rotate the actual native SH PLY in several directions; record blur, missing structure, floaters and view limits. Camera-path video is additional evidence, not a substitute for free rotation.
- Keep image fidelity separate from mesh/geometry accuracy. Record actual runtime scope and PyTorch allocated memory, without presenting it as total GPU memory.

`validate_standard_gsplat.py` performs the independent file/camera/export/render checks. It deliberately leaves visual quality unverified pending inspection.

## Native viewer and reproducibility

The native `model-sh3.ply` retains directional colour. `preview-dc.splat` is a separately labelled compatibility preview; it drops higher SH coefficients because the older WebGL viewer does not support them. The pinned [Spark](https://sparkjs.dev/docs/) viewer supports native Gaussian PLY. All renderer modules/notices are stored locally and hash-checked; model data is served only on loopback. No external reference model loads when the reconstruction is missing.

```powershell
python scripts/audit_standard_dependencies.py kaggle/standard_gsplat_train/run.py --report results/standard_gsplat/dependency_audit_corrected.json
python scripts/prepare_standard_gsplat.py results/standard_gsplat/preflight_v3/kernel --mode preflight --revision 3
# GPU preparation refuses a failed/pending preflight or any changed source.
python scripts/prepare_standard_gsplat.py results/standard_gsplat/trial_v3/kernel --revision 3 --preflight results/standard_gsplat/preflight_v3
# Exactly one explicit submission; requires the configured authenticated Kaggle SDK.
python scripts/run_standard_gsplat.py results/standard_gsplat/trial_v3 --action submit
# Subsequent calls recover the exact saved source/identity; never repeat submit.
python scripts/run_standard_gsplat.py results/standard_gsplat/trial_v3 --action status
python scripts/run_standard_gsplat.py results/standard_gsplat/trial_v3 --action download
python scripts/fetch_standard_reference.py results/standard_gsplat/reference_train
python scripts/validate_standard_gsplat.py results/standard_gsplat/trial_v3/output results/standard_gsplat/reference_train --report results/standard_gsplat/trial_v3/validation.json
python scripts/fetch_native_gaussian_viewer.py
python scripts/serve_native_gaussian.py results/standard_gsplat/trial_v3
```

The preparation command rejects an existing submission record. A lost API response requires source/identity recovery, not blind resubmission. No credits reset, subscription change or purchase is used. Inputs, full checkpoints and models stay outside Git. The current product engine/defaults remain unchanged until a matched sparse-input comparison supports adoption.
