# NAVI rhino Gaussian density diagnostic

**Declared before the new GPU fit.** The same rhino scene has already guided development, so this is an engineering experiment rather than an untouched benchmark.

The four-image known-camera Gaussian result is recognizable but visibly soft. Its [training script](kaggle/navi_rhino_gsplat/run.py) keeps exactly 20,000 Gaussians throughout fitting. This trial changes **only the density rule** to gsplat 1.3.0's `DefaultStrategy` for duplication, splitting and pruning. It uses the same four cropped RGB/mask inputs (IDs 6, 13, 14, 22), annotated training cameras and mask-carved 20,000-point initialization, seed 42, 512-pixel targets, optimizer rates, L1 plus 0.2 alpha loss, 3,000 steps and eight frozen held-out views (17, 18, 23, 25, 27, 28, 29, 30). Colors remain view-independent RGB logits. No held-out image or score controls training.

`DefaultStrategy` uses its default growth/pruning thresholds, refines every 100 steps after step 500 until step 2,500, and stops further refinement once the current count reaches 80,000. The latter is a T4 resource guard, not a target count. The 500-step checkpoint should be approximately the same as the fixed-density baseline because growth has not started. At 3,000 steps, evaluate full-frame PSNR, foreground PSNR, SSIM and alpha silhouette IoU with the same script; inspect rear/front held-outs and the local rotatable appearance asset for spikes, duplicate parts and sharpness. The existing fixed-density 3,000-step result is **19.182 dB, 18.261 dB, 0.886, 0.878** across those metrics.

A useful improvement requires a visible detail gain on at least six of eight held-out views without severe new spikes or missing main parts, plus no drop of more than 0.5 dB in mean foreground PSNR or 0.02 in mean silhouette IoU. Report failures, time, count and memory regardless. A successful oracle-camera result would still be an appearance ceiling; the VGGT-camera branch has a separate geometry problem. If it works, repeat this density rule with VGGT cameras under the same four-photo protocol; if it fails, investigate view-dependent color and camera calibration separately rather than claiming that merely adding Gaussians solves blur.

The implementation follows the [pinned gsplat v1.3.0 strategy](https://github.com/nerfstudio-project/gsplat/blob/v1.3.0/gsplat/strategy/default.py) and [trainer call order](https://github.com/nerfstudio-project/gsplat/blob/v1.3.0/examples/simple_trainer.py). Media and checkpoints remain in ignored local/private storage. The numerical baseline above is retained as it was written **before** the GPU trial; the corrected compositor and result scores are explained below.

## Result: more contrast, incomplete blur fix

Private Kaggle kernel `hasnatkhan010/veriview3d-navi-rhino-gaussian-density-trial` version 1 completed on a Tesla T4. The density strategy grew from 20,000 to **28,069** Gaussians; it did not hit the 80,000 guard. Total runtime was **1,274.82 s**, predominantly first-use CUDA compilation. The reported **0.076 GB** is PyTorch allocated tensor memory, not total runtime or compiler VRAM. The pre-growth 500-step output closely matched the fixed baseline (19.303 versus 19.345 dB corrected full-frame PSNR), a useful implementation check.

| 3,000-step method | Full-frame PSNR dB | Foreground PSNR dB | SSIM | Silhouette IoU |
|---|---:|---:|---:|---:|
| Fixed 20,000 | **19.376** | 17.963 | **0.889** | **0.878** |
| Densified 28,069 | 19.045 | **18.038** | 0.881 | 0.870 |

An 11×11-eroded foreground Laplacian diagnostic found mean contrast ratio to reference rising from **0.193** to **0.559**, higher on all eight held-out views. The mean aligned-edge correlation barely changed (**0.01385** to **0.01493**). Visual inspection of views 29 and 30 shows stronger wrinkles alongside extra wisps/spiky edges. The foreground PSNR gain and silhouette loss stay within the predeclared numerical guard, while full-frame PSNR and SSIM decline. This is a **mixed result**: the detail criterion looks promising, but the artifact clause is subjective and the evidence does not justify declaring blur solved. Increased splat count should not be carried into the estimated-camera branch without an artifact-control experiment. The `.splat` is available locally for direct rotation at `/demo/rhino-densified`; it is an appearance asset, not geometry.

The table uses the corrected premultiplied-RGB evaluator. The earlier table showed 19.182/18.821 dB full-frame PSNR for fixed/densified branches because it multiplied gsplat RGB by alpha twice at edges. Re-scoring the unchanged PNGs changed the values but preserved the mixed conclusion and the originally declared gate.

Reproduce scoring with `python scripts/evaluate_navi_gsplat.py --output-dir results/navi_rhino/densify_kaggle` and the diagnostic with `python scripts/measure_navi_detail.py --output-dir results/navi_rhino/densify_kaggle`. Outputs remain ignored. A subsequent approach needs better camera consistency and a surface/appearance representation able to preserve edges without inventing spikes.
