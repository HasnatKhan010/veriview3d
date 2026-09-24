# Public-image coverage and remaining validation

Checked 24 September 2026. This is the experiment inventory for a two-student BSCS FYP. Public benchmark images are sufficient for the current engineering and algorithm comparisons; no student phone photographs are needed to run the next benchmark. The target product remains a moving-phone capture workflow, which requires a later, separately consented phone-photo validation.

| Source and local experiment | Image/scene type | What has actually been measured | What remains open |
|---|---|---|---|
| [NeRF Synthetic](https://www.matthewtancik.com/nerf) Lego, via pinned mirror | Rendered, opaque, detailed toy; known cameras | Four-view VGGT feasibility, known/estimated camera contrast, point and Gaussian baselines, eight held-out renders | Synthetic evidence cannot establish phone-photo performance or true object geometry |
| NeRF Synthetic chair, hotdog, mic, drums, ficus, ship | Six distinct rendered scene categories and materials | Frozen four/five-view known-camera visual-hull selection study; drums, ficus and ship input-only ORB/SIFT diagnostics | Three-category VGGT camera transfer, then held-out reconstruction with estimated cameras |
| [NAVI](https://github.com/google/navi) African black rhino | Real fixed object, moving camera, masks and annotated poses | Four input/eight held-out known-camera and estimated-camera Gaussian trials; a generative mesh trial; blur diagnostics | More real objects and a calibrated phone capture; current one-object result does not generalize |
| [CO3D](https://github.com/facebookresearch/co3d) apple | Real handheld/object sequence with camera annotations | Four-photo VGGT partial point-cloud pilot | Held-out render/shape result and category replication |
| [THU-MVS](https://www.aoki.ecei.tohoku.ac.jp/mvs/) Dog | Real turntable object with scan | Four-photo point-cloud and mask diagnostics | Moving-phone transfer; turntable capture differs from the intended user workflow |

The evaluation set is deliberately varied in **appearance, geometry and capture conditions**. It is still narrow: the real-object work covers one NAVI rhino, one CO3D apple and one THU-MVS dog. Reflective, transparent, textureless, thin, deforming and human subjects lack validated end-to-end results. They remain documented stress cases in [CLOUD_AND_EDGE_CASES.md](./CLOUD_AND_EDGE_CASES.md), not promised successes. A single model should not be described as working on “all kinds of pictures” until each category has a meaningful held-out test and an explicit failure policy.

## Immediate benchmark gate

1. Restore Kaggle access and run the frozen drums/ficus/ship camera-transfer job in [SYNTHETIC_CAMERA_TRANSFER.md](./SYNTHETIC_CAMERA_TRANSFER.md). Report all three scenes, GPU, runtime, VRAM and failures. The private input package contains exactly four images per scene and no reserved test images.
2. Evaluate a frozen reconstruction pipeline on the eight held-out views per scene with estimated cameras. Keep the previously measured oracle-camera visual hull as a diagnostic reference, not the product score.
3. Expand the real-object benchmark beyond one NAVI object, with fixed capture IDs, held-out views and category-level failure reporting. Pick objects from an official source whose image and model terms permit the intended private experiment.
4. Once the public benchmark is stable, photograph ordinary student-owned rigid objects with consent and varied phones. Test capture instructions, overlap checks, camera calibration and full end-to-end reconstruction without annotated camera poses. This final gate is necessary for the user-facing claim.

Source photos, derived meshes, splats, weights and dataset packages remain in ignored local/private storage. [THIRD_PARTY.md](./THIRD_PARTY.md) records source and redistribution checks. The combined local cross-check `python scripts/compare_synthetic_fifth_evidence.py` verifies that the four/five-view overlap reports and prior held-out oracle-hull report use identical frozen scene IDs; it cannot make a camera-transfer claim.
