# Private capture-to-foreground package

The browser capture page stores four or five normalized PNGs and one manually drawn whole-object box per photo. Once every photo has a current box, **Download segmentation package** provides the private ZIP directly. The button stays disabled for fewer than four photos or a missing box; the server also rejects an incomplete request. The local CLI offers the same format:

```powershell
python scripts/export_capture_foreground.py SESSION_ID
```

The ZIP appears in ignored `results/capture_packages/`. It contains `capture_manifest.json` and only `photo_1.png` through `photo_4.png` or `photo_5.png`. The manifest records exact photo SHA-256s, dimensions and normalized/pixel boxes. Export fails if a box is missing or refers to an older photo. No camera parameters, reference masks, reserved images, original local paths or session ID are included inside the ZIP. **The ZIP still contains the photos; keep it private.**

The browser endpoint builds a temporary ZIP and removes that server copy after transfer or validation failure. The browser's downloaded ZIP remains on the user's computer. A server crash during transfer could leave an ignored temporary file under `results/export_temp/`; inspect that directory when handling private data.

`kaggle/capture_foreground/run.py` is a pinned SAM 2.1 Tiny box-prompt job. It checks filenames, dimensions, digests and boxes before inference. It accepts the ZIP itself or Kaggle's automatic expansion into five or six files. The output should include one binary PNG mask per photo and a JSON provenance report. The model's predicted IoU score is recorded as a model output, not a verified quality measure.

The job requires a private Kaggle dataset, a T4 GPU and Internet access to download the pinned source and checkpoint. The metadata under `kaggle/capture_foreground/` points to a **private development dataset** in the configured account; replace that dataset source when processing a different private session. Do not upload personal capture photos publicly. The current code does not estimate camera poses, reconstruct a surface, or feed its masks into the end-to-end renderer.

## Verification, 25 September 2026

- `python -m pytest -q` passes the package tests, including four-photo content integrity, exclusion of masks/cameras, missing/stale-box rejection and both ZIP/folder validation paths.
- A real headless Edge flow uploaded four 240×180 synthetic photos, confirmed that download was blocked until all four boxes were saved, downloaded the ZIP, and passed it through the same `--validate-only` GPU-input checker. A replacement disabled export again until that photo receives a new box. An incomplete direct HTTP request returned 400, no JavaScript page errors occurred, and no server export temp files remained. These synthetic images test the UI and package path, not mask or reconstruction quality.
- Four full-resolution NAVI rhino input photographs were passed through the actual local session store and exported as a **44,839,617-byte** ZIP; all four images are 4032×3024. The private synthetic development session was then deleted. `python kaggle/capture_foreground/run.py --validate-only results/capture_packages/navi_rhino_four_box_demo.zip` passed. This is a packaging check on previously used development photos, not new-object validation.
- The Kaggle dataset `hasnatkhan010/veriview3d-private-capture-foreground-v1` was checked through the authenticated API with `is_private=True` before kernel submission. Kaggle displayed exactly the manifest and four photos after expanding the ZIP. [Private kernel version 1](https://www.kaggle.com/code/hasnatkhan010/veriview3d-capture-foreground-sam2) completed on a Tesla T4 in **28.143 seconds**, with **0.584 GiB peak PyTorch allocated VRAM**. The downloaded JSON and four PNGs passed the local hash, schema and size checks; the Kaggle CLI emitted a Windows log-encoding error after downloading all expected output files.

For this same rhino development object, local scoring against the official NAVI masks gave IoU **0.953477, 0.971566, 0.974553, 0.957316** across frames 6, 13, 14 and 22 (mean **0.964228**, minimum **0.953477**). Official masks were used only after GPU inference. The numeric-only [evaluation snapshot](./evidence/capture_foreground_2026-09-25.json) contains input/output/reference hashes, per-view precision/recall and GPU provenance. Reproduce locally with:

```powershell
python scripts/evaluate_capture_foreground.py --package results/capture_packages/navi_rhino_four_box_demo.zip --uploaded-package data/capture_foreground_upload/capture.zip --outputs results/capture_foreground/gpu_v1 --references data/navi_rhino/multiview-08-pixel_4xl/masks/006.png data/navi_rhino/multiview-08-pixel_4xl/masks/013.png data/navi_rhino/multiview-08-pixel_4xl/masks/014.png data/navi_rhino/multiview-08-pixel_4xl/masks/022.png
```

The previous [NAVI box experiment](./NAVI_BOX_FOREGROUND.md) used a separate eight-image input package at 1024-pixel resolution. Its IoU numbers do not automatically apply to this full-resolution export or to new phone photos. The later [real-phone feasibility gate](./NEXT_EXPERIMENT.md) remains open.

The local demo ZIP was repacked with fixed ZIP metadata after upload so future exports have repeatable byte hashes. The evaluator confirms that every manifest/photo byte in this repack equals the actual uploaded ZIP; the numeric snapshot retains both ZIP hashes.
