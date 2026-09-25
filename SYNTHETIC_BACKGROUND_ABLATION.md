# Does transparent-background handling affect four-photo cameras?

The existing synthetic VGGT job converted each RGBA source directly to RGB, dropping alpha but retaining any RGB values under fully or partly transparent pixels. This input preparation was not previously isolated. Before another GPU run, `benchmarks/synthetic_background_camera_v1.json` fixes the same four inputs and eight reserved IDs for drums, ficus and ship, plus two additional preprocessing arms:

- **Alpha black:** composite source RGB over black using the original alpha. This tests the effect of removing hidden background RGB relative to raw conversion.
- **Alpha white:** composite over white using the same alpha. Its comparison to alpha black isolates background color after hidden RGB is removed.

The previously completed raw-conversion camera/hull result is the baseline. The same pinned VGGT model and source, image order, four annotated input-center Sim(3) gauge, 96³ mask hull, 400-pixel carving, 800-pixel reserved masks and seven-pixel rasterizer apply to each arm. The private Kaggle job will mount only the existing 12 input RGBA images and manifest; no reserved view enters inference. The primary outcome is alpha-white minus raw estimated-camera mean IoU over all eight reserved views, reported separately for every scene. Black-minus-raw and white-minus-black are secondary explanatory contrasts. Report worsening outcomes and all per-view numbers.

This was motivated by known four-photo failures, so it is a **post hoc development experiment**, not an untouched test. Compositing uses the dataset's oracle alpha mask. A phone implementation would need a reliable segmenter or a different preprocessing path; this experiment cannot validate that stage, appearance quality or an editable mesh.

**Path correction before scoring:** The new kernel reused the original camera runner's output filename, `synthetic_camera_transfer_report.json`. The two hull-spec paths initially named `synthetic_background_camera_report.json`; they were corrected to the actual filename after GPU inference but **before any reserved-view scoring**. No images, model settings, frozen IDs, outcome metrics or comparison rule changed.
