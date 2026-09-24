# Open the current results

The Kaggle experiments are **private** under the account `hasnatkhan010`. A direct
Kaggle URL may show “page not found” when the browser is signed out or using a
different account. The Kaggle CLI is authenticated to this account in the current workspace.

To inspect them on Kaggle, sign in as `hasnatkhan010`, open **Code → Your Work**,
and search for `VeriView3D Lego Four View Trial`. The private URL is:

https://www.kaggle.com/code/hasnatkhan010/veriview3d-lego-four-view-trial

The same outputs are already downloaded in this workspace, so Kaggle's page is
not needed to review the result:

- `results/lego_object_trial/preview.png`: three views of the VGGT point cloud.
- `results/lego_object_trial/lego_report.json`: timing, VRAM, pose consistency.
- `results/lego_object_trial/lego_four_view_points.ply`: raw point cloud.
- `results/visual_hull_baseline/report.json`: held-out silhouette baseline.
- `results/visual_hull_baseline/r_50_overlay.png`: example agreement/error map;
  green is agreement, red is extra reconstructed silhouette, blue is missed object.
- `results/lego_object_trial_v2/camera_estimates.json`: exported VGGT input cameras.
- `results/visual_hull_vggt_fixed_grid/report.json`: controlled estimated-camera score.
- `results/visual_hull_vggt_gt_focal/report.json`: oracle focal-length ablation.
- `results/point_splat_baseline/report.json`: eight-view point-rendering metrics.
- `results/point_splat_baseline/r_50.png`: example unseen-view point render.

For an interactive rotation, run `python scripts/run_local_app.py`, open
`http://127.0.0.1:8000/viewer/`, and click **Load local Lego trial**.

The `results/` and `data/` folders are deliberately ignored by Git. Do not
publish the source dataset images or the notebook publicly until source-data
redistribution rights and the intended sharing scope are verified.

For a fresh local benchmark run, download the same pinned public Lego frames and
run the baseline:

```powershell
python scripts/fetch_lego_benchmark.py
python scripts/evaluate_visual_hull.py
```

This is a silhouette baseline with known synthetic cameras. It does not measure
the quality of a VGGT mesh or a realistic novel-view render.

## NAVI real-object rhino pilot

The new private Kaggle jobs are [VGGT four-view trial](https://www.kaggle.com/code/hasnatkhan010/veriview3d-navi-rhino-four-view-trial) and [known-camera Gaussian trial](https://www.kaggle.com/code/hasnatkhan010/veriview3d-navi-rhino-oracle-gsplat). If either page says “not found,” use the ignored local outputs below while signed in to Kaggle separately. The GitHub PR includes only scripts and reports, never the source photographs or point clouds.

- `results/navi_rhino/vggt_kaggle/rhino_original_preview.png` and `rhino_white_preview.png`: three angles of each real-object VGGT point cloud.
- `results/navi_rhino/point_heldout/report.json`: eight unseen-view point-rendering metrics for both input-background variants.
- `results/navi_rhino/visual_hull_128/report.json`: five controlled camera/intrinsics silhouette branches; `original_background_estimated_intrinsics/r_017_overlay.png` shows one unseen-view error map.
- `results/navi_rhino/gsplat_kaggle/evaluation.json`: two-checkpoint Gaussian image metrics after the GPU output is downloaded and scored. Its oracle assumptions are documented in `NAVI_BENCHMARK.md`.
- `results/navi_rhino/gsplat_kaggle/rhino_gaussian_centers.ply`: opacity-filtered **Gaussian centers only**, for rotation in the local point viewer. It discards splat size/orientation/blending, so use the checkpoint renders to judge visual quality.
- `results/navi_rhino/estimated_gsplat_kaggle/evaluation.json`: matching estimated-camera Gaussian scores and 16 unseen-view renders. After correcting premultiplied-RGB compositing, the 3,000-step result is 13.827 dB PSNR and 0.616 IoU, versus 19.376 dB and 0.878 for the annotated-camera pipeline.

For interactive rotation, run the local app and use the viewer's **Choose PLY file** control to open `results/navi_rhino/vggt_kaggle/rhino_original_background.ply`. This reads the file locally in your browser; it does not upload it.

For the **Gaussian appearance** instead of point centers, run `python scripts/fetch_splat_viewer.py`, export each downloaded checkpoint, and start `python scripts/run_local_app.py`:

```powershell
python scripts/export_gaussian_splat.py results/navi_rhino/gsplat_kaggle/navi_rhino_gsplat_checkpoint.pt results/navi_rhino/gsplat_kaggle/rhino_oracle.splat
python scripts/export_gaussian_splat.py results/navi_rhino/estimated_gsplat_kaggle/navi_rhino_gsplat_checkpoint.pt results/navi_rhino/estimated_gsplat_kaggle/rhino_estimated.splat
```

Open `http://127.0.0.1:8000/demo/rhino-oracle` or `http://127.0.0.1:8000/demo/rhino-estimated`. The initial angle is a reserved annotated view for navigation; it did not train either model. Drag to rotate. The renderable splats remain local and do not constitute editable meshes.
