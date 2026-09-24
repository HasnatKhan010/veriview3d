# Phone-camera calibration pilot

The synthetic Lego experiment showed a substantial focal-length error from
the first pose estimator. A physical phone-camera calibration is now an early
pilot step. This procedure has not yet been validated on the team's phone.

1. Print a flat checkerboard. Count **inner corners**, not squares, and measure
   one printed square edge in millimetres. A 10×7 square board has 9×6 inner
   corners.
2. Take at least 12 sharp photos with the same rear camera, focal/zoom setting,
   focus mode, resolution and orientation intended for object capture. Move and
   tilt the board so it appears near the image centre and edges, at varied
   distances. Keep the whole board visible; avoid glare and motion blur.
3. Store those photos in an ignored local folder such as `data/calibration/`.
   Run:

```powershell
python scripts/calibrate_camera.py data/calibration --columns 9 --rows 6 --square-mm 25
```

The JSON report lists accepted/rejected photos, the camera matrix, distortion
coefficients and per-photo reprojection error. A small training reprojection
error is not enough by itself: reserve additional board photos for a later
validation check, and inspect coverage across the image. Recalibrate when
camera, zoom, resolution, focus behavior or orientation changes.

For captured object photos in `data/object_01/`, run:

```powershell
python scripts/undistort_capture.py results/camera_calibration.json data/object_01
```

This writes undistorted PNGs and their matching effective camera matrix to
`results/undistorted/manifest.json`. It refuses to overwrite existing photos.
The current VGGT trial still predicts its own intrinsics; the calibrated
matrix is a controlled input for the upcoming camera-ablation and phone-photo
pilot, not yet an end-to-end improvement claim.
