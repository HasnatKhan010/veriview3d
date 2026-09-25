# Local object boxes for capture photos

The localhost capture page now lets a student draw a rough box around the **whole visible object** in each stored photo. Open `http://127.0.0.1:8000/`, upload photos, choose **Mark object in photo N**, drag a rectangle over the preview and save. The box is a manual prompt for a later segmentation step. It is **not** a segmentation mask, a checked coverage score, or a completed 3D reconstruction.

Each box uses normalized `[left, top, right, bottom]` coordinates from 0 to 1 in the already orientation-corrected PNG. The local session keeps `box_N.json` next to `photo_N.png` under ignored `data/sessions/`. The JSON records a SHA-256 of those exact PNG bytes. The browser sends the photo version it saw; the server rejects a stale version. Replacing a photo removes its box. A malformed replacement preserves both the original photo and its box. Deleting a session deletes both. No box or photo is committed to GitHub.

## Verification, 25 September 2026

- `python -m pytest -q`: **41 passed**, including valid and invalid box coordinates, binding to normalized photo bytes, stale-version rejection, failed replacement preserving the box, successful replacement clearing it, and deletion cleanup.
- `node scripts/smoke_capture_browser.cjs`: passed in headless installed Microsoft Edge against the real localhost server. It drew and saved a box on a generated 240×180 PNG, checked the returned coordinates, rejected an invalid box, replaced that photo, confirmed box invalidation, rejected the prior photo version, then deleted the session. No page errors were observed.
- The report page screenshot was inspected locally at `results/capture-object-box-browser.png`; this ignored file is not a dataset result.

The browser smoke uses the bundled Playwright package when it is on `NODE_PATH`. It creates and deletes a private synthetic-photo session. These checks prove the local box control and version binding for the tested path. They do not measure whether a person draws an adequate object box. The [NAVI prompted foreground pilot](./NAVI_BOX_FOREGROUND.md) used exploratory manually placed boxes and private GPU segmentation; the app is not yet wired to run SAM 2 or return masks. Box capture is preparation for that pipeline and for a later three-object, real-phone evaluation.
