# Capture review and single-photo retakes

Run `python scripts/run_local_app.py` and open `http://127.0.0.1:8000/`. Start a session, choose four or five JPG/PNG photos, and review the per-photo flags and advice. Each saved photo has a replacement control, including when all five slots are occupied. An invalid replacement leaves the previous normalized photo intact. Deleting the session removes its stored photos.

The UI locks new-session, upload, replacement and deletion controls during an operation. A batch larger than the remaining capacity is rejected before upload. A partially failed batch reports how many responses confirmed success, clears the selection to prevent blindly submitting it twice, and attempts to reload the report. This is a single-page local prototype; multi-client concurrency and crash recovery are not validated.

## Verification on 25 September 2026

- `python -m pytest -q`: **38 passed**, including replacement at five-photo capacity, invalid replacement preserving original bytes, stable photo order, unchanged other photo, temporary-file cleanup, orientation normalization and image rejection.
- `scripts/smoke_capture_browser.cjs`: passed in headless installed Microsoft Edge against the real localhost server. Checks six-photo rejection without persistence, a delayed five-photo upload with conflicting controls disabled, report rendering, failed replacement recovery, successful replacement at capacity, and deletion. No JavaScript page errors were observed. The deliberately tiny PNG fixture exercises warnings, not 3D reconstruction or detector accuracy.
- A separate HTTP smoke checked create/add/replace/error/delete responses. The local full-page screenshot was visually inspected for report text and control layout; it remains ignored under `results/capture-retake-browser.png`.

The optional browser smoke requires Node and the `playwright` package. With that package on Node's module path and the server running:

```powershell
node scripts/smoke_capture_browser.cjs
```

It defaults to installed Edge; set `BROWSER_CHANNEL=chrome` for installed Chrome. Set `CAPTURE_SCREENSHOT` to a local PNG path to save a screenshot. The smoke creates and deletes its own synthetic-photo session.

## What this establishes

The capture and retake controls function for the tested cases. Advice is based on existing provisional heuristics. A plain sharp object can trigger the blur flag, repeated background can trigger similarity, and bright/dark object materials can trigger exposure flags. The system does not yet verify subject identity, useful camera coverage, accurate masks, or successful 3D reconstruction. No improvement in reconstruction quality from these instructions has been measured.
