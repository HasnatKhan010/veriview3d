# Completion plan and current limits

The deliverable is a usable BSCS application with a measured reconstruction engine. A collection of demonstrations or failed ablations does not complete it.

## Immediate implementation sequence

1. Connect capture sessions to private reconstruction jobs, real queue/run states, checked exports and the viewer. Retain immutable input snapshots so a retake cannot silently change an active job. Verify a real cloud job through this path.
2. Add predicted-mask inspection and correction before relying on 3D output. The five-photo paperweight exposed holes in foreground masks and lost body shape. This is a pipeline defect to address, not an acceptable final model.
3. Improve or replace the reconstruction adapter against a fixed development comparison. Stop adding unrelated dataset demonstrations. A change must produce a visible improvement and pass saved-pixel/geometry checks appropriate to its output before adoption.
4. Freeze the resulting workflow and test separate objects, capture conditions and edge cases. Unsupported cases should produce actionable recapture/failure messages. Human bodies and accurate editable meshes require separate adapters and evidence.
5. Finish the report, module ownership, demonstration, reproducibility package and defense with claims that match verified results.

## Acceptance criteria

| Deliverable | Evidence needed | Current state |
| --- | --- | --- |
| Capture and boxes | Upload, retake, version-linked boxes, session restore | Implemented; actual browser restored four uploaded photos and all four boxes after reload |
| Reconstruction jobs | Real private submission, status, validated result attached to the original snapshot | Browser started job `415cc41688e74de59e4e0fecd9b7475c`; existing notebook recovered after SDK identity failure; 16 outputs validated; actual result page and rotating asset inspected. Later approved-mask job `7b9e08e9a6c349d091b6d77d29c90e80` completed uninterrupted private submission and 19-file validation; its actual asset was inspected and failed visual quality. |
| Mask reliability | User can inspect/correct incorrect masks before accepting reconstruction | Editor implemented; actual browser add/erase, saved version persistence, binary/original views and approval gating inspected on public paperweight masks. Real segmentation-only output passed validation. A fresh review was corrected and approved in the browser, with exact snapshot hashes checked. Approved-mask reconstruction completed after uninterrupted private submission; all 19 outputs passed validation and the actual saved asset loaded and rotated in the browser. Visual quality failed: substantial blur and stretched geometry remain. |
| Useful 3D asset | Multiple directions preserve object structure and meaningful detail | Current baseline fails on box hardware and paperweight body. Matched 1024 training completed with 19 validated artifacts and exact shared starting arrays, but failed visual quality; default remains 512. See [resolution evidence](./TRAINING_RESOLUTION.md). |
| Viewer/export | Actual saved model loads, rotates and matches verified checkpoint | Verified public baseline assets |
| Quality assessment | Input diagnostics distinct from unseen-image and geometry measurements | Research scoring implemented; product gate not calibrated |
| Final validation | Frozen independent cases, failures included, truthful report | Outstanding |

The first completed product scope is one stationary rigid object from four or five guided photos. Broader categories remain a product vision. Accepting arbitrary images cannot establish accurate reconstruction of everything they show.

The next result should demonstrate progress along this sequence. Small metric gains alone do not satisfy the visual-quality requirement.
