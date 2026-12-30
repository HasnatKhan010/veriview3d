# VeriView3D handoff

The supported demonstration is a visual reconstruction of one stationary rigid object from four or five overlapping, same-lens photos. Start with the [local capture and Colab instructions](README.md#reconstruct-on-colab). The hosted studio shows a synthetic capture exercise, measured results and the two larger scenes. Private sparse models stay local.

## Verified workflow

| Step | Verification |
| --- | --- |
| Capture | The folder packer prepared four rhino photos. The local review page exported five paperweight photos with approved masks. Both the 512- and 756-pixel inputs, masks and focal matrices from the review matched the archived input arrays. |
| T4 reconstruction | The notebook setup and reconstruction commands ran in a fresh free Colab runtime using the CLI. The four-photo run produced 120,340 Gaussians and the five-photo run produced 121,480. Both used the notebook's original-resolution mode, staged refinement and guided texture. [Saved result checks](evidence/colab_handoff.json) record file hashes and point counts. |
| Download | Both archives contained the model and camera summary. The models passed byte-count, finite-coordinate and positive-scale checks. Colab's interactive upload and download widgets were not exercised in this CLI test. |
| Evaluation | [Staged refinement](JOINT_GEOMETRY.md) was tested with 24 reserved photos of three development objects. That comparison uses previously selected modes for each object. The separate notebook checks above demonstrate the workflow and do not add new accuracy measurements. |
| Viewing | The local sparse previews support rotating the same model across fit versions. The Railway and Bonsai public viewers were checked in WebGL and Lite modes. |

The project is ready for a research demonstration. The latch can stretch, lettering can blur and thin legs can merge. Camera rotation errors increased for two objects. Independent captures, metric dimensions, hidden surfaces and unrestricted object categories remain unverified.

## Earlier application acceptance plan

The original product criteria below describe the earlier Kaggle adapter. The Colab path is a separate option.

The deliverable is a usable application with a measured reconstruction engine. A collection of demonstrations or failed ablations does not complete it.

## Immediate implementation sequence

1. Connect capture sessions to private reconstruction jobs, real queue/run states, checked exports and the viewer. Retain immutable input snapshots so a retake cannot silently change an active job. Verify a real cloud job through this path.
2. Add predicted-mask inspection and correction before relying on 3D output. The five-photo paperweight exposed holes in foreground masks and lost body shape. This is a pipeline defect to address, not an acceptable final model.
3. Improve or replace the reconstruction adapter against a fixed development comparison. Stop adding unrelated dataset demonstrations. A change must produce a visible improvement and pass saved-pixel/geometry checks appropriate to its output before adoption.
4. Freeze the resulting workflow and test separate objects, capture conditions and edge cases. Unsupported cases should produce actionable recapture/failure messages. Human bodies and accurate editable meshes require separate adapters and evidence.
5. Finish the report, module ownership, demonstration, reproducibility package with claims that match verified results.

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
