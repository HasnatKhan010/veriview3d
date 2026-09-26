# Mask review before reconstruction

The application now submits a segmentation-only job first. Its pinned SAM 2 source creates masks without running VGGT or Gaussian training. Downloaded masks are checked against the frozen capture, model identity, photo hashes, binary pixels and original dimensions. Empty predicted masks can be inspected and repaired, but cannot be approved empty.

The result page creates a private review over a frozen copy of the capture. The editor overlays foreground on the original photo, supports add/erase brushes, one-stroke undo, discard, save and explicit approval of each current version. Saved masks are canonical grayscale binary PNGs. Each edit creates a new immutable file and clears approval. Stale saves and approvals are rejected. Preview rendering is limited to 1,200 pixels wide; exported masks retain original dimensions.

The display selector also shows the original photo or binary mask for inspection. Local review deletion removes its frozen photo copy and edit history after an explicit confirmation. Existing job snapshots and private Kaggle copies remain; the interface states this before deletion.

Once every current mask is approved, the user can download a mask package or explicitly consent to a new private reconstruction job. That job copies both the photos and approved masks and pins the approved manifest hash. Later review edits do not change the job snapshot. The GPU runner consumes those exact masks and rejects a missing package; it does not silently run SAM again. The validator compares returned mask pixels to the approved snapshot. The cloud upload uses ZIP bytes with `.bin` names for this two-package job to prevent Kaggle from automatically extracting and mixing their namespaces.

Approval does not establish accurate segmentation or correct geometry. Real holes must be retained. An optional enclosed-hole preview is undoable and remains unsaved until the user chooses to save it; it can also incorrectly fill a real opening. Existing reconstructed models do not change when masks are edited. Public test inputs remain development data. An uninterrupted segmentation → review → approved reconstruction cloud run and visual checks must be recorded before declaring the whole new path verified.

Tests cover source hashes, malformed/empty masks, version conflicts, independent approvals, immutable photos, export gating and fixed reconstruction snapshots that survive subsequent mask edits. Source and syntax checks do not prove CUDA execution or a quality improvement.
