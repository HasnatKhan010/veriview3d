# Third NAVI object: frozen foreground transfer check

This study tests whether the new capture-to-mask route works on an object that was **not** used for the rhino/paperweight prompt development. The object is the first multiview scene in the NAVI v1.0 archive after excluding those two object IDs; the rule is in `scripts/fetch_navi_third_scene.py` and was committed before inspecting this object's images. Four inputs and eight reserved views are chosen from source camera annotations by the existing max-min angular rule. The selection code was also committed before the scene arrived.

The [frozen protocol](./benchmarks/navi_third_foreground_protocol_v1.json) requires one rough whole-object box per input photo drawn from RGB only. The boxes and source-photo hashes will be committed **before** the first SAM 2 run. Its GPU package will contain four photos and boxes, without annotated cameras, official masks, held-out images or the object scan. Reference masks will be used locally only after GPU output has been frozen.

The primary outcome is mean IoU across all four input masks. The provisional gate is mean IoU ≥0.90 and every image ≥0.80; failures count. A pass would support box-prompt mask transfer to one additional NAVI object. It would not establish automatic target selection, camera recovery, new phone-photo robustness, complete 3D shape or coverage of all object types.

The archive stream and run are in progress. Object ID, view IDs, frozen boxes, runtime and scores will be added only after each prerequisite is complete.
