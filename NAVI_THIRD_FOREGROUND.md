# Third NAVI object: frozen foreground transfer check

This study tests whether the new capture-to-mask route works on an object that was **not** used for the rhino/paperweight prompt development. The object is the first multiview scene in the NAVI v1.0 archive after excluding those two object IDs; the rule is in `scripts/fetch_navi_third_scene.py` and was committed before inspecting this object's images. Four inputs and eight reserved views are chosen from source camera annotations by the existing max-min angular rule. The selection code was also committed before the scene arrived.

The [frozen protocol](./benchmarks/navi_third_foreground_protocol_v1.json) requires one rough whole-object box per input photo drawn from RGB only. The boxes and source-photo hashes will be committed **before** the first SAM 2 run. Its GPU package will contain four photos and boxes, without annotated cameras, official masks, held-out images or the object scan. Reference masks will be used locally only after GPU output has been frozen.

The primary outcome is mean IoU across all four input masks. The provisional gate is mean IoU ≥0.90 and every image ≥0.80; failures count. A pass would support box-prompt mask transfer to one additional NAVI object. It would not establish automatic target selection, camera recovery, new phone-photo robustness, complete 3D shape or coverage of all object types.

The archive selected `box_multi_door_colored/multiview-02-pixel_6pro` after streaming 889,262,080 compressed bytes. It extracted 25 image/mask pairs and 25 annotation rows. The source annotation SHA-256 is `20bf9c8470d27ce35558489d614940dfa5594b68977cdb4ed085fb3328aff1cb`. The [frozen split](./benchmarks/navi_third_split_v1.json) has input IDs **0, 10, 5, 4** and reserved IDs **17, 20, 18, 1, 7, 23, 13, 19**. The split was committed as `80a5522` before any photo was opened.

After viewing only those four RGB inputs, I marked loose whole-object rectangles including the handle and metal hardware. The normalized [box specification](./benchmarks/navi_third_boxes_v1.json) is frozen before GPU inference or reference-mask inspection. Runtime and scores will be added after the first run and local mask verification.

The current capture exporter produced a 37,324,669-byte private ZIP from four 4080×3072 orientation-corrected photos. Its manifest and photo hashes are frozen in the [package record](./benchmarks/navi_third_package_v1.json). The local GPU-input validator passed. No official masks, annotated cameras, scans or held-out photos were read by the packaging script.
