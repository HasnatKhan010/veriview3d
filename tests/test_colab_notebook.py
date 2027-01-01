"""Check the downloadable notebook without uploading data or allocating a GPU."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_colab_notebook_uses_the_documented_workflow():
    notebook = json.loads((ROOT / "notebooks/reconstruct.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["accelerator"] == "GPU"
    code = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert not cell["outputs"] and cell["execution_count"] is None
        source = "".join(cell["source"])
        ast.parse(source)
        code.append(source)
    setup, upload, fit, download = code
    assert "experiments/setup_da3.py" in setup and "files.upload" not in setup
    assert "files.upload()" in upload and "capture.npz" in upload
    assert "experiments/reconstruct_da3.py" in fit
    assert '"--refinement", "staged"' in fit and '"--texture", "guided"' in fit
    assert 'files.download(str(work / "result.zip"))' in download
    for file in ["README.md", "viewer/mask_review.html"]:
        assert "notebooks/reconstruct.ipynb" in (ROOT / file).read_text(encoding="utf-8")

    assert "581f569fe8b1db91d4a96a8bbeb1a59b71f7ed95" in setup
    assert "*options[preset]" in fit
    for texture in ("ridge", "strokes"):
        assert f'"--refinement", "split", "--protect-legs", "--texture", "{texture}"' in fit
    assert 'summary["geometry_fit"]["protected_legs"]["accepted"]' in fit
