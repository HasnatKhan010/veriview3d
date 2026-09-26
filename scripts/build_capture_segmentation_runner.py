"""Build a pinned segmentation-only job; never run VGGT or Gaussian training."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def build(protocol_path):
    source=(ROOT/'kaggle/capture_foreground/run.py').read_text(encoding='utf-8')
    protocol=json.loads(Path(protocol_path).read_text(encoding='utf-8'))
    for name,key in [('SAM2_COMMIT','sam2_source_commit'),('CHECKPOINT_SHA256','sam2_checkpoint_sha256')]:
        if f'{name} = "{protocol[key]}"' not in source:raise ValueError('Segmentation source differs from pinned protocol')
    old='    run_gpu(manifests[0].parent if manifests else zips[0])'
    assert source.count(old)==1
    new="    capture = manifests[0].parent if manifests else zips[0]\n    if hashlib.sha256(manifest_bytes(capture)).hexdigest() != "+repr(protocol['input_manifest_sha256'])+": raise ValueError('Frozen capture input differs')\n    run_gpu(capture)"
    return '# Segmentation-only source SHA-256: '+hashlib.sha256(source.encode()).hexdigest()+'\n'+source.replace(old,new)
