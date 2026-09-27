"""Strict approved-mask input reader; human approval is not a quality guarantee."""
from io import BytesIO
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image

def load_approved_masks(path, capture_manifest, input_hash, expected_hash):
    with zipfile.ZipFile(path) as archive:
        expected={'approved_masks.json',*(f'photo_{i}_mask.png' for i in range(1,len(capture_manifest['photos'])+1))}
        if set(archive.namelist())!=expected or len(archive.namelist())!=len(expected) or sum(i.file_size for i in archive.infolist())>100_000_000:
            raise ValueError('Approved mask inventory or size differs')
        raw=archive.read('approved_masks.json')
        if len(raw)>65536 or hashlib.sha256(raw).hexdigest()!=expected_hash:raise ValueError('Approved mask manifest hash differs')
        manifest=json.loads(raw)
        if (set(manifest)!={'schema','input_manifest_sha256','source_report_sha256','quality_status','photos'} or manifest['schema']!='veriview3d.approved_masks.v1'
            or manifest['input_manifest_sha256']!=input_hash or manifest['quality_status']!='unverified' or len(manifest['photos'])!=len(capture_manifest['photos'])):raise ValueError('Approved masks do not match this capture')
        masks=[]
        for i,(row,photo) in enumerate(zip(manifest['photos'],capture_manifest['photos']),1):
            if (row['index']!=i or row['photo_sha256']!=photo['photo_sha256'] or (row['width'],row['height'])!=(photo['width'],photo['height'])
                or isinstance(row['revision'],bool) or not isinstance(row['revision'],int) or row['revision']<1 or type(row['approved_revision']) is not int or row['approved_revision']!=row['revision']):raise ValueError('Photo or mask approval revision differs')
            data=archive.read(f'photo_{i}_mask.png')
            if hashlib.sha256(data).hexdigest()!=row['mask_sha256']:raise ValueError('Approved mask checksum differs')
            with Image.open(BytesIO(data)) as image:
                if image.format!='PNG' or image.mode!='L' or image.size!=(photo['width'],photo['height']):raise ValueError('Approved mask format differs')
                pixels=np.asarray(image)
            if not np.isin(pixels,(0,255)).all() or not np.any(pixels):raise ValueError('Invalid approved foreground pixels')
            masks.append(pixels>0)
        return manifest,masks
