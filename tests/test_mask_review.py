from io import BytesIO
import hashlib
import json
import zipfile

import numpy as np
from PIL import Image
import pytest

from veriview3d.mask_review import MaskReviews, checked_mask
from veriview3d.capture_input import capture_manifest_hash
from test_capture_reconstruction import capture_zip


def png(pixels):
    stream=BytesIO();Image.fromarray(pixels).save(stream,format='PNG');return stream.getvalue()


def prepared(tmp_path):
    capture=tmp_path/'capture.zip';capture_zip(capture)
    with zipfile.ZipFile(capture) as archive:manifest=json.loads(archive.read('capture_manifest.json'))
    output=tmp_path/'output';output.mkdir();hashes={}
    for i in range(1,5):
        name=f'photo_{i}_mask.png';data=png(np.full((80,64),255,dtype=np.uint8));(output/name).write_bytes(data);hashes[name]=hashlib.sha256(data).hexdigest()
    report={'status':'artifact_produced','input_manifest_sha256':capture_manifest_hash(capture),'inputs':manifest['photos'],'oracle_masks_or_cameras_used':False,'heldout_photos_masks_cameras_used':False,'output_file_sha256':hashes}
    (output/'capture_reconstruction_report.json').write_text(json.dumps(report))
    reviews=MaskReviews(tmp_path/'reviews');record=reviews.create(capture,output)
    return reviews,record,capture,output


def test_approval_versions_export_and_frozen_photos(tmp_path):
    reviews,record,capture,_=prepared(tmp_path);rid=record['review_id']
    original=reviews.image(rid,1,'photo');capture.unlink()
    assert reviews.image(rid,1,'photo')==original
    with pytest.raises(ValueError,match='every mask'):reviews.export(rid)
    for i in range(1,5):reviews.approve(rid,i,1)
    pixels=np.full((80,64,4),255,dtype=np.uint8);pixels[20:30,20:30,:3]=0
    revised=reviews.save(rid,1,1,png(pixels));assert revised['photos'][0]['approved_revision'] is None
    assert (reviews.directory(rid)/'mask_1_v1.png').is_file()
    with pytest.raises(ValueError,match='old mask'):reviews.approve(rid,1,1)
    with pytest.raises(ValueError,match='changed'):reviews.save(rid,1,1,png(pixels))
    with pytest.raises(ValueError):reviews.export(rid)
    reviews.approve(rid,1,2)
    with zipfile.ZipFile(BytesIO(reviews.export(rid))) as archive:
        manifest=json.loads(archive.read('approved_masks.json'))
        assert manifest['quality_status']=='unverified'
        assert manifest['photos'][0]['revision']==2
        assert hashlib.sha256(archive.read('photo_1_mask.png')).hexdigest()==manifest['photos'][0]['mask_sha256']


def test_bad_masks_and_source_hashes_are_rejected(tmp_path):
    for pixels in (np.zeros((80,64),dtype=np.uint8),np.full((80,64),127,dtype=np.uint8),np.full((64,80),255,dtype=np.uint8),np.zeros((80,64,4),dtype=np.uint8)):
        with pytest.raises(ValueError):checked_mask(png(pixels),(64,80))
    reviews,record,capture,output=prepared(tmp_path)
    (output/'photo_1_mask.png').write_bytes(png(np.ones((80,64),dtype=np.uint8)*255)[::-1])
    with pytest.raises(ValueError,match='hash'):reviews.create(capture,output)
    assert len(list(reviews.root.iterdir()))==1
    for invalid in ('../x','a'*31,'A'*32):
        with pytest.raises(ValueError):reviews.directory(invalid)
    rid=record['review_id'];(reviews.directory(rid)/'mask_1_v1.png').write_bytes(b'changed')
    with pytest.raises(ValueError,match='checksum'):reviews.approve(rid,1,1)
