from io import BytesIO
import hashlib
import json
import zipfile

import numpy as np
from PIL import Image
import pytest

from veriview3d.mask_review import MaskReviews, checked_mask, enclosed_hole_preview
from veriview3d.capture_input import capture_manifest_hash
from veriview3d.approved_masks import load_approved_masks
from veriview3d.reconstruction_jobs import ReconstructionJobs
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


def test_colab_capture_requires_approved_masks_and_preserves_framing(tmp_path):
    reviews, record, _, _ = prepared(tmp_path)
    rid = record['review_id']
    with pytest.raises(ValueError, match='every mask'):
        reviews.colab_capture(rid, 27)
    for invalid in [0, float('inf'), float('nan')]:
        with pytest.raises(ValueError, match='focal length'):
            reviews.colab_capture(rid, invalid)
    mask = np.zeros((80, 64), dtype=np.uint8)
    mask[20:60, 16:48] = 255
    for index in range(1, 5):
        saved = reviews.save(rid, index, 1, png(mask))
        reviews.approve(rid, index, saved['photos'][index - 1]['revision'])
    with np.load(BytesIO(reviews.colab_capture(rid, 27)), allow_pickle=False) as archive:
        assert set(archive.files) == {'rgb', 'original', 'prior', 'masks'}
        assert archive['rgb'].shape == (4, 512, 512, 3)
        assert archive['original'].shape == (4, 756, 756, 3)
        assert archive['masks'].dtype == bool
        assert archive['masks'][:, 256, 256].all()
        assert not archive['masks'][:, :126].any()
        assert (archive['rgb'][:, :, :50] == 127).all()
        assert np.allclose(archive['prior'][:, 1, 1], 384)
    mask[35, 38] = 0
    reviews.save(rid, 2, 2, png(mask))
    with pytest.raises(ValueError, match='every mask'):
        reviews.colab_capture(rid, 27)


def test_approved_job_snapshots_do_not_follow_later_edits(tmp_path):
    reviews,record,_,_=prepared(tmp_path);rid=record['review_id']
    jobs=ReconstructionJobs(tmp_path/'jobs')
    with pytest.raises(ValueError,match='every mask'):jobs.create(None,None,{},True,review=(reviews,rid))
    for i in range(1,5):reviews.approve(rid,i,1)
    job=jobs.create(None,None,{},True,review=(reviews,rid));directory=jobs.directory(job['job_id'])
    frozen=(directory/'approved-masks.zip').read_bytes()
    revised=np.full((80,64),255,dtype=np.uint8);revised[10:20,10:20]=0
    reviews.save(rid,1,1,png(revised))
    assert (directory/'approved-masks.zip').read_bytes()==frozen
    with zipfile.ZipFile(directory/'capture.zip') as archive:manifest=json.loads(archive.read('capture_manifest.json'))
    protocol=json.loads((directory/'protocol.json').read_text())
    approved,masks=load_approved_masks(directory/'approved-masks.zip',manifest,protocol['input_manifest_sha256'],protocol['approved_masks_manifest_sha256'])
    assert approved['photos'][0]['revision']==1 and masks[0].all()
    with pytest.raises(ValueError,match='manifest hash'):load_approved_masks(directory/'approved-masks.zip',manifest,protocol['input_manifest_sha256'],'0'*64)
    with pytest.raises(ValueError,match='this capture'):load_approved_masks(directory/'approved-masks.zip',manifest,'0'*64,protocol['approved_masks_manifest_sha256'])


def test_empty_predicted_mask_can_be_repaired_but_not_approved(tmp_path):
    reviews,record,_,_=prepared(tmp_path);rid=record['review_id'];path=reviews.directory(rid)
    empty=png(np.zeros((80,64),dtype=np.uint8));(path/'mask_1_v1.png').write_bytes(empty)
    record['photos'][0]['mask_sha256']=hashlib.sha256(empty).hexdigest();(path/'review.json').write_text(json.dumps(record))
    with pytest.raises(ValueError,match='foreground'):reviews.approve(rid,1,1)
    pixels=np.zeros((80,64),dtype=np.uint8);pixels[20:40,20:40]=255
    reviews.save(rid,1,1,png(pixels));reviews.approve(rid,1,2)
    assert reviews.read(rid)['photos'][0]['approved_revision']==2


def test_hole_preview_fills_enclosed_regions_but_not_border_background():
    pixels=np.zeros((80,64),dtype=np.uint8);pixels[10:70,10:54]=255;pixels[25:35,25:35]=0
    data=png(pixels);candidate=checked_mask(enclosed_hole_preview(data),(64,80))
    assert np.all(candidate[25:35,25:35]==255)
    assert not candidate[:10].any()
    assert np.array_equal(checked_mask(data,(64,80)),pixels)
    # This also fills a real handle opening: preview is explicitly not automatic approval.


def test_unchanged_pixels_preserve_approval_even_with_different_png_encoding(tmp_path):
    reviews,record,_,_=prepared(tmp_path);rid=record['review_id']
    reviews.approve(rid,1,1)
    # Browser canvases export opaque RGBA; equivalent pixels must not invalidate approval.
    unchanged=reviews.save(rid,1,1,png(np.full((80,64,4),255,dtype=np.uint8)))
    assert unchanged['photos'][0]['revision']==1
    assert unchanged['photos'][0]['approved_revision']==1
    assert not (reviews.directory(rid)/'mask_1_v2.png').exists()
    with pytest.raises(ValueError,match='changed'):reviews.save(rid,1,2,png(np.full((80,64),255,dtype=np.uint8)))


@pytest.mark.parametrize("revision", [True, 1.0, "1", None])
def test_revision_requires_integer_without_mutation(tmp_path, revision):
    reviews, record, _, _ = prepared(tmp_path)
    rid = record['review_id']
    before = reviews.read(rid)
    data = reviews.image(rid, 1, 'mask')
    for action in (
        lambda: reviews.save(rid, 1, revision, data),
        lambda: reviews.approve(rid, 1, revision),
        lambda: reviews.preview_holes(rid, 1, revision),
    ):
        with pytest.raises(ValueError):
            action()
        assert reviews.read(rid) == before


@pytest.mark.parametrize("approval", [True, 1.0, "1", None])
def test_approved_package_rejects_noninteger_approval(tmp_path, approval):
    reviews, record, capture, _ = prepared(tmp_path)
    for index in range(1, 5):
        reviews.approve(record['review_id'], index, 1)
    with zipfile.ZipFile(BytesIO(reviews.export(record['review_id']))) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    approved = json.loads(files['approved_masks.json'])
    approved['photos'][0]['approved_revision'] = approval
    raw = json.dumps(approved).encode()
    files['approved_masks.json'] = raw
    package = tmp_path / 'tampered.zip'
    with zipfile.ZipFile(package, 'w') as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    with zipfile.ZipFile(capture) as archive:
        manifest = json.loads(archive.read('capture_manifest.json'))
    with pytest.raises(ValueError, match='approval revision'):
        load_approved_masks(package, manifest, capture_manifest_hash(capture), hashlib.sha256(raw).hexdigest())
