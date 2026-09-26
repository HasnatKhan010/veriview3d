"""Validate exact segmentation outputs and bind them to frozen input photos."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from veriview3d.capture_input import load_capture,capture_manifest_hash
from veriview3d.mask_review import checked_mask
def validate(capture,output,protocol):
    manifest,_=load_capture(capture);report_path=output/'capture_foreground_report.json';report=json.loads(report_path.read_text(encoding='utf-8'))
    if (report['status']!='ok' or report['input_manifest_sha256']!=capture_manifest_hash(capture) or report['input_manifest_sha256']!=protocol['input_manifest_sha256']
        or report['sam2_source_commit']!=protocol['sam2_source_commit'] or report['checkpoint_sha256']!=protocol['sam2_checkpoint_sha256']
        or any(report[key] is not False for key in ('reference_masks_used','cameras_used','heldout_images_used')) or len(report['photos'])!=len(manifest['photos'])):raise ValueError('Segmentation provenance differs')
    hashes={}
    for i,(row,photo) in enumerate(zip(report['photos'],manifest['photos']),1):
        name=f'photo_{i}_mask.png';data=(output/name).read_bytes();digest=hashlib.sha256(data).hexdigest()
        if row['file']!=photo['file'] or row['photo_sha256']!=photo['photo_sha256'] or row['mask_file']!=name or row['mask_sha256']!=digest:raise ValueError('Segmentation photo/mask hashes differ')
        checked_mask(data,(photo['width'],photo['height']),allow_empty=True);hashes[name]=digest
    # A normalized import record shares the review interface, without pretending a 3D model exists.
    normalized={'status':'artifact_produced','artifact_kind':'segmentation_only','inputs':manifest['photos'],'input_manifest_sha256':capture_manifest_hash(capture),'oracle_masks_or_cameras_used':False,'heldout_photos_masks_cameras_used':False,'output_file_sha256':hashes,'source_segmentation_report_sha256':hashlib.sha256(report_path.read_bytes()).hexdigest()}
    (output/'capture_reconstruction_report.json').write_text(json.dumps(normalized,indent=2)+'\n',encoding='utf-8')
    return {'status':'verified_saved_artifacts','mask_count':len(hashes),'files_checked':len(hashes)+1,'quality_status':'unverified','input_manifest_sha256':capture_manifest_hash(capture),'source_segmentation_report_sha256':normalized['source_segmentation_report_sha256']}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('output',type=Path);p.add_argument('--protocol',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    result=validate(a.capture,a.output,json.loads(a.protocol.read_text(encoding='utf-8')));a.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
