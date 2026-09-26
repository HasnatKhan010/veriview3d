"""Package the frozen five-photo public paperweight test; RGB boxes are manual."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile
from io import BytesIO
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from veriview3d.capture_input import load_capture, capture_manifest_hash
BOXES=[[.27,.20,.69,.70],[.33,.28,.77,.66],[.41,.24,.77,.73],[.26,.24,.70,.74],[.21,.24,.72,.73]]
def package(workspace):
 selection=json.loads((ROOT/'benchmarks/five_photo_paperweight_selection_v1.json').read_text(encoding='utf-8'))
 source=workspace/'data/navi_second'/selection['object']/selection['scene']/'images'
 destination=workspace/'data/five_photo_paperweight_upload_v1'
 destination.mkdir(parents=True,exist_ok=True)
 manifest={'schema':'veriview3d.capture_foreground.v1','prompt_mode':'box','photos':[], 'reference_masks_packaged':False,'cameras_packaged':False,'heldout_images_packaged':False}
 files={}; sources=[]
 for i,(frame,box) in enumerate(zip(selection['input_ids'],BOXES),1):
  path=source/f'{frame:03d}.jpg'; content=path.read_bytes()
  with Image.open(BytesIO(content)) as photo:
   image=photo.convert('RGB'); w,h=image.size; stream=BytesIO();image.save(stream,format='PNG'); data=stream.getvalue()
  name=f'photo_{i}.png';files[name]=data
  manifest['photos'].append({'file':name,'photo_sha256':hashlib.sha256(data).hexdigest(),'width':w,'height':h,'box_normalized':box,'box_xyxy':[box[0]*(w-1),box[1]*(h-1),box[2]*(w-1),box[3]*(h-1)]})
  sources.append({'frame_id':frame,'original_jpeg_sha256':hashlib.sha256(content).hexdigest()})
 files['capture_manifest.json']=(json.dumps(manifest,indent=2,allow_nan=False)+'\n').encode()
 target=destination/'capture.zip'
 with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as archive:
  for name in sorted(files):
   info=zipfile.ZipInfo(name,date_time=(2026,9,26,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;archive.writestr(info,files[name])
 checked,photos=load_capture(target); assert len(photos)==5 and checked==manifest
 ledger={'capture_zip_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'input_manifest_sha256':capture_manifest_hash(target),'sources':sources,'manual_boxes_normalized':BOXES,'rgb_conversion':'Full decoded JPEG RGB saved PNG; no crop or reference mask.','selection':selection}
 (ROOT/'benchmarks/five_photo_paperweight_package_v1.json').write_text(json.dumps(ledger,indent=2)+'\n',encoding='utf-8')
 spec=json.loads((ROOT/'benchmarks/capture_reconstruction_v1.json').read_text(encoding='utf-8'))
 spec['purpose']='Five-photo integrated capture engineering test on public flower paperweight'
 spec['first_public_input']='frozen five-photo paperweight capture ZIP SHA-256 '+ledger['capture_zip_sha256']
 spec['input_manifest_sha256']=ledger['input_manifest_sha256']
 spec['scope']='Five-input functionality on an already studied public second object; no paired four-vs-five quality claim, blind test or independent real-phone gate. Initialization-stage memory peak inherits camera-stage peak in this unchanged baseline.'
 protocol=ROOT/'benchmarks/capture_reconstruction_paperweight_five_v1.json';protocol.write_text(json.dumps(spec,indent=2)+'\n',encoding='utf-8')
 metadata={'title':'VeriView3D Paperweight Five Photo Inputs V1','id':'hasnatkhan010/veriview3d-paperweight-five-inputs-v1','licenses':[{'name':'other'}],'description':'Private engineering input package from NAVI public research dataset. Full RGB and manually selected boxes only; no reference masks or cameras.'}
 (destination/'dataset-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(ledger,indent=2));return protocol
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-workspace',type=Path,required=True);args=parser.parse_args();package(args.source_workspace)
