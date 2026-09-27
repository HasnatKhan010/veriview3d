"""Durable local jobs with immutable photo snapshots and explicit cloud consent."""
from __future__ import annotations
from datetime import datetime,timezone
import hashlib,json,os,re,shutil,threading
from pathlib import Path
from uuid import uuid4
ID=re.compile(r'^[0-9a-f]{32}$')
ACTIVE={'prepared','uploading','submitted','queued','running','downloading','validating'}
TERMINAL={'verified','failed','submission_unknown','monitoring_interrupted'}
_lock=threading.RLock()
def utc():return datetime.now(timezone.utc).isoformat()
def atomic_json(path,payload):
    path=Path(path);temp=path.with_name('.'+path.name+'.'+uuid4().hex+'.tmp')
    try:
        temp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(temp,path)
    finally:temp.unlink(missing_ok=True)
class ReconstructionJobs:
    def __init__(self,root):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
    def directory(self,job_id):
        if not isinstance(job_id,str) or not ID.fullmatch(job_id):raise ValueError('Invalid reconstruction job ID')
        p=self.root/job_id
        if not p.is_dir() or p.is_symlink():raise FileNotFoundError('Reconstruction job not found')
        return p
    def read(self,job_id):return json.loads((self.directory(job_id)/'job.json').read_text(encoding='utf-8'))
    def update(self,job_id,**fields):
        with _lock:
            p=self.directory(job_id);record=self.read(job_id)
            new=fields.get('state',record['state'])
            if new not in ACTIVE|TERMINAL:raise ValueError('Unknown reconstruction state')
            if record['state'] in TERMINAL and new!=record['state']:raise ValueError('Terminal job cannot be restarted or overwritten')
            record.update(fields,updated_at=utc());atomic_json(p/'job.json',record);return record
    def create(self,store,session_id,protocol,cloud_consent,job_kind='reconstruction',review=None):
        if cloud_consent is not True:raise ValueError('Private Kaggle photo upload consent required')
        if job_kind not in {'reconstruction','segmentation'}:raise ValueError('Unknown capture job kind')
        if review is not None and job_kind!='reconstruction':raise ValueError('Approved masks belong to reconstruction jobs')
        from .capture_package import build_foreground_package
        from .capture_input import load_capture,capture_manifest_hash
        with _lock:
            for p in self.root.iterdir():
                if p.is_dir() and not p.is_symlink() and ID.fullmatch(p.name):
                    state=self.read(p.name)['state']
                    if state in {'submission_unknown','monitoring_interrupted'}:raise ValueError('A previous submission or remote status is unconfirmed; resolve its Kaggle status before starting another job')
                    if state in ACTIVE:raise ValueError('Another reconstruction is active; wait for its result')
            job_id=uuid4().hex;p=self.root/job_id;p.mkdir(mode=0o700)
            try:
                capture=p/'capture.zip'
                if review is None:build_foreground_package(store,session_id,capture)
                else:
                    review_store,review_id=review
                    approved=review_store.export(review_id)
                    shutil.copyfile(review_store.directory(review_id)/'capture.zip',capture)
                    (p/'approved-masks.zip').write_bytes(approved)
                manifest,photos=load_capture(capture)
                frozen=dict(protocol);frozen['purpose']='User capture job: photo-and-manual-box Gaussian engineering baseline'
                frozen['first_public_input']='User-selected private capture snapshot'
                frozen['input_manifest_sha256']=capture_manifest_hash(capture)
                if review is not None:
                    import zipfile
                    from .approved_masks import load_approved_masks
                    with zipfile.ZipFile(p/'approved-masks.zip') as archive:
                        frozen['approved_masks_manifest_sha256']=hashlib.sha256(archive.read('approved_masks.json')).hexdigest()
                    load_approved_masks(p/'approved-masks.zip',manifest,frozen['input_manifest_sha256'],frozen['approved_masks_manifest_sha256'])
                atomic_json(p/'protocol.json',frozen)
                record={'schema':'veriview3d.reconstruction_job.v1','job_id':job_id,'session_id':session_id,'state':'prepared','created_at':utc(),'updated_at':utc(),'photo_count':len(photos),'input_manifest_sha256':capture_manifest_hash(capture),'capture_zip_sha256':hashlib.sha256(capture.read_bytes()).hexdigest(),'cloud_consent':{'destination':'private Kaggle dataset and notebook','photos_and_boxes':True},'quality_status':'unverified'}
                record['job_kind']=job_kind
                if review is not None:record['mask_review_id']=review_id
                atomic_json(p/'job.json',record);return record
            except Exception:
                # Only this newly allocated directory inside the verified root.
                if p.parent!=self.root or not ID.fullmatch(p.name):raise RuntimeError('Unexpected job cleanup target')
                shutil.rmtree(p);raise
    def public(self,job_id):
        r=self.read(job_id);keys={'job_id','session_id','state','created_at','updated_at','photo_count','quality_status','message','kernel_ref','output_summary','job_kind','mask_review_id'}
        return {k:v for k,v in r.items() if k in keys}
    def recover_submission(self,job_id,kernel_ref):
        """Called only after an explicit recovery verifies remote source and privacy."""
        with _lock:
            p=self.directory(job_id);record=self.read(job_id)
            if record['state']!='submission_unknown':raise ValueError('Only an unconfirmed submission can be recovered')
            record.update(state='submitted',kernel_ref=kernel_ref,kernel_private_verified=True,remote_source_verified=True,updated_at=utc(),message='Existing private notebook recovered; no duplicate submission.')
            atomic_json(p/'job.json',record)
    def resume_monitoring(self,job_id,kernel_ref):
        """Resume an existing verified identity only after fresh remote checks."""
        with _lock:
            p=self.directory(job_id);record=self.read(job_id)
            legacy=record['state']=='failed' and record.get('error_type') in {'ConnectionError','Timeout','ReadTimeout','ConnectTimeout'}
            if not (record['state']=='monitoring_interrupted' or legacy):
                raise ValueError('Job is not eligible for monitoring recovery')
            if record.get('kernel_ref')!=kernel_ref or record.get('remote_source_verified') is not True or record.get('kernel_private_verified') is not True:
                raise ValueError('Saved notebook identity was not verified')
            record['monitoring_recovery_from']={'state':record['state'],'error_type':record.get('error_type'),'updated_at':record['updated_at']}
            record.update(state='submitted',updated_at=utc(),message='Monitoring the existing verified notebook; no new submission.')
            atomic_json(p/'job.json',record)
    def delete(self,job_id):
        with _lock:
            p=self.directory(job_id)
            if self.read(job_id)['state'] in ACTIVE:raise ValueError('Wait until the active cloud job finishes before deleting its local files')
            if p.parent!=self.root:raise ValueError('Unexpected job path')
            shutil.rmtree(p)
