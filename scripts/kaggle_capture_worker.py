"""Private Kaggle worker. Uses stored credentials only in this server-side process."""
import argparse,hashlib,json,os,re,subprocess,sys,time,shutil
from urllib.parse import urlparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from veriview3d.reconstruction_jobs import ReconstructionJobs,atomic_json
from build_capture_reconstruction_runner import build
from build_capture_segmentation_runner import build as build_segmentation


def configure_request_timeouts():
    """Bound SDK requests, including its otherwise unbounded storage PUT."""
    import requests
    # SDK API calls use send directly; upload PUTs go through request then send.
    original = requests.sessions.Session.send
    if getattr(original, '_veriview_bounded', False): return
    def bounded(self, request, **kwargs):
        if kwargs.get('timeout') is None: kwargs['timeout'] = (20, 120)
        return original(self, request, **kwargs)
    bounded._veriview_bounded = True
    requests.sessions.Session.send = bounded


def stage_upload_file(source, destination):
    """Retain mtime so the SDK can resume its existing upload token."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        if hashlib.sha256(source.read_bytes()).digest() != hashlib.sha256(destination.read_bytes()).digest():
            raise ValueError('Existing upload differs from frozen input')
    else:
        shutil.copyfile(source, destination)

class MonitoringInterrupted(RuntimeError):
    pass

def monitoring_connection_error(error):
    from requests.exceptions import ConnectionError as RequestsConnectionError, Timeout
    return isinstance(error,(RequestsConnectionError,Timeout,ConnectionError,TimeoutError,MonitoringInterrupted))

def submitted_ref(result, owner):
    ref=result.ref
    if not ref and result.url:
        parsed=urlparse(result.url)
        if parsed.scheme=='https' and parsed.hostname=='www.kaggle.com':
            match=re.fullmatch(r'/code/([A-Za-z0-9_-]+/[A-Za-z0-9_-]+)/?',parsed.path)
            if match:ref=match.group(1)
    if not isinstance(ref,str) or not re.fullmatch(re.escape(owner)+r'/[A-Za-z0-9_-]+',ref,re.IGNORECASE):
        raise RuntimeError('Submitted kernel identity could not be verified')
    return ref

def resolve_submitted_ref(api,result,owner,requested):
    try:
        candidate=submitted_ref(result,owner)
        if candidate.lower()==requested.lower():return candidate
    except RuntimeError:
        pass
    # A listing is authoritative for identity only; monitor_existing separately
    # verifies exact submitted source, privacy and GPU configuration.
    for attempt in range(5):
        rows=api.kernels_list(mine=True,search=requested.split('/')[1]) or []
        matches=[row.ref for row in rows if row is not None and row.ref.lower()==requested.lower()]
        if len(matches)==1:return submitted_ref(type('Identity',(),{'ref':matches[0],'url':None})(),owner)
        if len(matches)>1:raise RuntimeError('Submitted notebook identity is ambiguous')
        if attempt<4:time.sleep(2)
    raise RuntimeError('Submitted notebook was not found in the account listing; do not resubmit')

def run(job_root,job_id,owner,validation_python):
    if not re.fullmatch(r'[A-Za-z0-9_-]{3,50}',owner):raise ValueError('Invalid Kaggle owner')
    jobs=ReconstructionJobs(job_root);directory=jobs.directory(job_id);record=jobs.read(job_id)
    if record['state']!='prepared':raise ValueError('Job is already started; do not resubmit')
    attempted_submission=False
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        configure_request_timeouts()
        api=KaggleApi();api.authenticate()
        api.MAX_UPLOAD_RESUME_ATTEMPTS = min(getattr(api, 'MAX_UPLOAD_RESUME_ATTEMPTS', 3), 3)
        short=job_id[:16];dataset_ref=f'{owner}/veriview3d-capture-inputs-{short}'
        requested=f'{owner}/veriview3d-capture-run-{short}'
        upload=directory/'upload';upload.mkdir(exist_ok=True)
        reviewed=(directory/'approved-masks.zip').is_file()
        stage_upload_file(directory/'capture.zip',upload/('capture.bin' if reviewed else 'capture.zip'))
        if reviewed:stage_upload_file(directory/'approved-masks.zip',upload/'approved_masks.bin')
        atomic_json(upload/'dataset-metadata.json',{'id':dataset_ref,'title':f'VeriView3D Capture Inputs {short}','licenses':[{'name':'other'}],'description':'Private user-selected reconstruction inputs. No public photo gallery.'})
        jobs.update(job_id,state='uploading',message='Uploading the frozen photos and boxes to your private Kaggle dataset.',dataset_ref=dataset_ref)
        created=api.dataset_create_new(str(upload),public=False,quiet=True,convert_to_csv=False)
        if created.error:raise RuntimeError('Private dataset creation failed')
        for attempt in range(20):
            matches=[d for d in (api.dataset_list(mine=True,search=dataset_ref.split('/')[1]) or []) if d.ref.lower()==dataset_ref.lower()]
            if matches:
                if len(matches)!=1 or matches[0].is_private is not True:raise RuntimeError('Dataset privacy verification failed')
                break
            time.sleep(15)
        else:raise RuntimeError('Private dataset readiness could not be verified')
        kernel=directory/'kernel';kernel.mkdir()
        source=(build_segmentation if record.get('job_kind')=='segmentation' else build)(directory/'protocol.json');(kernel/'run.py').write_text(source,encoding='utf-8',newline='\n')
        atomic_json(kernel/'kernel-metadata.json',{'id':requested,'title':f'VeriView3D Capture Run {short}','code_file':'run.py','language':'python','kernel_type':'script','is_private':'true','enable_gpu':'true','enable_internet':'true','machine_shape':'NvidiaTeslaT4','dataset_sources':[dataset_ref],'competition_sources':[],'kernel_sources':[],'model_sources':[]})
        jobs.update(job_id,runner_normalized_text_sha256=hashlib.sha256(source.encode()).hexdigest(),dataset_private_verified=True)
        attempted_submission=True
        result=api.kernels_push(str(kernel))
        if result.error:raise RuntimeError('Kernel submission rejected')
        ref=resolve_submitted_ref(api,result,owner,requested)
        jobs.update(job_id,state='submitted',message='Private GPU notebook submitted.',kernel_ref=ref,kernel_version=result.version_number)
        monitor_existing(api,jobs,job_id,directory,ref,source,validation_python)
    except Exception as error:
        r=jobs.read(job_id)
        uncertain=attempted_submission and not r.get('kernel_ref')
        interrupted=bool(r.get('kernel_ref')) and monitoring_connection_error(error)
        jobs.update(job_id,state='submission_unknown' if uncertain else ('monitoring_interrupted' if interrupted else 'failed'),message=('Submission could not be confirmed. Inspect your Kaggle notebooks before starting another job.' if uncertain else ('Local monitoring stopped; the remote notebook may still be running or complete. Resume its saved identity without resubmitting.' if interrupted else 'Reconstruction stopped during '+r['state']+'. Inspect the local job record and any saved Kaggle notebook.')),error_type=type(error).__name__)
        raise

def monitor_existing(api,jobs,job_id,directory,ref,source,validation_python):
    remote=directory/'remote';api.kernels_pull(ref,str(remote),metadata=True,quiet=True)
    metadata=json.loads((remote/'kernel-metadata.json').read_text(encoding='utf-8'))
    if metadata['id']!=ref or metadata['dataset_sources']!=[jobs.read(job_id)['dataset_ref']] or metadata['is_private'] is not True or metadata['enable_gpu'] is not True or (remote/metadata['code_file']).read_text(encoding='utf-8')!=source:raise RuntimeError('Remote identity/dataset/privacy/GPU/source verification failed')
    jobs.update(job_id,kernel_private_verified=True,remote_source_verified=True)
    deadline=time.monotonic()+4*3600
    while time.monotonic()<deadline:
        status=api.kernels_status(ref).status.name
        if status=='COMPLETE':break
        if status in {'ERROR','CANCEL_ACKNOWLEDGED','CANCELLED'}:raise RuntimeError('GPU notebook ended unsuccessfully')
        mapped='queued' if status=='QUEUED' else 'running'
        jobs.update(job_id,state=mapped,message='Waiting for a Kaggle GPU.' if mapped=='queued' else 'Kaggle reports the notebook running; individual model stages are not available live.')
        time.sleep(30)
    else:raise MonitoringInterrupted('Local monitoring window ended; remote completion is unknown. Inspect the saved kernel reference')
    jobs.update(job_id,state='downloading',message='Downloading saved reconstruction artifacts.')
    output=directory/'output'
    segmentation=jobs.read(job_id).get('job_kind')=='segmentation'
    pattern=r'^(capture_reconstruction_report\.json|checkpoint\.pt|preview\.splat|depth_camera\.npz|initialization\.npz|photo_[1-5]_mask\.png|input_[1-5]_(rgb512|render)\.png)$'
    if segmentation:pattern=r'^(capture_foreground_report\.json|photo_[1-5]_mask\.png)$'
    api.kernels_output(ref,str(output),file_pattern=pattern,quiet=True)
    jobs.update(job_id,state='validating',message='Checking mask hashes, input consistency, binary pixels and dimensions.' if segmentation else 'Checking artifact hashes, input consistency, camera normalization and the Gaussian export.')
    with (directory/'validation.log').open('w',encoding='utf-8') as log:
        command=[validation_python,'-X','utf8',str(ROOT/('scripts/validate_capture_segmentation.py' if segmentation else 'scripts/validate_capture_reconstruction.py')),str(directory/'capture.zip'),str(output),'--protocol',str(directory/'protocol.json'),'--report',str(directory/'validation.json')]
        if reviewed_package:=jobs.read(job_id).get('mask_review_id'):command+=['--approved-masks',str(directory/'approved-masks.zip')]
        checked=subprocess.run(command,stdout=log,stderr=log,timeout=600)
    if checked.returncode:raise RuntimeError('Saved reconstruction failed local artifact validation')
    validation=json.loads((directory/'validation.json').read_text(encoding='utf-8'))
    if validation['status']!='verified_saved_artifacts':raise RuntimeError('Unexpected validation result')
    if segmentation:
        jobs.update(job_id,state='verified',message='Saved masks verified. Inspect and approve every mask before starting 3D reconstruction.',output_summary={'mask_count':validation['mask_count'],'files_checked':validation['files_checked'],'quality_status':'unverified'})
        return
    jobs.update(job_id,state='verified',message='Saved 3D artifact verified. Inspect the model; reconstruction fidelity has not passed a quality gate.',output_summary={'gaussian_count':validation['gaussian_count'],'files_checked':validation['files_checked'],'hull_voxels':validation['hull_voxels'],'quality_status':'unverified'})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job-root',type=Path,required=True);p.add_argument('--job-id',required=True);p.add_argument('--owner',required=True);p.add_argument('--validation-python',required=True);a=p.parse_args();run(a.job_root,a.job_id,a.owner,a.validation_python)
