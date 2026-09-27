"""Recover one unconfirmed existing Kaggle notebook without submitting a new run."""
import argparse, hashlib, json, sys
from pathlib import Path
from kaggle_capture_worker import ReconstructionJobs, monitor_existing, submitted_ref, monitoring_connection_error, configure_request_timeouts
from types import SimpleNamespace

def recover(job_root,job_id,ref,validation_python):
    from kaggle.api.kaggle_api_extended import KaggleApi
    jobs=ReconstructionJobs(job_root);directory=jobs.directory(job_id);record=jobs.read(job_id)
    if record['state'] not in {'submission_unknown','monitoring_interrupted','failed'}:raise ValueError('Recovery requires an unconfirmed submission or interrupted monitor')
    requested=json.loads((directory/'kernel/kernel-metadata.json').read_text(encoding='utf-8'))
    owner=requested['id'].split('/')[0]
    if submitted_ref(SimpleNamespace(ref=ref,url=None),owner)!=requested['id']:raise ValueError('Recovery notebook must match the saved request')
    source=(directory/'kernel/run.py').read_text(encoding='utf-8')
    if hashlib.sha256(source.encode()).hexdigest()!=record['runner_normalized_text_sha256']:raise ValueError('Saved source checksum differs')
    configure_request_timeouts()
    api=KaggleApi();api.authenticate();remote=directory/'recovery_remote'
    api.kernels_pull(ref,str(remote),metadata=True,quiet=True)
    metadata=json.loads((remote/'kernel-metadata.json').read_text(encoding='utf-8'))
    if (metadata['id']!=ref or metadata['is_private'] is not True or metadata['enable_gpu'] is not True
        or metadata['dataset_sources']!=[record['dataset_ref']]
        or (remote/metadata['code_file']).read_text(encoding='utf-8')!=source):
        raise ValueError('Existing notebook identity, privacy, dataset or source differs')
    if record['state']=='submission_unknown':jobs.recover_submission(job_id,ref)
    else:jobs.resume_monitoring(job_id,ref)
    try:monitor_existing(api,jobs,job_id,directory,ref,source,validation_python)
    except Exception as error:
        interrupted=monitoring_connection_error(error)
        jobs.update(job_id,state='monitoring_interrupted' if interrupted else 'failed',message='Local monitoring interrupted; remote execution is unknown. Resume the saved notebook without resubmitting.' if interrupted else 'Recovered notebook stopped before validated output; inspect its saved reference.',error_type=type(error).__name__)
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job-root',type=Path,required=True);p.add_argument('--job-id',required=True);p.add_argument('--kernel-ref',required=True);p.add_argument('--validation-python',default=sys.executable);a=p.parse_args()
    recover(a.job_root,a.job_id,a.kernel_ref,a.validation_python)
