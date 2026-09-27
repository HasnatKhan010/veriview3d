"""Retry one saved submission only after a complete account listing proves absence."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from kaggle_capture_worker import (ReconstructionJobs, configure_request_timeouts,
                                  resolve_submitted_ref, monitor_existing, atomic_json)


def verify_absence(api, requested, control):
    refs = []
    for page in range(1, 101):
        rows = api.kernels_list(mine=True, page=page, page_size=100)
        if rows is None or any(row is None or not isinstance(row.ref, str) for row in rows):
            raise ValueError('Account listing was unavailable or incomplete')
        refs.extend(row.ref.lower() for row in rows)
        if requested.lower() in refs:
            raise ValueError('Requested notebook already exists; recover it, do not retry')
        if len(rows) < 100:
            break
    else:
        raise ValueError('Account listing exceeded the bounded pagination limit')
    if control.lower() not in refs or api.kernels_status(control).status.name != 'COMPLETE':
        raise ValueError('Known completed private notebook is not accessible in this account')
    return {'account_notebook_count': len(refs), 'requested_notebook_absent': True,
            'control_notebook_accessible': True, 'control_ref': control}


def retry(job_root, job_id, validation_python):
    from kaggle.api.kaggle_api_extended import KaggleApi
    jobs = ReconstructionJobs(job_root); directory = jobs.directory(job_id)
    record = jobs.read(job_id)
    if record['state'] != 'submission_unknown' or record.get('kernel_ref'):
        raise ValueError('Retry requires an unresolved submission without a confirmed identity')
    if (datetime.now(timezone.utc) - datetime.fromisoformat(record['updated_at'])).total_seconds() < 600:
        raise ValueError('Wait for account indexing before an absence check')
    metadata = json.loads((directory / 'kernel/kernel-metadata.json').read_text())
    requested = metadata['id']; owner = requested.split('/')[0]
    if requested != f'{owner}/veriview3d-capture-run-{job_id[:16]}' or metadata['is_private'] != 'true' or metadata['enable_gpu'] != 'true' or metadata['dataset_sources'] != [record['dataset_ref']]:
        raise ValueError('Saved notebook identity/privacy/GPU/dataset differs')
    source = (directory / 'kernel/run.py').read_text(encoding='utf-8')
    if metadata['code_file'] != 'run.py' or hashlib.sha256(source.encode()).hexdigest() != record['runner_normalized_text_sha256']:
        raise ValueError('Saved runner differs')
    control = jobs.read(record['baseline_job_id'])['kernel_ref']
    configure_request_timeouts(); api = KaggleApi(); api.authenticate()
    audit = verify_absence(api, requested, control)
    datasets = api.dataset_list(mine=True, search=record['dataset_ref'].split('/')[1])
    matches = [row for row in (datasets or []) if row.ref.lower() == record['dataset_ref'].lower()]
    if len(matches) != 1 or matches[0].is_private is not True:
        raise ValueError('Existing private dataset could not be verified')
    audit.update(checked_at=datetime.now(timezone.utc).isoformat(), requested_ref=requested,
                 runner_normalized_text_sha256=record['runner_normalized_text_sha256'],
                 dataset_private_verified=True, previous_error_type=record.get('error_type'))
    atomic_json(directory / 'retry_absence_check.json', audit)
    jobs.update(job_id, retry_absence_check=audit)
    # One explicit SaveKernel call. A lost response requires another fresh absence
    # or source recovery check; do not blindly replay the SDK's mutation retries.
    api.with_retry = lambda method: method
    result = api.kernels_push(str(directory / 'kernel'))
    if result.error:
        raise RuntimeError('Kaggle rejected the saved notebook submission')
    ref = resolve_submitted_ref(api, result, owner, requested)
    jobs.recover_submission(job_id, ref)
    try:
        monitor_existing(api, jobs, job_id, directory, ref, source, validation_python)
    except Exception as error:
        from kaggle_capture_worker import monitoring_connection_error
        jobs.update(job_id, state='monitoring_interrupted' if monitoring_connection_error(error) else 'failed',
                    error_type=type(error).__name__, message='Retried notebook requires saved-source recovery or output inspection.')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-root', type=Path, required=True)
    parser.add_argument('--job-id', required=True)
    parser.add_argument('--validation-python', required=True)
    args = parser.parse_args()
    retry(args.job_root, args.job_id, args.validation_python)
