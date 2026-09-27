"""One explicit submit, or source-verified recovery/status/output of that notebook."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
from kaggle_capture_worker import configure_request_timeouts
from retry_capture_submission import verify_absence


def run(directory, action):
    directory = Path(directory)
    path = directory / 'submission.json'
    record = json.loads(path.read_text(encoding='utf-8'))
    source = (directory / 'kernel/run.py').read_text(encoding='utf-8')
    if hashlib.sha256(source.encode()).hexdigest() != record['runner_normalized_text_sha256']:
        raise ValueError('Frozen source hash differs')
    requested = record['requested_ref']
    identities = {'hasnatkhan010/veriview3d-standard-train-v1': 'train',
                  'hasnatkhan010/veriview3d-standard-train-v2': 'train',
                  'hasnatkhan010/veriview3d-standard-train-preflight-v2': 'preflight',
                  'hasnatkhan010/veriview3d-standard-train-v3': 'train',
                  'hasnatkhan010/veriview3d-standard-train-preflight-v3': 'preflight'}
    if requested not in identities or record.get('mode', 'train') != identities[requested]:
        raise ValueError('Unexpected notebook identity')
    gpu = identities[requested] == 'train'
    local_meta = json.loads((directory / 'kernel/kernel-metadata.json').read_text())
    if (local_meta['id'] != requested or local_meta['is_private'] != 'true' or
        local_meta['enable_gpu'] != ('true' if gpu else 'false') or local_meta['code_file'] != 'run.py' or
        local_meta['dataset_sources'] != []):
        raise ValueError('Prepared notebook metadata differs')

    def save(**changes):
        record.update(changes, updated_at=datetime.now(timezone.utc).isoformat())
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
        temporary.replace(path)

    from kaggle.api.kaggle_api_extended import KaggleApi
    configure_request_timeouts()
    api = KaggleApi()
    api.authenticate()
    if action == 'submit':
        if record['state'] != 'prepared':
            raise ValueError('Submission has been attempted; recover the saved notebook, do not resubmit')
        if requested in ('hasnatkhan010/veriview3d-standard-train-v2', 'hasnatkhan010/veriview3d-standard-train-v3'):
            from prepare_standard_gsplat import check_preflight
            gate = check_preflight(record['preflight']['directory'], source)
            if gate != record['preflight']:
                raise ValueError('CPU preflight evidence changed since freezing')
        audit = verify_absence(api, requested, 'hasnatkhan010/veriview3d-capture-run-7b9e08e9a6c349d0')
        save(state='submission_attempted', absence_check=audit)
        # A lost response is uncertain. Disable mutation replay in the SDK.
        api.with_retry = lambda method: method
        try:
            response = api.kernels_push(str(directory / 'kernel'))
            if response.error:
                save(state='submission_rejected', submission_error=str(response.error))
                raise RuntimeError('Notebook submission explicitly rejected')
            save(state='submitted', returned_ref=response.ref, returned_url=response.url,
                 returned_version=response.version_number)
        except Exception as error:
            if record['state'] != 'submission_rejected':
                save(state='submission_unknown', error_type=type(error).__name__)
            raise
    # A returned URL alone is insufficient. The exact remote source and private
    # GPU configuration must match before using status or downloading outputs.
    resolved = requested
    if record.get('returned_url'):
        returned = urlparse(record['returned_url'])
        if returned.scheme != 'https' or returned.hostname != 'www.kaggle.com':
            raise ValueError('Unexpected submission URL')
        resolved = returned.path.removeprefix('/code/').strip('/')
        allowed = {requested, 'hasnatkhan010/veriview3d-established-trainer-railway-baseline-v1'}
        if resolved not in allowed:
            raise ValueError('Returned notebook identity is outside this trial')
    remote = directory / 'remote'
    api.kernels_pull(resolved, str(remote), metadata=True, quiet=True)
    metadata = json.loads((remote / 'kernel-metadata.json').read_text())
    if (metadata['id'] != resolved or metadata['is_private'] is not True or
        metadata['enable_gpu'] is not gpu or metadata['dataset_sources'] != [] or
        (remote / metadata['code_file']).read_text(encoding='utf-8') != source):
        raise ValueError('Remote identity/source/privacy/GPU verification failed')
    status = api.kernels_status(resolved).status.name
    save(kernel_ref=resolved, remote_source_private_gpu_verified=gpu,
         remote_source_private_compute_verified=True, enable_gpu=gpu, state=status.lower())
    print(json.dumps({'kernel_ref': resolved, 'state': status,
                      'remote_source_private_compute_verified': True, 'enable_gpu': gpu}), flush=True)
    if action == 'download':
        if status not in ('COMPLETE', 'ERROR'):
            raise ValueError('Notebook has not finished; do not interrupt it')
        pattern = r'(standard_gsplat_report\.json|cameras_initialization\.npz|model-sh3\.ply|preview-dc\.splat|ckpt_29999_rank0\.pt|verified_.*\.png|.*step.*\.json|traj_.*\.mp4)$'
        api.kernels_output(resolved, str(directory / 'output'), file_pattern=pattern, quiet=True)
        save(output_downloaded=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--action', choices=('submit', 'status', 'download'), required=True)
    args = parser.parse_args()
    run(args.directory, args.action)
