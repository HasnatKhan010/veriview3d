from io import BytesIO
from pathlib import Path
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

from veriview3d.session_store import CaptureSessionStore
from veriview3d.reconstruction_jobs import ReconstructionJobs


def session(tmp_path):
    store = CaptureSessionStore(tmp_path / 'sessions')
    session_id = store.create()
    for index in range(4):
        stream = BytesIO()
        Image.new('RGB', (96, 96), (30 * index, 80, 170)).save(stream, format='PNG')
        photo = store.add_photo(session_id, stream.getvalue())
        store.set_box(session_id, index + 1, [.1, .1, .9, .9], hashlib.sha256(photo.read_bytes()).hexdigest())
    return store, session_id


def test_job_freezes_inputs_after_retake_and_session_deletion(tmp_path):
    store, sid = session(tmp_path)
    jobs = ReconstructionJobs(tmp_path / 'jobs')
    with pytest.raises(ValueError, match='consent'):
        jobs.create(store, sid, {}, False)
    assert not list(jobs.root.iterdir())
    record = jobs.create(store, sid, {'steps': 3000}, True)
    path = jobs.directory(record['job_id'])
    snapshot = (path / 'capture.zip').read_bytes()
    stream = BytesIO()
    Image.new('RGB', (96, 96), 'red').save(stream, format='PNG')
    store.replace_photo(sid, 1, stream.getvalue())
    store.delete(sid)
    assert (path / 'capture.zip').read_bytes() == snapshot
    assert jobs.read(record['job_id'])['capture_zip_sha256'] == hashlib.sha256(snapshot).hexdigest()
    frozen = json.loads((path / 'protocol.json').read_text(encoding='utf-8'))
    assert frozen['input_manifest_sha256'] == record['input_manifest_sha256']
    with pytest.raises(ValueError, match='active'):
        jobs.delete(record['job_id'])
    jobs.update(record['job_id'], state='failed', message='Test-only failure')
    with pytest.raises(ValueError, match='Terminal'):
        jobs.update(record['job_id'], state='running')
    jobs.delete(record['job_id'])
    assert not path.exists()


def test_simultaneous_requests_create_only_one_active_snapshot(tmp_path):
    store, sid = session(tmp_path)
    jobs = ReconstructionJobs(tmp_path / 'jobs')
    def request():
        try:
            return jobs.create(store, sid, {}, True)['job_id']
        except ValueError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: request(), range(2)))
    assert sum(value is not None for value in results) == 1
    assert len(list(jobs.root.iterdir())) == 1


def test_unconfirmed_submission_blocks_duplicate_cloud_work(tmp_path):
    store, sid = session(tmp_path)
    jobs = ReconstructionJobs(tmp_path / 'jobs')
    record = jobs.create(store, sid, {}, True)
    jobs.update(record['job_id'], state='submission_unknown')
    with pytest.raises(ValueError, match='unconfirmed'):
        jobs.create(store, sid, {}, True)
    assert len(list(jobs.root.iterdir())) == 1


def test_sdk_kernel_identity_uses_verified_url_when_ref_is_absent():
    import importlib.util
    from types import SimpleNamespace
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('identity_worker_test', root / 'scripts/kaggle_capture_worker.py')
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    assert worker.submitted_ref(SimpleNamespace(ref=None,url='https://www.kaggle.com/code/testowner/capture-run'), 'testowner') == 'testowner/capture-run'
    for url in ('https://evil.example/code/testowner/capture-run','https://www.kaggle.com/code/otherowner/capture-run','https://www.kaggle.com/code/testowner/../../private'):
        with pytest.raises(RuntimeError):
            worker.submitted_ref(SimpleNamespace(ref=None,url=url),'testowner')
    class AccountListing:
        def kernels_list(self,**kwargs):
            assert kwargs=={'mine':True,'search':'capture-run'}
            return [SimpleNamespace(ref='otherowner/capture-run'),SimpleNamespace(ref='testowner/capture-run')]
    assert worker.resolve_submitted_ref(AccountListing(),SimpleNamespace(ref='',url=''), 'testowner','testowner/capture-run')=='testowner/capture-run'
    class AmbiguousListing:
        def kernels_list(self,**kwargs):return [SimpleNamespace(ref='testowner/capture-run')]*2
    with pytest.raises(RuntimeError,match='ambiguous'):
        worker.resolve_submitted_ref(AmbiguousListing(),SimpleNamespace(ref='',url=''), 'testowner','testowner/capture-run')


def test_recovery_is_limited_to_uncertain_submission(tmp_path):
    store, sid = session(tmp_path)
    jobs = ReconstructionJobs(tmp_path / 'jobs')
    record = jobs.create(store, sid, {}, True)
    with pytest.raises(ValueError):
        jobs.recover_submission(record['job_id'], 'testowner/run')
    jobs.update(record['job_id'], state='submission_unknown')
    jobs.recover_submission(record['job_id'], 'testowner/run')
    assert jobs.read(record['job_id'])['state'] == 'submitted'
    jobs.update(record['job_id'], state='running')


def test_job_paths_and_public_fields_do_not_expose_local_records(tmp_path):
    store, sid = session(tmp_path)
    jobs = ReconstructionJobs(tmp_path / 'jobs')
    record = jobs.create(store, sid, {}, True)
    jobs.update(record['job_id'], internal_path='/private/local/path', error_type='InternalError')
    public = jobs.public(record['job_id'])
    assert 'internal_path' not in public and 'error_type' not in public and 'cloud_consent' not in public
    for bad in ('../sessions', '/tmp', 'a' * 31, 'A' * 32):
        with pytest.raises(ValueError):
            jobs.directory(bad)


def test_monitoring_recovery_preserves_identity_and_blocks_duplicate_submission(tmp_path):
    store,sid=session(tmp_path);jobs=ReconstructionJobs(tmp_path/'jobs')
    record=jobs.create(store,sid,{},True);jid=record['job_id']
    jobs.update(jid,state='monitoring_interrupted',kernel_ref='testowner/run',remote_source_verified=True,kernel_private_verified=True,error_type='ConnectionError')
    with pytest.raises(ValueError,match='unconfirmed'):jobs.create(store,sid,{},True)
    with pytest.raises(ValueError,match='identity'):jobs.resume_monitoring(jid,'testowner/other')
    jobs.resume_monitoring(jid,'testowner/run')
    assert jobs.read(jid)['state']=='submitted'
    assert jobs.read(jid)['monitoring_recovery_from']['state']=='monitoring_interrupted'
    jobs.update(jid,state='failed',error_type='RuntimeError')
    with pytest.raises(ValueError,match='eligible'):jobs.resume_monitoring(jid,'testowner/run')
    # Recover only the legacy transport failure, never an actual validation failure.
    jobs.update(jid,error_type='ConnectionError')
    jobs.resume_monitoring(jid,'testowner/run')
    assert jobs.read(jid)['kernel_ref']=='testowner/run'


@pytest.mark.parametrize('wrong_field',['id','dataset_sources'])
def test_monitor_requires_the_exact_notebook_and_dataset_before_polling(tmp_path,wrong_field):
    import importlib.util
    import sys
    store,sid=session(tmp_path);jobs=ReconstructionJobs(tmp_path/'jobs')
    record=jobs.create(store,sid,{},True);jid=record['job_id']
    jobs.update(jid,dataset_ref='testowner/expected-inputs')
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('monitor_identity_test',root/'scripts/kaggle_capture_worker.py')
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    class FakeAPI:
        def kernels_pull(self,ref,folder,**kwargs):
            path=Path(folder);path.mkdir()
            metadata={'id':ref,'dataset_sources':['testowner/expected-inputs'],'is_private':True,'enable_gpu':True,'code_file':'run.py'}
            metadata[wrong_field]='testowner/other' if wrong_field=='id' else ['testowner/other-inputs']
            (path/'kernel-metadata.json').write_text(json.dumps(metadata))
            (path/'run.py').write_text('pinned source')
        def kernels_status(self,ref):
            raise AssertionError('Wrong identity must be rejected before polling')
    with pytest.raises(RuntimeError,match='identity/dataset'):
        worker.monitor_existing(FakeAPI(),jobs,jid,jobs.directory(jid),'testowner/run','pinned source',sys.executable)


def test_worker_rejects_unverified_remote_privacy_before_kernel_submission(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from types import ModuleType, SimpleNamespace
    store, sid = session(tmp_path)
    jobs = ReconstructionJobs(tmp_path / 'jobs')
    record = jobs.create(store, sid, {}, True)
    calls = []
    class FakeAPI:
        def authenticate(self):
            pass
        def dataset_create_new(self, folder, **kwargs):
            calls.append(('dataset', kwargs['public']))
            return SimpleNamespace(error=None)
        def dataset_list(self, **kwargs):
            return [SimpleNamespace(ref='testowner/' + kwargs['search'], is_private=False)]
        def kernels_push(self, folder):
            calls.append(('kernel', folder))
            raise AssertionError('Private dataset verification must precede kernel submission')
    for name in ('kaggle', 'kaggle.api'):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    fake = ModuleType('kaggle.api.kaggle_api_extended')
    fake.KaggleApi = FakeAPI
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('job_worker_test', root / 'scripts/kaggle_capture_worker.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(RuntimeError, match='privacy'):
        module.run(jobs.root, record['job_id'], 'testowner', sys.executable)
    assert calls == [('dataset', False)]
    saved = jobs.read(record['job_id'])
    assert saved['state'] == 'failed' and saved['quality_status'] == 'unverified'
    assert 'kernel_ref' not in saved


def test_resumed_upload_preserves_file_and_rejects_changed_bytes(tmp_path):
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('bounded_worker', root/'scripts/kaggle_capture_worker.py')
    worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    source = tmp_path/'source.bin'; destination = tmp_path/'upload.bin'
    source.write_bytes(b'frozen bytes')
    worker.stage_upload_file(source, destination)
    before = destination.stat().st_mtime_ns
    worker.stage_upload_file(source, destination)
    assert destination.stat().st_mtime_ns == before
    source.write_bytes(b'different bytes')
    with pytest.raises(ValueError, match='frozen input'):
        worker.stage_upload_file(source, destination)
    assert destination.read_bytes() == b'frozen bytes'


def test_sdk_request_timeouts_preserve_explicit_values(monkeypatch):
    import importlib.util, requests
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('bounded_worker', root/'scripts/kaggle_capture_worker.py')
    worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    calls = []
    monkeypatch.setattr(requests.sessions.Session, 'send', lambda self, request, **kwargs: calls.append(kwargs))
    worker.configure_request_timeouts()
    session = requests.Session()
    session.send(object(), timeout=None)
    session.send(object(), timeout=7)
    assert calls[0]['timeout'] == (20, 120)
    assert calls[1]['timeout'] == 7


def test_retry_absence_checks_all_pages_and_blocks_existing_notebook():
    import importlib.util
    from types import SimpleNamespace
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('retry_worker', root/'scripts/retry_capture_submission.py')
    worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    control = 'owner/control'; requested = 'owner/requested'
    class API:
        def kernels_list(self, **kwargs):
            if kwargs['page'] == 1:
                return [SimpleNamespace(ref=control)] + [SimpleNamespace(ref=f'owner/{i}') for i in range(99)]
            return [SimpleNamespace(ref=requested)]
        def kernels_status(self, ref):
            return SimpleNamespace(status=SimpleNamespace(name='COMPLETE'))
    with pytest.raises(ValueError, match='already exists'):
        worker.verify_absence(API(), requested, control)


@pytest.mark.parametrize('rows', [None, [], [None]])
def test_retry_absence_rejects_unavailable_or_wrong_account(rows):
    import importlib.util
    from types import SimpleNamespace
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('retry_worker', root/'scripts/retry_capture_submission.py')
    worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    api = SimpleNamespace(kernels_list=lambda **kwargs: rows)
    with pytest.raises(ValueError):
        worker.verify_absence(api, 'owner/requested', 'owner/control')


def test_retry_absence_requires_accessible_control_and_complete_listing():
    import importlib.util
    from types import SimpleNamespace
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('retry_worker', root/'scripts/retry_capture_submission.py')
    worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    api = SimpleNamespace(kernels_list=lambda **kwargs: [SimpleNamespace(ref='owner/control')],
                          kernels_status=lambda ref: SimpleNamespace(status=SimpleNamespace(name='COMPLETE')))
    checked = worker.verify_absence(api, 'owner/requested', 'owner/control')
    assert checked['account_notebook_count'] == 1 and checked['requested_notebook_absent']
