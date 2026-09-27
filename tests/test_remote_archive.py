import io
import zipfile
import pytest
from veriview3d.remote_archive import RangeReader, extract_scene


def mock_ranges(monkeypatch, payload, status=206):
    def open_range(request, timeout):
        start, end = map(int, request.headers['Range'].split('=')[1].split('-'))
        response = io.BytesIO(payload[start:end+1])
        response.status = status
        response.headers = {'Content-Range': f'bytes {start}-{end}/{len(payload)}'}
        return response
    monkeypatch.setattr('urllib.request.urlopen', open_range)


def test_range_reader_crosses_blocks_and_seeks(monkeypatch):
    payload = bytes(range(100))
    mock_ranges(monkeypatch, payload)
    reader = RangeReader('https://example.org/capture.zip', len(payload), block_size=16)
    assert reader.read(23) == payload[:23]
    reader.seek(-9, 2)
    assert reader.read() == payload[-9:]
    reader.seek(0)
    assert reader.read(1000) == payload


def test_refuses_server_that_ignores_ranges(monkeypatch):
    mock_ranges(monkeypatch, b'abcd', status=200)
    with pytest.raises(ValueError, match='exact requested byte range'):
        RangeReader('https://example.org/capture.zip', 4).read()


def test_read_only_network_retry_is_bounded(monkeypatch):
    calls = []
    def failed(request, timeout):
        calls.append(request)
        raise TimeoutError('transient transport failure')
    monkeypatch.setattr('urllib.request.urlopen', failed)
    monkeypatch.setattr('time.sleep', lambda seconds: None)
    with pytest.raises(TimeoutError):
        RangeReader('https://example.org/capture.zip', 4).read()
    assert len(calls) == 3


def test_extract_only_requested_scene_and_reject_traversal(monkeypatch, tmp_path):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w') as stream:
        stream.writestr('tandt/train/images/one.jpg', b'photo')
        stream.writestr('tandt/train/sparse/0/cameras.bin', b'camera')
        stream.writestr('tandt/truck/images/other.jpg', b'other')
    payload = archive.getvalue()
    mock_ranges(monkeypatch, payload)
    report = extract_scene('https://example.org/capture.zip', len(payload), tmp_path)
    assert report['member_count'] == 2
    assert (tmp_path / 'images/one.jpg').read_bytes() == b'photo'
    assert not (tmp_path / 'images/other.jpg').exists()
    # A truncated cached image must be replaced, not accepted as source evidence.
    (tmp_path / 'images/one.jpg').write_bytes(b'wrong')
    extract_scene('https://example.org/capture.zip', len(payload), tmp_path)
    assert (tmp_path / 'images/one.jpg').read_bytes() == b'photo'
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w') as stream:
        stream.writestr('train/../../outside.txt', b'bad')
    payload = archive.getvalue()
    mock_ranges(monkeypatch, payload)
    with pytest.raises(ValueError, match='Unsafe archive member'):
        extract_scene('https://example.org/capture.zip', len(payload), tmp_path)
