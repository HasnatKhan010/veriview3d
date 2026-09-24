"""The local viewer must deliver complete binary splats, including large ones."""

from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
from threading import Thread
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_local_app import Handler, static_files  # noqa: E402


def test_full_splat_stream(tmp_path):
    payload = bytes(range(256)) * 2500  # 640,000 bytes; formerly truncated on Windows.
    asset = tmp_path / "model.splat"
    asset.write_bytes(payload)
    route = "/assets/rhino-oracle.splat"
    original = static_files[route]

    class LocalHandler(Handler):
        def _allowed_origin(self):
            return True

    static_files[route] = (asset, "application/octet-stream")
    server = ThreadingHTTPServer(("127.0.0.1", 0), LocalHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    try:
        thread.start()
        with urlopen(f"http://127.0.0.1:{server.server_port}{route}", timeout=10) as response:
            assert int(response.headers["Content-Length"]) == len(payload)
            assert response.read() == payload
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        static_files[route] = original
