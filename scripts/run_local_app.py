"""Run the private capture and point-cloud viewer on localhost."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
import traceback
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.session_store import CaptureSessionStore, MAX_IMAGE_BYTES  # noqa: E402


store = CaptureSessionStore(ROOT / "data" / "sessions")
session_path = re.compile(r"^/api/sessions/([0-9a-f]{32})(?:/photos)?$")
static_files = {
    "/": (ROOT / "viewer" / "capture.html", "text/html; charset=utf-8"),
    "/viewer/": (ROOT / "viewer" / "index.html", "text/html; charset=utf-8"),
    "/viewer/ply.mjs": (ROOT / "viewer" / "ply.mjs", "text/javascript; charset=utf-8"),
    "/sample/lego.ply": (
        ROOT / "results" / "lego_object_trial_v2" / "lego_four_view_points.ply",
        "application/octet-stream",
    ),
    "/sample/lego-support.ply": (
        ROOT / "results" / "evidence_map" / "lego_photo_support.ply",
        "application/octet-stream",
    ),
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        # Desktop-launched sessions may not keep a writable stderr attached.
        # A failed access log must never abort an otherwise valid response.
        return

    def _allowed_origin(self) -> bool:
        allowed = {"127.0.0.1:8000", "localhost:8000"}
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if host not in allowed or (origin and origin not in {f"http://{item}" for item in allowed}):
            self._json(403, {"error": "Only this local app may access capture sessions"})
            return False
        return True

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, error: Exception) -> None:
        if isinstance(error, (ValueError, FileExistsError)):
            code = 400
        elif isinstance(error, FileNotFoundError):
            code = 404
        else:
            code = 500
        self._json(code, {"error": str(error) if code != 500 else "Internal server error"})

    def do_GET(self) -> None:
        if not self._allowed_origin():
            return
        route = urlsplit(self.path).path
        if route in static_files:
            path, content_type = static_files[route]
            if not path.is_file():
                return self._json(404, {"error": "File not available"})
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        match = session_path.fullmatch(route)
        if match and not route.endswith("/photos"):
            try:
                return self._json(200, store.quality_report(match.group(1)))
            except Exception as error:
                return self._error(error)
        self._json(404, {"error": "Route not found"})

    def do_POST(self) -> None:
        if not self._allowed_origin():
            return
        if self.path == "/api/sessions":
            return self._json(201, {"session_id": store.create()})
        match = session_path.fullmatch(self.path)
        if not match or not self.path.endswith("/photos"):
            return self._json(404, {"error": "Route not found"})
        try:
            length = int(self.headers.get("Content-Length", "-1"))
            if not 0 < length <= MAX_IMAGE_BYTES:
                raise ValueError("Photo body must be nonempty and at most 15 MB")
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError("Incomplete photo upload")
            saved = store.add_photo(match.group(1), data)
            self._json(201, {"saved": saved.name, "quality": store.quality_report(match.group(1))})
        except Exception as error:
            self._error(error)

    def do_DELETE(self) -> None:
        if not self._allowed_origin():
            return
        match = session_path.fullmatch(self.path)
        if not match or self.path.endswith("/photos"):
            return self._json(404, {"error": "Route not found"})
        try:
            store.delete(match.group(1))
            self._json(200, {"deleted": True})
        except Exception as error:
            self._error(error)


class LocalServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address) -> None:
        with (ROOT / "results" / "local_app_error.log").open("a", encoding="utf-8") as stream:
            stream.write(traceback.format_exc() + "\n")


if __name__ == "__main__":
    server = LocalServer(("127.0.0.1", 8000), Handler)
    print("Open http://127.0.0.1:8000/ for private local capture")
    print("Open http://127.0.0.1:8000/viewer/ for point-cloud viewing")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
