"""Run private capture, point-cloud and Gaussian viewers on localhost."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import json
import os
import subprocess
from pathlib import Path
import re
import sys
import tempfile
import traceback
from urllib.parse import parse_qs, quote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.session_store import CaptureSessionStore, MAX_IMAGE_BYTES  # noqa: E402
from veriview3d.capture_package import build_foreground_package  # noqa: E402
from veriview3d.viewer_navigation import object_orbit_script  # noqa: E402


store = CaptureSessionStore(ROOT / "data" / "sessions")
from veriview3d.reconstruction_jobs import ReconstructionJobs
from veriview3d.mask_review import MaskReviews, enclosed_hole_preview
mask_reviews = MaskReviews(ROOT / 'data/mask_reviews')
mask_review_path = re.compile(r'^/api/mask-reviews/([0-9a-f]{32})(?:/(?:photos/([1-5])/(photo|mask|approve|hole-preview)|(approved\.zip|capture\.npz)))?$')
jobs = ReconstructionJobs(ROOT / "data" / "reconstruction_jobs")
job_path = re.compile(r"^/api/reconstructions/([0-9a-f]{32})(?:/(asset\.splat|preview))?$")

def cloud_config():
    owner = os.environ.get("VERIVIEW3D_KAGGLE_OWNER", "")
    python = Path(os.environ.get("VERIVIEW3D_CLOUD_PYTHON", str(ROOT / ".venv/Scripts/python.exe")))
    return owner, python

def launch_reconstruction(record):
    owner, python = cloud_config()
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    path = jobs.directory(record["job_id"])
    with (path / "worker.log").open("w", encoding="utf-8") as log:
        subprocess.Popen([str(python), "-X", "utf8", str(ROOT / "scripts/kaggle_capture_worker.py"), "--job-root", str(jobs.root), "--job-id", record["job_id"], "--owner", owner, "--validation-python", sys.executable], stdout=log, stderr=log, creationflags=flags)

session_path = re.compile(r"^/api/sessions/([0-9a-f]{32})(?:/photos)?$")
session_photo_path = re.compile(r"^/api/sessions/([0-9a-f]{32})/photos/([1-5])$")
session_box_path = re.compile(r"^/api/sessions/([0-9a-f]{32})/photos/([1-5])/box$")
session_package_path = re.compile(r"^/api/sessions/([0-9a-f]{32})/foreground-package$")
static_files = {
    "/mask-review/": (ROOT / "viewer/mask_review.html", "text/html; charset=utf-8"),
    "/reconstruction/": (ROOT / "viewer/reconstruction_job.html", "text/html; charset=utf-8"),
    "/experiments/navi-third/": (ROOT / "viewer" / "navi_third_appearance.html", "text/html; charset=utf-8"),
    "/experiments/navi-third/report.json": (
        ROOT / "results/navi_third/appearance_evaluation_v1/report.json", "application/json"
    ),
    "/": (ROOT / "viewer" / "capture.html", "text/html; charset=utf-8"),
    "/viewer/": (ROOT / "viewer" / "index.html", "text/html; charset=utf-8"),
    "/viewer/ply.mjs": (ROOT / "viewer" / "ply.mjs", "text/javascript; charset=utf-8"),
    "/viewer/mesh/": (ROOT / "viewer" / "mesh.html", "text/html; charset=utf-8"),
    "/viewer/mesh/model-viewer.min.js": (
        ROOT / "results" / "third_party" / "google_model_viewer" / "model-viewer.min.js",
        "text/javascript; charset=utf-8",
    ),
    "/assets/rhino-generative.glb": (
        ROOT / "results" / "navi_rhino" / "mesh_kaggle" / "rhino_multiview_mesh.glb",
        "model/gltf-binary",
    ),
    "/viewer/splat/": (
        ROOT / "results" / "third_party" / "antimatter15_splat" / "index.html",
        "text/html; charset=utf-8",
    ),
    "/viewer/splat/main.js": (
        ROOT / "results" / "third_party" / "antimatter15_splat" / "main.js",
        "text/javascript; charset=utf-8",
    ),
    "/assets/rhino-oracle.splat": (
        ROOT / "results" / "navi_rhino" / "gsplat_kaggle" / "rhino_oracle.splat",
        "application/octet-stream",
    ),
    "/assets/rhino-estimated.splat": (
        ROOT / "results" / "navi_rhino" / "estimated_gsplat_kaggle" / "rhino_estimated.splat",
        "application/octet-stream",
    ),
    "/assets/rhino-densified.splat": (
        ROOT / "results" / "navi_rhino" / "densify_kaggle" / "rhino_densified.splat",
        "application/octet-stream",
    ),
    "/sample/lego.ply": (
        ROOT / "results" / "lego_object_trial_v2" / "lego_four_view_points.ply",
        "application/octet-stream",
    ),
    "/sample/lego-support.ply": (
        ROOT / "results" / "evidence_map" / "lego_photo_support.ply",
        "application/octet-stream",
    ),
}

DEPTH_BRANCHES = ('hull_average', 'depth_average', 'depth_source')
static_files['/experiments/photo-only-depth/'] = (ROOT / 'viewer/photo_only_depth.html', 'text/html; charset=utf-8')
static_files['/experiments/photo-only-depth/report.json'] = (ROOT / 'results/navi_third/depth_evaluation_v2/report.json', 'application/json')
for branch in DEPTH_BRANCHES:
    static_files[f'/assets/photo-only-depth-{branch}.splat'] = (ROOT / 'results/navi_third/depth_gpu_v2' / branch / 'preview.splat', 'application/octet-stream')
    for step in (500, 3000):
        for frame_id in (17, 20, 18, 1, 7, 23, 13, 19):
            filename = f'r_{frame_id:03}.png'
            static_files[f'/experiments/photo-only-depth/images/{branch}/{step}/{filename}'] = (
                ROOT / 'results/navi_third/depth_evaluation_v2/display' / branch / f'step_{step:04}' / filename, 'image/png')
for frame_id in (17, 20, 18, 1, 7, 23, 13, 19):
    filename = f'r_{frame_id:03}.png'
    static_files[f'/experiments/photo-only-depth/images/reference/{filename}'] = (
        ROOT / 'results/navi_third/depth_evaluation_v2/display/reference' / filename, 'image/png')

INTRINSICS_BRANCHES = ('annotated_shared_init', 'estimated_shared_init', 'estimated_oracle_intrinsics')
static_files['/experiments/navi-intrinsics/'] = (ROOT / 'viewer/navi_third_intrinsics.html', 'text/html; charset=utf-8')
static_files['/experiments/navi-intrinsics/report.json'] = (ROOT / 'results/navi_third/intrinsics_evaluation_v1/report.json', 'application/json')
for branch in INTRINSICS_BRANCHES:
    for step in (500, 3000):
        for frame_id in (17, 20, 18, 1, 7, 23, 13, 19):
            filename = f'r_{frame_id:03}.png'
            static_files[f'/experiments/navi-intrinsics/images/{branch}/{step}/{filename}'] = (
                ROOT / 'results/navi_third/intrinsics_evaluation_v1/display' / branch / f'step_{step:04}' / filename, 'image/png')
for frame_id in (17, 20, 18, 1, 7, 23, 13, 19):
    filename = f'r_{frame_id:03}.png'
    static_files[f'/experiments/navi-intrinsics/images/reference/{filename}'] = (
        ROOT / 'results/navi_third/intrinsics_evaluation_v1/display/reference' / filename, 'image/png')

THIRD_BRANCHES = ("annotated_shared_init", "estimated_shared_init", "estimated_own_init")
SURFACE_BRANCHES = ("volume_average", "surface_average", "surface_visible")
static_files["/experiments/navi-surface/"] = (ROOT / "viewer/navi_third_surface.html", "text/html; charset=utf-8")
static_files["/experiments/navi-surface/report.json"] = (ROOT / "results/navi_third/surface_evaluation_v1/report.json", "application/json")
for branch in SURFACE_BRANCHES:
    static_files[f"/assets/navi-surface-{branch}.splat"] = (ROOT / "results/navi_third/surface_gpu_v1" / branch / "preview.splat", "application/octet-stream")
    for step in (500, 3000):
        for frame_id in (17, 20, 18, 1, 7, 23, 13, 19):
            filename = f"r_{frame_id:03}.png"
            static_files[f"/experiments/navi-surface/images/{branch}/{step}/{filename}"] = (
                ROOT / "results/navi_third/surface_evaluation_v1/display" / branch / f"step_{step:04}" / filename, "image/png")
for frame_id in (17, 20, 18, 1, 7, 23, 13, 19):
    filename = f"r_{frame_id:03}.png"
    static_files[f"/experiments/navi-surface/images/reference/{filename}"] = (ROOT / "results/navi_third/surface_evaluation_v1/display/reference" / filename, "image/png")
static_files['/experiments/photo-only-reserved/'] = (ROOT / 'viewer/photo_only_reserved.html', 'text/html; charset=utf-8')
static_files['/experiments/photo-only-reserved/report.json'] = (ROOT / 'results/navi_third/photo_only_reserved_evaluation_v1/report.json', 'application/json')
for frame_id in (17, 20, 18, 1, 7, 23, 13, 19):
    filename = f'r_{frame_id:03}.png'
    for branch in ('reference', 'photo_only'):
        static_files[f'/experiments/photo-only-reserved/images/{branch}/{filename}'] = (
            ROOT / 'results/navi_third/photo_only_reserved_evaluation_v1/display' / branch / filename, 'image/png')

PHOTO_ONLY_ROOT = ROOT / "results/navi_third/photo_only_gpu_v1"
static_files["/experiments/photo-only/"] = (ROOT / "viewer/photo_only.html", "text/html; charset=utf-8")
static_files["/experiments/photo-only/report.json"] = (PHOTO_ONLY_ROOT / "capture_reconstruction_report.json", "application/json")
static_files["/assets/photo-only-box.splat"] = (PHOTO_ONLY_ROOT / "preview.splat", "application/octet-stream")
for index in range(1, 6):
    for kind, filename in (("rgb", f"input_{index}_rgb512.png"), ("mask", f"photo_{index}_mask.png"), ("render", f"input_{index}_render.png")):
        static_files[f"/experiments/photo-only/images/{index}/{kind}.png"] = (PHOTO_ONLY_ROOT / filename, "image/png")
PAPERWEIGHT_FIVE_ROOT = ROOT / "results/paperweight_five/gpu_v1"
static_files["/experiments/paperweight-five/"] = (ROOT / "viewer/paperweight_five.html", "text/html; charset=utf-8")
static_files["/experiments/paperweight-five/report.json"] = (PAPERWEIGHT_FIVE_ROOT / "capture_reconstruction_report.json", "application/json")
static_files["/assets/paperweight-five.splat"] = (PAPERWEIGHT_FIVE_ROOT / "preview.splat", "application/octet-stream")
for index in range(1, 6):
    for kind, filename in (("rgb", f"input_{index}_rgb512.png"), ("mask", f"photo_{index}_mask.png"), ("render", f"input_{index}_render.png")):
        static_files[f"/experiments/paperweight-five/images/{index}/{kind}.png"] = (PAPERWEIGHT_FIVE_ROOT / filename, "image/png")
THIRD_HELDOUT_IDS = (17, 20, 18, 1, 7, 23, 13, 19)
for branch in THIRD_BRANCHES:
    static_files[f"/assets/navi-third-{branch}.splat"] = (
        ROOT / "results/navi_third/appearance_gpu_v1" / branch / "preview.splat", "application/octet-stream"
    )
    for step in (500, 3000):
        for frame_id in THIRD_HELDOUT_IDS:
            filename = f"r_{frame_id:03}.png"
            static_files[f"/experiments/navi-third/images/{branch}/{step}/{filename}"] = (
                ROOT / "results/navi_third/appearance_evaluation_v1/display" / branch / f"step_{step:04}" / filename,
                "image/png",
            )
for frame_id in THIRD_HELDOUT_IDS:
    filename = f"r_{frame_id:03}.png"
    static_files[f"/experiments/navi-third/images/reference/{filename}"] = (
        ROOT / "results/navi_third/appearance_evaluation_v1/display/reference" / filename, "image/png"
    )


def local_hosts(port: int) -> set[str]:
    return {f"127.0.0.1:{port}", f"localhost:{port}"}


def navi_third_demo_url(branch: str, host: str, *, port: int = 8000) -> str:
    if branch not in THIRD_BRANCHES or host not in local_hosts(port):
        raise ValueError("Unexpected third-object demo or host")
    manifest = json.loads((ROOT / "data/navi_third_appearance_upload/manifest.json").read_text(encoding="utf-8"))
    matrix = [list(row) for row in manifest["branches"]["annotated_shared_init"]["views"][0]]
    for axis in range(3):
        matrix[axis][3] *= 1.5
    column_major = [matrix[row][column] for column in range(4) for row in range(4)]
    asset = quote(f"http://{host}/assets/navi-third-{branch}.splat", safe="")
    view = quote(json.dumps(column_major, separators=(",", ":")), safe="")
    return f"/viewer/splat/?url={asset}#{view}"


def photo_only_demo_url(host: str, asset_name: str = 'photo-only-box', *, port: int = 8000) -> str:
    if host not in local_hosts(port):
        raise ValueError("Unexpected local host")
    if asset_name not in {'photo-only-box', 'paperweight-five', *(f'photo-only-depth-{branch}' for branch in DEPTH_BRANCHES)}:
        raise ValueError('Unexpected photo-only asset')
    report_root = PAPERWEIGHT_FIVE_ROOT if asset_name == "paperweight-five" else PHOTO_ONLY_ROOT
    report = json.loads((report_root / "capture_reconstruction_report.json").read_text(encoding="utf-8"))
    if report["status"] != "artifact_produced":
        raise ValueError("Photo-only reconstruction is incomplete")
    matrix = [list(row) for row in report["cameras"]["normalized_world_to_camera"][0]]
    for axis in range(3):
        matrix[axis][3] *= 1.5
    matrix[0][3] = matrix[1][3] = 0.0
    column_major = [matrix[row][column] for column in range(4) for row in range(4)]
    asset = quote(f"http://{host}/assets/{asset_name}.splat", safe="")
    view = quote(json.dumps(column_major, separators=(",", ":")), safe="")
    return f"/viewer/splat/?url={asset}&orbitDistance={abs(matrix[2][3]):.8f}#{view}"


def navi_surface_demo_url(branch: str, host: str, *, port: int = 8000) -> str:
    if branch not in SURFACE_BRANCHES or host not in local_hosts(port):
        raise ValueError("Unexpected surface variant or local host")
    manifest = json.loads((ROOT / "data/navi_third_surface_upload/manifest.json").read_text(encoding="utf-8"))
    matrix = [list(row) for row in manifest["branches"][branch]["views"][0]]
    matrix[0][3] = matrix[1][3] = 0.0
    matrix[2][3] *= 1.5
    column_major = [matrix[row][column] for column in range(4) for row in range(4)]
    asset = quote(f"http://{host}/assets/navi-surface-{branch}.splat", safe="")
    view = quote(json.dumps(column_major, separators=(",", ":")), safe="")
    return f"/viewer/splat/?url={asset}&orbitDistance={abs(matrix[2][3]):.8f}#{view}"


def navi_splat_demo_url(asset: str, host: str, *, port: int = 8000) -> str:
    """Use one reserved annotated view only to set the private demo camera."""
    if asset not in {"oracle", "estimated", "densified"}:
        raise ValueError("Unknown local demo asset")
    if host not in local_hosts(port):
        raise ValueError("Unexpected local host")
    path = ROOT / "data" / "navi_rhino" / "processed_v1" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    frame = next(row for row in manifest["frames"] if row["frame_id"] == 29)
    matrix = [list(row) for row in frame["world_to_camera_opencv"]]
    for axis in range(3):
        matrix[axis][3] *= 1.5 / 100.0  # Back away from the object for navigation.
    column_major = [matrix[row][column] for column in range(4) for row in range(4)]
    base = f"http://{host}"
    splat_url = quote(f"{base}/assets/rhino-{asset}.splat", safe="")
    view = quote(json.dumps(column_major, separators=(",", ":")), safe="")
    return f"/viewer/splat/?url={splat_url}#{view}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        # Desktop-launched sessions may not keep a writable stderr attached.
        # A failed access log must never abort an otherwise valid response.
        return

    def _allowed_origin(self) -> bool:
        allowed = local_hosts(self.server.server_port)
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

    def _photo_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "-1"))
        if not 0 < length <= MAX_IMAGE_BYTES:
            raise ValueError("Photo body must be nonempty and at most 15 MB")
        data = self.rfile.read(length)
        if len(data) != length:
            raise ValueError("Incomplete photo upload")
        return data

    def do_GET(self) -> None:
        if not self._allowed_origin():
            return
        route = urlsplit(self.path).path
        review_match = mask_review_path.fullmatch(route)
        if review_match:
            try:
                review_id, index, kind, export = review_match.groups()
                if not index and not export:
                    return self._json(200, mask_reviews.read(review_id))
                if export == 'capture.npz':
                    focal = parse_qs(urlsplit(self.path).query).get('equivalent_mm', [])
                    if len(focal) != 1:
                        raise ValueError('Supply one 35 mm equivalent focal length')
                    data = mask_reviews.colab_capture(review_id, float(focal[0]))
                elif kind == 'hole-preview':
                    data = mask_reviews.preview_holes(review_id,int(index),int(self.headers.get('X-Mask-Revision','-1')))
                else: data = mask_reviews.export(review_id) if export else mask_reviews.image(review_id, int(index), kind)
                self.send_response(200)
                mime = 'application/octet-stream' if export == 'capture.npz' else 'application/zip'
                self.send_header('Content-Type', mime if export else 'image/png')
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Content-Type-Options', 'nosniff')
                if export:
                    filename = 'capture.npz' if export == 'capture.npz' else 'approved-masks.zip'
                    self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
                self.end_headers(); self.wfile.write(data); return
            except Exception as error:
                return self._error(error)
        if route == "/favicon.ico":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if route.startswith('/demo/photo-only-depth-'):
            branch = route.removeprefix('/demo/photo-only-depth-')
            if branch not in DEPTH_BRANCHES or not static_files[f'/assets/photo-only-depth-{branch}.splat'][0].is_file():
                return self._json(404, {'error': 'Depth variant or asset unavailable'})
            if not static_files['/viewer/splat/main.js'][0].is_file():
                return self._json(404, {'error': 'Pinned viewer unavailable'})
            try:
                location = photo_only_demo_url(self.headers['Host'], f'photo-only-depth-{branch}', port=self.server.server_port)
            except (FileNotFoundError, ValueError, KeyError):
                return self._json(404, {'error': 'Depth preview metadata unavailable or invalid'})
            self.send_response(302)
            self.send_header('Location', location)
            self.send_header('Content-Length', '0')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            return
        if route.startswith("/demo/navi-surface-"):
            branch = route.removeprefix("/demo/navi-surface-")
            if branch not in SURFACE_BRANCHES or not static_files[f"/assets/navi-surface-{branch}.splat"][0].is_file():
                return self._json(404, {"error": "Surface variant or asset unavailable"})
            if not static_files["/viewer/splat/main.js"][0].is_file():
                return self._json(404, {"error": "Pinned viewer unavailable"})
            try:
                location = navi_surface_demo_url(branch, self.headers["Host"], port=self.server.server_port)
            except (FileNotFoundError, ValueError, KeyError):
                return self._json(404, {"error": "Surface metadata unavailable or invalid"})
            self.send_response(302)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        if route == "/demo/paperweight-five":
            if not static_files["/assets/paperweight-five.splat"][0].is_file() or not static_files["/viewer/splat/main.js"][0].is_file():
                return self._json(404, {"error": "Photo-only asset or local viewer unavailable"})
            try:
                location = photo_only_demo_url(self.headers["Host"], "paperweight-five", port=self.server.server_port)
            except (FileNotFoundError, ValueError, KeyError):
                return self._json(404, {"error": "Photo-only reconstruction report unavailable or incomplete"})
            self.send_response(302)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        if route == "/demo/photo-only-box":
            if not static_files["/assets/photo-only-box.splat"][0].is_file() or not static_files["/viewer/splat/main.js"][0].is_file():
                return self._json(404, {"error": "Photo-only asset or local viewer unavailable"})
            try:
                location = photo_only_demo_url(self.headers["Host"], port=self.server.server_port)
            except (FileNotFoundError, ValueError, KeyError):
                return self._json(404, {"error": "Photo-only reconstruction report unavailable or incomplete"})
            self.send_response(302)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        if route.startswith("/demo/navi-third-"):
            branch = route.removeprefix("/demo/navi-third-")
            if branch not in THIRD_BRANCHES:
                return self._json(404, {"error": "Unknown third-object variant"})
            if not static_files[f"/assets/navi-third-{branch}.splat"][0].is_file():
                return self._json(404, {"error": "Third-object asset not available"})
            if not static_files["/viewer/splat/main.js"][0].is_file():
                return self._json(404, {"error": "Run scripts/fetch_splat_viewer.py first"})
            try:
                location = navi_third_demo_url(branch, self.headers["Host"], port=self.server.server_port)
            except FileNotFoundError:
                return self._json(404, {"error": "Third-object benchmark metadata not available"})
            self.send_response(302)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        if route == "/demo/rhino-mesh":
            if not static_files["/assets/rhino-generative.glb"][0].is_file():
                return self._json(404, {"error": "Mesh trial asset not available"})
            if not static_files["/viewer/mesh/model-viewer.min.js"][0].is_file():
                return self._json(404, {"error": "Run scripts/fetch_mesh_viewer.py first"})
            self.send_response(302)
            self.send_header("Location", "/viewer/mesh/")
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        if route in {"/demo/rhino-oracle", "/demo/rhino-estimated", "/demo/rhino-densified"}:
            asset = route.removeprefix("/demo/rhino-")
            if not static_files[f"/assets/rhino-{asset}.splat"][0].is_file():
                return self._json(404, {"error": "Demo asset not available"})
            if not static_files["/viewer/splat/main.js"][0].is_file():
                return self._json(404, {"error": "Run scripts/fetch_splat_viewer.py first"})
            try:
                location = navi_splat_demo_url(asset, self.headers["Host"], port=self.server.server_port)
            except (FileNotFoundError, StopIteration):
                return self._json(404, {"error": "NAVI benchmark metadata not available"})
            self.send_response(302)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        if route == "/viewer/splat/main.js":
            path = static_files[route][0]
            try:
                data = object_orbit_script(path.read_text(encoding="utf-8")).encode("utf-8")
            except (FileNotFoundError, ValueError):
                return self._json(404, {"error": "Pinned viewer source unavailable or differs"})
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if route in static_files:
            path, content_type = static_files[route]
            if not path.is_file():
                return self._json(404, {"error": "File not available"})
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with path.open("rb") as stream:
                while chunk := stream.read(64 * 1024):
                    self.wfile.write(chunk)
            return
        if route == "/api/reconstruction-config":
            owner, python = cloud_config()
            available = bool(re.fullmatch(r"[A-Za-z0-9_-]{3,50}", owner) and python.is_file())
            return self._json(200, {"cloud_available": available, "destination": "private Kaggle dataset and notebook", "quality_status": "experimental"})
        job_match = job_path.fullmatch(route)
        if job_match:
            try:
                job_id, action = job_match.groups()
                record = jobs.read(job_id)
                if not action:
                    return self._json(200, jobs.public(job_id))
                if record["state"] != "verified":
                    return self._json(409, {"error": "A verified saved artifact is required"})
                if record.get('job_kind') == 'segmentation':
                    return self._json(409, {'error': 'This job produced masks; inspect and approve them before reconstruction'})
                directory = jobs.directory(job_id)
                if action == "preview":
                    if not static_files['/viewer/splat/main.js'][0].is_file():
                        raise FileNotFoundError('Pinned Gaussian viewer is not available')
                    host = self.headers["Host"]
                    if host not in local_hosts(self.server.server_port):
                        raise ValueError("Unexpected host")
                    report = json.loads((directory / "output/capture_reconstruction_report.json").read_text(encoding="utf-8"))
                    matrix = [list(row) for row in report["cameras"]["normalized_world_to_camera"][0]]
                    for axis in range(3): matrix[axis][3] *= 1.5
                    matrix[0][3] = matrix[1][3] = 0.
                    flat = [matrix[row][col] for col in range(4) for row in range(4)]
                    asset = quote(f"http://{host}/api/reconstructions/{job_id}/asset.splat",safe="")
                    location = f"/viewer/splat/?url={asset}&orbitDistance={abs(matrix[2][3]):.8f}#" + quote(json.dumps(flat,separators=(",",":")),safe="")
                    self.send_response(302);self.send_header("Location",location);self.send_header("Content-Length","0");self.end_headers();return
                path = directory / "output/preview.splat"
                import hashlib
                report = json.loads((directory / "output/capture_reconstruction_report.json").read_text(encoding="utf-8"))
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != report["output_file_sha256"]["preview.splat"]:
                    raise ValueError("Saved Gaussian asset checksum changed")
                self.send_response(200);self.send_header("Content-Type","application/octet-stream");self.send_header("Content-Length",str(len(data)));self.send_header("Cache-Control","no-store");self.end_headers();self.wfile.write(data);return
            except Exception as error:
                return self._error(error)
        match = session_path.fullmatch(route)
        package_match = session_package_path.fullmatch(route)
        if package_match:
            temporary_dir = ROOT / "results" / "export_temp"
            temporary_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(prefix="capture_", suffix=".zip", dir=temporary_dir,
                                             delete=False) as temporary:
                package_path = Path(temporary.name)
            try:
                try:
                    build_foreground_package(store, package_match.group(1), package_path)
                except Exception as error:
                    return self._error(error)
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(package_path.stat().st_size))
                self.send_header("Content-Disposition", 'attachment; filename="veriview3d-foreground.zip"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                with package_path.open("rb") as stream:
                    while chunk := stream.read(64 * 1024):
                        self.wfile.write(chunk)
                return
            finally:
                package_path.unlink(missing_ok=True)
        photo_match = session_photo_path.fullmatch(route)
        if photo_match:
            try:
                path = store.photo_path(photo_match.group(1), int(photo_match.group(2)))
                data = path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)
                return
            except Exception as error:
                return self._error(error)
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
        if self.path == '/api/mask-reviews':
            try:
                if self.headers.get('Content-Type', '').split(';')[0] != 'application/json': raise ValueError('Expected JSON')
                length = int(self.headers.get('Content-Length', '-1'))
                if not 0 < length <= 4096: raise ValueError('Invalid review request size')
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict) or set(payload) != {'job_id'}: raise ValueError('Expected one job ID')
                record = jobs.read(payload['job_id'])
                if record['state'] != 'verified': raise ValueError('Mask review requires a verified saved job')
                directory = jobs.directory(payload['job_id'])
                return self._json(201, mask_reviews.create(directory / 'capture.zip', directory / 'output'))
            except Exception as error:
                return self._error(error)
        if self.path == "/api/reconstructions":
            try:
                owner, python = cloud_config()
                if not re.fullmatch(r"[A-Za-z0-9_-]{3,50}", owner) or not python.is_file():
                    raise ValueError("Private Kaggle worker is not configured on this server")
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    raise ValueError("Reconstruction request must be JSON")
                length = int(self.headers.get("Content-Length", "-1"))
                if not 0 < length <= 4096: raise ValueError("Invalid reconstruction request size")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload,dict) or set(payload) not in ({'session_id','cloud_consent'}, {'session_id','cloud_consent','job_kind'}, {'review_id','cloud_consent'}): raise ValueError('Unexpected capture job request fields')
                protocol = json.loads((ROOT / "benchmarks/capture_reconstruction_v1.json").read_text(encoding="utf-8"))
                if 'review_id' in payload:
                    record = jobs.create(None, None, protocol, payload['cloud_consent'], review=(mask_reviews,payload['review_id']))
                else:
                    if payload.get('job_kind','segmentation')!='segmentation':raise ValueError('Inspect and approve masks before application reconstruction')
                    record = jobs.create(store,payload['session_id'],protocol,payload['cloud_consent'],job_kind='segmentation')
                try: launch_reconstruction(record)
                except Exception:
                    jobs.update(record["job_id"],state="failed",message="Cloud worker could not be started.")
                    raise
                return self._json(202, jobs.public(record["job_id"]))
            except Exception as error:
                return self._error(error)
        match = session_path.fullmatch(self.path)
        if not match or not self.path.endswith("/photos"):
            return self._json(404, {"error": "Route not found"})
        try:
            saved = store.add_photo(match.group(1), self._photo_body())
            self._json(201, {"saved": saved.name, "quality": store.quality_report(match.group(1))})
        except Exception as error:
            self._error(error)

    def do_PUT(self) -> None:
        if not self._allowed_origin():
            return
        review_match = mask_review_path.fullmatch(urlsplit(self.path).path)
        if review_match and review_match.group(2):
            try:
                review_id, index, kind, _ = review_match.groups()
                revision = int(self.headers.get('X-Mask-Revision', '-1'))
                if kind == 'approve':
                    if int(self.headers.get('Content-Length', '0')) != 0: raise ValueError('Approval body must be empty')
                    record = mask_reviews.approve(review_id, int(index), revision)
                elif kind == 'mask':
                    if self.headers.get('Content-Type', '').split(';')[0] != 'image/png': raise ValueError('Expected PNG')
                    length = int(self.headers.get('Content-Length', '-1'))
                    if not 0 < length <= MAX_IMAGE_BYTES: raise ValueError('Mask exceeds upload limit')
                    record = mask_reviews.save(review_id, int(index), revision, self.rfile.read(length))
                else: raise ValueError('Review photos are immutable')
                return self._json(200, record)
            except Exception as error:
                return self._error(error)
        box_match = session_box_path.fullmatch(urlsplit(self.path).path)
        if box_match:
            try:
                if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                    raise ValueError("Box body must be JSON")
                length = int(self.headers.get("Content-Length", "-1"))
                if not 0 < length <= 4096:
                    raise ValueError("Box body must be nonempty and at most 4 KB")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict) or set(payload) != {"box", "photo_sha256"}:
                    raise ValueError("Expected box and photo_sha256 fields")
                box = store.set_box(box_match.group(1), int(box_match.group(2)),
                                    payload["box"], payload["photo_sha256"])
                return self._json(200, {"box": box, "quality": store.quality_report(box_match.group(1))})
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                return self._error(ValueError(f"Invalid box JSON: {error}"))
            except Exception as error:
                return self._error(error)
        match = session_photo_path.fullmatch(urlsplit(self.path).path)
        if not match:
            return self._json(404, {"error": "Route not found"})
        try:
            saved = store.replace_photo(match.group(1), int(match.group(2)), self._photo_body())
            self._json(200, {"replaced": saved.name, "quality": store.quality_report(match.group(1))})
        except Exception as error:
            self._error(error)

    def do_DELETE(self) -> None:
        if not self._allowed_origin():
            return
        review_match = mask_review_path.fullmatch(urlsplit(self.path).path)
        if review_match and not review_match.group(2) and not review_match.group(4):
            try:
                mask_reviews.delete(review_match.group(1))
                return self._json(200, {'deleted': True, 'cloud_data_deleted': False, 'job_snapshots_deleted': False})
            except Exception as error:
                return self._error(error)
        job_match = job_path.fullmatch(urlsplit(self.path).path)
        if job_match and not job_match.group(2):
            try:
                jobs.delete(job_match.group(1))
                return self._json(200, {"deleted": True, "remote_data_deleted": False})
            except Exception as error:
                return self._error(error)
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
        log_path = ROOT / "results" / "local_app_error.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(traceback.format_exc() + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="Local TCP port (default 8000)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port between 1 and 65535")
    server = LocalServer(("127.0.0.1", args.port), Handler)
    print(f"Open http://127.0.0.1:{args.port}/ for private local capture")
    print(f"Open http://127.0.0.1:{args.port}/viewer/ for point-cloud viewing")
    print(f"Open http://127.0.0.1:{args.port}/demo/rhino-oracle for the local Gaussian demo")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
