"""Serve one local research result with native SH; no external model fallback."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import shutil
from urllib.parse import urlsplit
import numpy as np
from fetch_native_gaussian_viewer import FILES

ROOT = Path(__file__).resolve().parents[1]


def serve(directory, vendor, port):
    directory, vendor = Path(directory), Path(vendor)
    for name, (_, digest) in FILES.items():
        path = vendor/name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Fetch/verify the pinned renderer first: {name}')
    output = directory/'output'

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            if route == '/camera.json':
                try:
                    report = json.loads((output/'standard_gsplat_report.json').read_text())
                    if report['state'] != 'completed':
                        raise ValueError('Training did not complete')
                    saved = np.load(output/'cameras_initialization.npz', allow_pickle=False)
                    index = int(saved['heldout_indices'][0])
                    matrix = saved['camtoworlds'][index].copy()
                    matrix[:3, :3] = matrix[:3, :3] @ np.diag([1,-1,-1])
                    camera_position = matrix[:3, 3]
                    target_distance = max(.1, float(np.linalg.norm(camera_position-np.median(saved['points'], axis=0))))
                    # The saved evaluation PNG supplies the actual camera size.
                    from PIL import Image
                    width, height = Image.open(output/'fit/renders/verified_0000.png').size
                    fov = math.degrees(2*math.atan(height/(2*saved['Ks'][index,1,1])))
                    title = report.get('viewer_title', 'Railway reconstruction · research baseline')
                    summary = report.get('viewer_summary', '263 RGB fitting views · 38 reserved RGB views. Camera/point/colour initialization uses the complete capture. Research result; inspect blur and geometry limits.')
                    data = json.dumps({'title':title, 'summary':summary, 'fov':fov, 'target_distance':target_distance,
                        'sh_degree': report.get('viewer_sh_degree', 3),
                        'three_camtoworld_column_major':matrix.T.reshape(-1).tolist()}).encode()
                except (OSError, KeyError, ValueError):
                    self.send_error(503, 'Training output is not available')
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if route == '/':
                path, content_type = ROOT/'viewer/native_gaussian.html', 'text/html; charset=utf-8'
            elif route == '/model-sh3.ply':
                path, content_type = output/'assets/model-sh3.ply', 'application/octet-stream'
            elif route.startswith('/vendor/') and route.removeprefix('/vendor/') in FILES:
                path, content_type = vendor/route.removeprefix('/vendor/'), 'text/javascript; charset=utf-8'
            else:
                self.send_error(404)
                return
            if not path.is_file():
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(path.stat().st_size))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            with path.open('rb') as stream:
                shutil.copyfileobj(stream, self.wfile, length=1024*1024)

    print(f'Local native SH viewer: http://127.0.0.1:{port}/', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--vendor', type=Path, default=ROOT/'results/standard_gsplat/viewer_vendor')
    parser.add_argument('--port', type=int, default=8012)
    args = parser.parse_args()
    serve(args.directory, args.vendor, args.port)
