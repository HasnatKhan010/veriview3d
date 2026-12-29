"""Create an orbit from the captured camera axes, with four inspection views."""
import hashlib
import json
from pathlib import Path

import numpy as np


def orbit(views, offset=0.):
    centers = np.linalg.inv(views)[:, :3, 3]
    forward = views[:, 2, :3]
    planes = np.eye(3) - forward[:, :, None] * forward[:, None, :]
    target = np.linalg.solve(planes.sum(0), np.einsum('nij,nj->i', planes, centers))
    up = -views[:, 1, :3].mean(axis=0)
    up /= np.linalg.norm(up)
    radial = centers-target
    height = radial @ up
    planar = radial-height[:, None]*up
    radius = np.linalg.norm(planar, axis=1)
    u = planar[0]/radius[0]
    v = np.cross(up, u)
    frames = []
    for index, angle in enumerate(np.r_[np.linspace(0, 2*np.pi, 10), 0, 1.7, 3.5, 5.2]+offset):
        ray = u*np.cos(angle)+v*np.sin(angle)
        r = np.median(radius)
        h = np.median(height)
        if index == 10:
            r *= .79
            h *= .79
        if index == 11:
            h = np.percentile(height, 95)
        if index == 12:
            h = np.percentile(height, 30)
        if index == 13:
            r = np.percentile(radius, 90)
        position = target + r*ray + h*up
        back = position-target
        dist = np.linalg.norm(back)
        back /= dist
        right = np.cross(up, back)
        right /= np.linalg.norm(right)
        matrix = np.eye(4)
        matrix[:3] = np.column_stack((right, np.cross(back, right), back, position))
        frames.append(dict(matrix=matrix.T.ravel().round(8).tolist(), distance=float(dist)))
    return frames


if __name__ == '__main__':
    site = Path('site/bonsai')
    data = np.load('results/bonsai/poses.npz')
    report = json.loads(Path('results/bonsai/report7000.json').read_text())
    asset = (site/'bonsai.spz').read_bytes()
    fov = np.degrees(2*np.arctan(data['size'][1]/(2*data['ks'][0, 1, 1])))
    tour = dict(fov=float(fov), frames=orbit(data['views']), asset='./bonsai.spz',
                points=report['points'], degree=2, bytes=len(asset), photos=report['photos'], padding=.94, widthFactor=.70)
    (site/'tour.json').write_text(json.dumps(tour, indent=2)+'\n')
    provenance = dict(asset='bonsai.spz', asset_sha256=hashlib.sha256(asset).hexdigest(),
                      asset_bytes=len(asset), training=report)
    (site/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
