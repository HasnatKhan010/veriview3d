"""Adapt pinned viewer navigation to the coordinate scale of an object asset."""


def object_orbit_script(source):
    # Preserve the downloaded MIT source on disk; adapt only the served response.
    if source.count('let d = 4;') != 4:
        raise ValueError('Pinned viewer orbit implementation differs')
    prefix = '''// VeriView3D object navigation adaptation; original renderer unchanged.
const requestedObjectOrbitDistance = Number(new URLSearchParams(location.search).get("orbitDistance"));
const objectOrbitDistance = Number.isFinite(requestedObjectOrbitDistance) && requestedObjectOrbitDistance >= 0.1 && requestedObjectOrbitDistance <= 100 ? requestedObjectOrbitDistance : 4;
'''
    return prefix + source.replace('let d = 4;', 'let d = objectOrbitDistance;')
