"""Check direct pinned requirements against PyPI metadata before GPU submission.

This is a pin compatibility check, not a full resolver or CUDA/import test.
It never installs packages, mutates a submission, or starts a GPU notebook.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import urllib.request

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version


def source_dependencies(source):
    assignments = [node for node in ast.walk(ast.parse(source))
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == 'dependencies'
                           for target in node.targets)]
    if len(assignments) != 1:
        raise ValueError('Expected exactly one literal dependency list')
    return ast.literal_eval(assignments[0].value)


def audit_pins(dependencies, metadata):
    pins, vcs = {}, []
    for value in dependencies:
        if value.startswith('git+'):
            vcs.append(value)
            continue
        requirement = Requirement(value)
        specs = list(requirement.specifier)
        if len(specs) != 1 or specs[0].operator != '==' or '*' in specs[0].version:
            raise ValueError('Only exact version pins can be audited')
        name = canonicalize_name(requirement.name)
        if name in pins:
            raise ValueError('Duplicate dependency pin')
        pins[name] = specs[0].version
    environment = default_environment()
    environment.update(python_version='3.12', python_full_version='3.12.0',
                       sys_platform='linux', platform_system='Linux',
                       platform_machine='x86_64', extra='')
    conflicts, unchecked = [], []
    for name, version in pins.items():
        info = metadata[name]['info']
        if canonicalize_name(info['name']) != name or Version(info['version']) != Version(version):
            raise ValueError('Package metadata identity differs from requested pin')
        for value in info.get('requires_dist') or []:
            requirement = Requirement(value)
            # Include requested extras, as well as base runtime requirements.
            extras = Requirement(next(v for v in dependencies if not v.startswith('git+')
                                      and canonicalize_name(Requirement(v).name) == name)).extras
            active = requirement.marker is None or any(
                requirement.marker.evaluate(dict(environment, extra=extra))
                for extra in {''} | set(extras))
            if not active:
                continue
            dependency = canonicalize_name(requirement.name)
            if dependency in pins:
                if not requirement.specifier.contains(pins[dependency], prereleases=True):
                    conflicts.append({'package': name, 'requires': value,
                                      'incompatible_pin': dependency + '==' + pins[dependency]})
            else:
                unchecked.append({'package': name, 'requires': value})
    return {'scope': 'Direct-pin metadata compatibility for Linux Python 3.12; not full dependency resolution, imports or CUDA execution',
            'pins': pins, 'conflicts': conflicts, 'compatible_direct_pins': not conflicts,
            'unpinned_transitive_requirements': unchecked,
            'vcs_requirements_not_resolved': vcs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    dependencies = source_dependencies(args.source.read_text(encoding='utf-8'))
    metadata, hashes = {}, {}
    for value in dependencies:
        if value.startswith('git+'):
            continue
        requirement = Requirement(value)
        name = canonicalize_name(requirement.name)
        version = next(iter(requirement.specifier)).version
        with urllib.request.urlopen(f'https://pypi.org/pypi/{name}/{version}/json', timeout=60) as response:
            raw = response.read()
        metadata[name] = json.loads(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    report = audit_pins(dependencies, metadata)
    report['pypi_response_sha256'] = hashes
    report['source_sha256'] = hashlib.sha256(args.source.read_bytes()).hexdigest()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'compatible_direct_pins': report['compatible_direct_pins'],
                      'conflicts': report['conflicts']}))
    if report['conflicts']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
