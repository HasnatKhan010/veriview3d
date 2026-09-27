import importlib.util
from pathlib import Path


spec = importlib.util.spec_from_file_location('pin_audit', Path(__file__).parents[1] / 'scripts/audit_standard_dependencies.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_reproduces_actual_conflict_and_accepts_exact_required_version():
    metadata = {'nerfview': {'info': {'name': 'nerfview', 'version': '0.0.2',
                                    'requires_dist': ['viser==0.2.1', 'black; extra == "dev"']}},
                'viser': {'info': {'name': 'viser', 'version': '0.2.7', 'requires_dist': []}}}
    result = audit.audit_pins(['nerfview==0.0.2', 'viser==0.2.7'], metadata)
    assert result['conflicts'] == [{'package': 'nerfview', 'requires': 'viser==0.2.1',
                                   'incompatible_pin': 'viser==0.2.7'}]
    metadata['viser']['info']['version'] = '0.2.1'
    result = audit.audit_pins(['nerfview==0.0.2', 'viser==0.2.1'], metadata)
    assert result['compatible_direct_pins']
    assert not result['unpinned_transitive_requirements']


def test_checks_requested_extras_and_target_linux_marker():
    metadata = {'a': {'info': {'name': 'a', 'version': '1',
                             'requires_dist': ['b>=2; extra == "image"', 'c>=2; platform_system == "Linux"']}},
                'b': {'info': {'name': 'b', 'version': '1', 'requires_dist': []}},
                'c': {'info': {'name': 'c', 'version': '1', 'requires_dist': []}}}
    result = audit.audit_pins(['a[image]==1', 'b==1', 'c==1'], metadata)
    assert len(result['conflicts']) == 2
