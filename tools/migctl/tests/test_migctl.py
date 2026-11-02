import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('migctl', ROOT / 'migctl.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Views(unittest.TestCase):
    def setUp(self):
        self.resources = m.load(ROOT / 'examples/demo.json')
        self.plan = m.plans(self.resources)[0]

    def test_evidence_and_wall_clock(self):
        self.assertEqual(m.detail(self.plan)[2:5], ['3→2', 'unknown', '14.2s'])
        output = m.explain(self.plan)
        self.assertIn('Target GPU reduction: +1', output)
        self.assertIn('a2 return_gpu: completed; depends on a1', output)
        self.assertIn('Before layout: unknown', output)

    def test_missing_and_failed(self):
        self.plan['status'] = {'phase': 'Failed', 'message': 'device unavailable'}
        self.plan['spec']['summary'] = {}
        self.assertEqual(m.detail(self.plan)[2:6], ['unknown→unknown', 'unknown', 'unknown', 'Failed'])
        self.assertIn('a1 apply_layout: unknown', m.explain(self.plan))
        self.assertIn('device unavailable', m.explain(self.plan))

    def test_registry_fallback_does_not_invent_health(self):
        reg = self.resources[0]
        reg['status']['bindings'] = reg['status'].pop('currentAllocation')['gpus']
        output = m.status_view([reg])
        self.assertIn('4g+2g+1g', output)
        self.assertIn('demo-model x1', output)
        self.assertIn('committed capacity: unknown', output)

    def test_invalid_input_and_missing_plan(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'bad.json'
            path.write_text('[]')
            with self.assertRaises(ValueError):
                m.load(path)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(m.main(['--file', str(ROOT / 'examples/demo.json'), 'explain', 'absent']), 2)

    def test_yaml_multidoc(self):
        try:
            import yaml
        except ImportError:
            self.skipTest('optional PyYAML unavailable')
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'snapshot.yaml'
            path.write_text(yaml.safe_dump_all(self.resources))
            self.assertEqual(m.load(path), self.resources)

    def test_history_order(self):
        older = dict(self.plan, metadata={'name': 'older', 'creationTimestamp': '2025-01-01T00:00:00Z'})
        self.assertEqual(m.plans([older, self.plan])[0]['metadata']['name'], 'demo-plan-12')

    def test_nonterminal_has_no_completed_duration(self):
        self.plan['status'] = {'phase': 'Executing'}
        self.assertEqual(m.detail(self.plan)[4:], ['unknown', 'Executing'])

    def test_yaml_parse_error_is_readable(self):
        try:
            import yaml
        except ImportError:
            self.skipTest('optional PyYAML unavailable')
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'bad.yaml'
            path.write_text('items: [')
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(m.main(['--file', str(path), 'history']), 2)
            self.assertIn('invalid JSON/YAML', err.getvalue())


if __name__ == '__main__':
    unittest.main()
