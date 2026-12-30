"""Check public module names and class identity after reorganizing sources."""
import importlib
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
package = importlib.import_module(ROOT.name)


class SourceLayoutTests(unittest.TestCase):
    def test_each_module_has_one_public_name_and_resolves_before_root(self):
        seen = set()
        for source in sorted((ROOT / 'src').glob('*/*.py')):
            name = source.stem.casefold()
            self.assertNotIn(name, seen)
            seen.add(name)
            spec = importlib.util.find_spec(f'{package.__name__}.{source.stem}')
            self.assertEqual(Path(spec.origin).resolve(), source)
        self.assertIn('nodes', seen)
        self.assertEqual(Path(package.__path__[-1]).resolve(), ROOT)

    def test_registered_nodes_retain_package_module_and_identity(self):
        for node in package.NODE_CLASS_MAPPINGS.values():
            self.assertTrue(node.__module__.startswith(package.__name__ + '.'))
            self.assertNotIn('.src.', node.__module__)
            self.assertIs(getattr(importlib.import_module(node.__module__), node.__name__), node)
