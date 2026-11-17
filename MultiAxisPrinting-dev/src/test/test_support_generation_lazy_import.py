from __future__ import annotations

import builtins
import importlib.util
import pathlib
import sys
import unittest
from unittest import mock


SRC_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_ROOT))


def _load_support_generation_module_with_blocked_heavy_imports():
    module_path = SRC_ROOT / "algorithms" / "supportGeneration" / "supportGeneration.py"
    module_name = f"_support_generation_{abs(hash(module_path))}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    original_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "tetgen":
            raise AssertionError("supportGeneration should not import tetgen at module-import time")

        if name == "scipy" and fromlist and "spatial" in fromlist:
            raise AssertionError("supportGeneration should not import scipy.spatial at module-import time")

        return original_import(name, globals, locals, fromlist, level)

    assert spec is not None
    assert spec.loader is not None
    with mock.patch("builtins.__import__", side_effect=guarded_import):
        spec.loader.exec_module(module)
        return module


class SupportGenerationLazyImportTests(unittest.TestCase):
    def test_module_import_does_not_require_tetgen_or_scipy_spatial(self):
        module = _load_support_generation_module_with_blocked_heavy_imports()

        self.assertTrue(hasattr(module, "SupportGeneration"))

    def test_class_instantiation_still_does_not_resolve_heavy_dependencies(self):
        module = _load_support_generation_module_with_blocked_heavy_imports()

        algorithm = module.SupportGeneration()

        self.assertIsInstance(algorithm, module.SupportGeneration)


if __name__ == "__main__":
    unittest.main()
