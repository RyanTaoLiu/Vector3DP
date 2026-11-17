import json
from pathlib import Path
import sys
import tempfile
import unittest
import time
import os

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.projectedPipeline import export_layers, load_toolpaths, run_cli, transform_vectors
from algorithms.toolpathGeneration.projectedToolpaths import ProjectedToolpaths, RunProjectedConfig
from algorithms.algorithmThreadWrapper import AlgorithmThreadWrapper


class ProjectedPipelineTests(unittest.TestCase):
    def test_bad_build_axis_fails_before_numerical_worker(self):
        vertical = pv.Plane(direction=(1, 0, 0), i_resolution=1, j_resolution=1).triangulate()
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "no area when projected"):
                export_layers(pv.MultiBlock({"0_0": vertical}), Path(folder) / "inputs")

    def test_nonfinite_parameters_are_rejected(self):
        for field in ("spacing", "resample_spacing", "custom_angle", "max_height", "platform_value"):
            for value in (float("nan"), float("inf")):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    ProjectedToolpaths.Parameters(**{field: value})

    @unittest.skipUnless(sys.platform == "win32", "Windows subprocess-tree cancellation regression")
    def test_cancellation_stops_child_tree_even_after_stdout_closes(self):
        import ctypes
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            marker = root / "pids.json"
            (root / "pipeline_cli.py").write_text(
                "import subprocess, sys, time, json, os\nfrom pathlib import Path\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'], "
                "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
                "Path(sys.argv[1]).write_text(json.dumps([os.getpid(), child.pid]))\n"
                "os.close(1)\nos.close(2)\ntime.sleep(300)\n")
            class WaitingPipeline(RunProjectedConfig):
                def run(self, params, **kwargs):
                    return run_cli(root, sys.executable, str(marker))
            worker = AlgorithmThreadWrapper(WaitingPipeline, WaitingPipeline.Parameters())
            worker.start()
            try:
                deadline = time.monotonic() + 15
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(.05)
                self.assertTrue(marker.exists(), worker.error_traceback)
                pids = json.loads(marker.read_text())
                worker.requestInterruption()
                self.assertTrue(worker.wait(5000), "Cancellation did not finish")
                self.assertIn("cancelled", worker.error_traceback)
                kernel = ctypes.windll.kernel32
                kernel.OpenProcess.restype = ctypes.c_void_p
                kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
                kernel.CloseHandle.argtypes = [ctypes.c_void_p]
                for pid in pids:
                    handle = kernel.OpenProcess(0x100000, False, pid)
                    if handle:
                        try:
                            self.assertEqual(kernel.WaitForSingleObject(handle, 1000), 0, f"Process {pid} survived cancellation")
                        finally:
                            kernel.CloseHandle(handle)
            finally:
                worker.requestInterruption()
                worker.wait(5000)

    def test_rotation_is_proper_and_round_trips(self):
        basis = np.eye(3)
        converted = transform_vectors(basis, "z")
        self.assertAlmostEqual(np.linalg.det(converted), 1)
        np.testing.assert_allclose(converted[2], [0, 1, 0])
        np.testing.assert_allclose(transform_vectors(converted, "z", inverse=True), basis)

    def test_export_preserves_main_indices_and_original_geometry(self):
        layer = pv.Plane(center=(0, 0, 0.2), i_resolution=1, j_resolution=1).triangulate()
        original = layer.points.copy()
        block = pv.MultiBlock({"3_C3_M_0": layer, "9_C9_M_0": layer.copy()})
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "inputs"
            mapping = export_layers(block, target)
            self.assertEqual(set(mapping), {"3_0", "9_0"})
            converted = pv.read(target / "3_0.obj")
            np.testing.assert_allclose(converted.points[:, 1], 0.2)
        np.testing.assert_array_equal(layer.points, original)

    def test_export_rejects_ambiguous_or_support_collections(self):
        layer = pv.Plane(i_resolution=1, j_resolution=1).triangulate()
        for name in ["support_C1_M_0", "1_C1_M_2", "Block-00"]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(ValueError):
                    export_layers(pv.MultiBlock({name: layer}), Path(folder) / "inputs")

    def test_export_skips_empty_endpoint_slices_without_renumbering(self):
        surface = pv.Plane(i_resolution=1, j_resolution=1).triangulate()
        layers = pv.MultiBlock({"158_C158_M_0": surface, "159_C159_M_0": pv.PolyData(),
                               "160_C160_M_0": None, "161_C161_M_0": pv.Line(),
                               "162_C162_M_0": surface.copy()})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mapping = export_layers(layers, root / "inputs")
            self.assertEqual(set(mapping), {"158_0", "162_0"})
            report = json.loads((root / "layer_mapping.json").read_text())
            self.assertEqual([row["name"] for row in report["skipped_layers"]],
                             ["159_C159_M_0", "160_C160_M_0", "161_C161_M_0"])
            self.assertEqual(len(list((root / "inputs").glob("*.obj"))), 2)

    def test_export_accepts_surface_grid_but_rejects_volume_grid(self):
        surface = pv.Plane(i_resolution=1, j_resolution=1).triangulate().cast_to_unstructured_grid()
        with tempfile.TemporaryDirectory() as folder:
            mapping = export_layers(pv.MultiBlock({"0_0": surface}), Path(folder) / "inputs")
            self.assertEqual(set(mapping), {"0_0"})
        volume = pv.UnstructuredGrid([4, 0, 1, 2, 3], [pv.CellType.TETRA],
                                     [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "non-surface cells"):
                export_layers(pv.MultiBlock({"0_0": volume}), Path(folder) / "inputs")

    def test_export_rejects_collection_with_no_printable_surfaces(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "No printable layer surfaces"):
                export_layers(pv.MultiBlock({"0_0": pv.PolyData(), "1_0": pv.Line()}), Path(folder) / "inputs")

    def test_load_uses_metadata_and_excludes_explicit_travel(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = np.array([[0, .2, 0, 0, 1, 0, .2], [1, .2, 0, 0, 1, 0, .2],
                             [8, .2, 0, 0, 1, 0, .2], [9, .2, 0, 0, 1, 0, .2]])
            np.savetxt(root / "points.txt", rows)
            np.savetxt(root / "breaks.txt", [2], fmt="%d")
            np.savetxt(root / "widths.txt", [.5] * 4)
            meta = {"layers": [{"layer_main": 3, "layer_sub": 0, "output_path_file": "points.txt",
                                "path_break_file": "breaks.txt", "width_profile_file": "widths.txt"}]}
            (root / "batch_3axis.meta.json").write_text(json.dumps(meta))
            mesh = load_toolpaths(root)[0]
            np.testing.assert_array_equal(mesh.lines, [2, 0, 1, 2, 2, 3])
            np.testing.assert_allclose(mesh.points[:, 2], .2)
            np.testing.assert_allclose(mesh.point_data["Normals"], [[0, 0, 1]] * 4)
            np.testing.assert_allclose(mesh.point_data["width"], .5)
            self.assertEqual(mesh.n_verts, 0)
            np.savetxt(root / "breaks.txt", [99], fmt="%d")
            with self.assertRaises(ValueError):
                load_toolpaths(root)

    def test_pipeline_failure_is_reported_by_worker(self):
        class BrokenPipeline(RunProjectedConfig):
            def run(self, params, **kwargs):
                raise RuntimeError("numerical worker failed")
        worker = AlgorithmThreadWrapper(BrokenPipeline, BrokenPipeline.Parameters())
        failures, results = [], []
        worker.failed.connect(failures.append)
        worker.finished.connect(results.append)
        worker.run()
        self.assertIn("numerical worker failed", failures[0])
        self.assertEqual(results, [])
        self.assertIsNotNone(worker.endTime)


if __name__ == "__main__":
    unittest.main()
