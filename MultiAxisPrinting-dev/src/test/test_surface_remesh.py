from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'external_projected_pipeline/runtime'))
from surface_remesh import audit, prepare_layers
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.toolpathGeneration.projectedToolpaths import ProjectedToolpaths
from test_toolpath_job_defaults import Model


class SurfaceRemeshTests(TestCase):
    def setUp(self):
        self.v = np.array([[0., 0, 0], [1., 0, 0], [1., 1, 0], [0., 1, 0]])
        self.f = np.array([[0, 1, 2], [0, 2, 3]])

    def test_unchanged_surface_and_boundary_pass(self):
        result = audit(self.v, self.f, self.v, self.f, .02)
        self.assertEqual(result['topology'], dict(components=1, boundary_loops=1, euler_characteristic=1))
        self.assertLess(result['maximum_sampled_surface_deviation_mm'], 1e-12)

    def test_deviation_boundary_shift_and_normals_stop(self):
        with self.assertRaisesRegex(ValueError, 'surface deviation'):
            audit(self.v, self.f, self.v+np.array([0., 0, .1]), self.f, .02)
        # Two concentric coplanar rings have identical zero surface distance at
        # interior samples but their boundary displacement must still be checked.
        from surface_remesh import boundary_within
        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
        with self.assertRaisesRegex(ValueError, 'boundary'):
            boundary_within(np.array([[.5, .1, 0]]), self.v, edges, .02)
        with self.assertRaisesRegex(ValueError, 'reversed normals'):
            audit(self.v, self.f, self.v, self.f[:, [0, 2, 1]], .02)

    def test_lost_component_stops(self):
        v = np.vstack((self.v, self.v+[3., 0, 0]))
        f = np.vstack((self.f, self.f+4))
        with self.assertRaisesRegex(ValueError, 'topology counts'):
            audit(v, f, self.v, self.f, .02)

    def test_invalid_settings_do_not_create_output(self):
        with TemporaryDirectory() as folder:
            target = Path(folder)/'remeshed'
            with self.assertRaisesRegex(ValueError, 'Invalid'):
                prepare_layers([], target, dict(target_edge_mm=-1), None, 1)
            self.assertFalse(target.exists())

    def test_ui_optional_disabled_for_projected_and_persists(self):
        model = Model()
        widget = AlgorithmWidget(ProjectedToolpaths, model=model)
        self.addCleanup(widget.close)
        root = widget.param_root
        self.assertFalse(root.child('surface_remesh').value())
        self.assertEqual(root.child('remesh_target_edge').value(), .5)
        self.assertEqual(root.child('remesh_iterations').value(), 20)
        self.assertFalse(root.child('remesh_target_edge').opts['enabled'])
        root.child('surface_remesh').setValue(True)
        self.assertTrue(root.child('remesh_target_edge').opts['enabled'])
        widget.remember_settings()
        restored = AlgorithmWidget(ProjectedToolpaths, model=model)
        self.addCleanup(restored.close)
        self.assertTrue(restored.param_root.child('surface_remesh').value())
        root.child('planning_approach').setValue('Projected')
        self.assertFalse(root.child('surface_remesh').opts['enabled'])
        self.assertFalse(root.child('remesh_target_edge').opts['enabled'])
        restored._reset_defaults()
        self.assertFalse(restored.param_root.child('surface_remesh').value())
