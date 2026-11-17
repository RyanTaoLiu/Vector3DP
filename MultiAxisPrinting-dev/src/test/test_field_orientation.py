from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import sys
import numpy as np
import pyvista as pv
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'external_projected_pipeline/runtime'))
from field_orientation import load_gradients, orient_from_gradients
from surface_field_pipeline import orient_mesh
from mesh_distance_workflow import load_obj_mesh
from utils.projectedPipeline import export_layers
from algorithms.toolpathGeneration.projectedToolpaths import ProjectedToolpaths
from algorithms.algorithmWidget import AlgorithmWidget
from test_toolpath_job_defaults import Model


class FieldOrientationTests(TestCase):
    def fixture(self):
        mesh = pv.Plane(i_resolution=2, j_resolution=2).triangulate()
        mesh.cell_data['field_gradient'] = np.tile([0., 0., -2.], (mesh.n_cells, 1))
        return mesh

    def test_export_rotates_gradients_and_field_orients_without_adjacent_query(self):
        source = self.fixture()
        original_faces = source.faces.copy()
        with TemporaryDirectory() as folder:
            export_layers(pv.MultiBlock({'0_0':source}), Path(folder)/'input', require_projection=False)
            mesh_path = Path(folder)/'input/0_0.obj'
            v, f = load_obj_mesh(str(mesh_path))
            gradients, _ = load_gradients(mesh_path, len(f))
            np.testing.assert_allclose(gradients, np.tile([0., -2., 0.], (len(f), 1)))
            with patch('surface_field_pipeline.igl.AABB', side_effect=AssertionError('Must not query another layer')):
                _, oriented, report = orient_mesh(v, f, 'field_gradient', reference='nonexistent.obj', field_gradients=gradients)
            cross = np.cross(v[oriented[:,1]]-v[oriented[:,0]], v[oriented[:,2]]-v[oriented[:,0]])
            self.assertTrue(np.all(np.einsum('ij,ij->i', cross, gradients)>0))
            self.assertEqual(report['flipped_faces'], len(f))
        np.testing.assert_array_equal(source.faces, original_faces)

    def test_missing_gradients_require_explicit_winding(self):
        mesh = self.fixture();v=mesh.points;f=mesh.faces.reshape(-1,4)[:,1:]
        with self.assertRaisesRegex(ValueError, 'gradients are required'):
            orient_mesh(v, f, 'field_gradient')
        _, unchanged, _ = orient_mesh(v, f, 'mesh_winding')
        np.testing.assert_array_equal(unchanged, f)

    def test_sidecar_cannot_be_used_after_geometry_changes(self):
        with TemporaryDirectory() as folder:
            export_layers(pv.MultiBlock({'0_0':self.fixture()}), Path(folder)/'input')
            path = Path(folder)/'input/0_0.obj'
            path.write_text(path.read_text()+'\n# changed\n')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                load_gradients(path, 8)

    def test_zero_tangent_and_incoherent_gradients_stop(self):
        mesh=self.fixture();v=mesh.points;f=mesh.faces.reshape(-1,4)[:,1:]
        for vector in ([0.,0.,0.], [1.,0.,0.], [float('nan'),0.,1.]):
            with self.assertRaises(ValueError):
                orient_from_gradients(v,f,np.tile(vector,(len(f),1)))
        g=np.tile([0.,0.,1.],(len(f),1));g[0]*=-1
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            orient_from_gradients(v,f,g)

    def test_no_sidecar_overhead_for_fixed_axis_export(self):
        with TemporaryDirectory() as folder:
            target=Path(folder)/'input'
            export_layers(pv.MultiBlock({'0_0':self.fixture()}), target, preserve_field_gradients=False)
            self.assertFalse(list(target.glob('*.npz')))

    def test_saved_automatic_choice_migrates_but_explicit_winding_is_kept(self):
        self.assertEqual(ProjectedToolpaths.Parameters(normal_orientation='Layer order (auto)').normal_orientation, 'Field gradient (auto)')
        self.assertEqual(ProjectedToolpaths.Parameters(normal_orientation='Reverse winding').normal_orientation, 'Reverse winding')
        model=Model()
        model.algorithm_settings[ProjectedToolpaths.name()]=dict(parameters=dict(normal_orientation='Layer order (auto)'))
        widget=AlgorithmWidget(ProjectedToolpaths,model=model)
        self.addCleanup(widget.close)
        self.assertEqual(widget.param_root.child('normal_orientation').value(),'Field gradient (auto)')
