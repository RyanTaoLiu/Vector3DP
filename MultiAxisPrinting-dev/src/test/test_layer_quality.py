"""Real trilinear contour failure and bounded generation/preflight policies."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import sys,json
import numpy as np
import pyvista as pv
APP=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(APP/'CurvedSupportGenerator/runtime'),str(APP/'external_projected_pipeline/runtime')]
from SupportGenerationCurved.field_grid import GridField
from SupportGenerationCurved import layer_quality as quality,saved_field_layers as layers
from field_orientation import orient_from_gradients,save_gradients

class LayerQualityTests(TestCase):
    def field(self):
        shape=(3,4,3);x,y,z=np.indices(shape,dtype=float)
        return GridField(dict(origin=np.zeros(3),spacing=1.,shape=shape),.7*y+.03*x*z+.1*x*y*z)

    def test_refinement_is_the_same_trilinear_field_and_preserves_original_nodes(self):
        field=self.field();original=field.values.copy();grid=quality.refined_field_grid(field,4)
        sampled=np.asarray(grid['scalar']).reshape(grid.dimensions,order='F')
        np.testing.assert_array_equal(sampled[::4,::4,::4].ravel(),original)
        points=grid.points;expected=field.evaluate_scalars(points)
        np.testing.assert_allclose(grid['scalar'],expected,atol=1e-14,rtol=0)
        np.testing.assert_array_equal(field.values,original);self.assertFalse(field.values.flags.writeable)

    def test_refinement_budget_and_invalid_factors_fail_before_grid_allocation(self):
        with patch('pyvista.ImageData',side_effect=AssertionError('Must not allocate')):
            for factor in (0,True,1.5):
                with self.assertRaisesRegex(ValueError,'positive integer'):quality.refined_field_grid(self.field(),factor)
            with self.assertRaisesRegex(ValueError,'point budget'):quality.refined_field_grid(self.field(),4,maximum_points=2)

    def test_real_t_normal_failure_is_fixed_by_resampling_without_editing_the_field(self):
        with np.load(Path(__file__).parent/'data/t_five_axis_contour_normals.npz') as d:
            field=GridField({k:d[k] for k in ('origin','spacing','shape')},d['values']);target=float(d['target'])
        original=field.values.copy();coarse=field.volume().contour([target],scalars='scalar').triangulate()
        bad=quality.field_normal_consistency(coarse.points,coarse.regular_faces,field)
        self.assertFalse(bad['valid']);self.assertEqual(bad['inconsistent_shared_edges'],3)
        for factor in (2,4):
            fine=quality.refined_field_grid(field,factor).contour([target],scalars='scalar').triangulate()
            checked=quality.field_normal_consistency(fine.points,fine.regular_faces,field)
            self.assertTrue(checked['valid']);self.assertGreater(checked['minimum_absolute_alignment'],.8)
            _,g=field.evaluate_scalars_and_gradients(fine.points[fine.regular_faces].mean(axis=1))
            # Independent existing planner contract, rather than only the new diagnostic.
            _,_,orientation=orient_from_gradients(fine.points,fine.regular_faces,g)
            self.assertGreater(orientation['minimum_absolute_gradient_alignment'],.8)
        np.testing.assert_array_equal(field.values,original)

    def test_sliver_diagnostics_do_not_move_or_discard_material(self):
        v=np.array([[0.,0.,0.],[1.,0.,0.],[.5,1e-10,0.]])
        f=np.array([[0,1,2]]);before=v.copy();report=quality.mesh_quality(v,f)
        self.assertTrue(report['ill_conditioned']);self.assertEqual(report['faces_below_1_degree'],1)
        self.assertEqual(report['triangles'],1);np.testing.assert_array_equal(v,before)
        with self.assertRaisesRegex(ValueError,'nonfinite'):quality.mesh_quality(v*np.nan,f)

    def state(self,folder):
        field=self.field()
        return dict(field=field,active=field.volume(),shape=object(),output=Path(folder),settings={},bases=None,regions=[],roles=[],preserve_projected_chart=False)

    def generated(self,surface):
        return dict(vertex_bad=0,centroid_bad=0,geometry_bad_faces=0,surface=surface,manifest={},timing={})

    def test_valid_mesh_keeps_original_source_without_retry(self):
        surface=pv.Plane(center=(1,1,1),direction=(0,1,0)).triangulate()
        with TemporaryDirectory() as folder,patch.object(layers.tg,'extract_one_layer',return_value=self.generated(surface)) as generate,patch('SupportGenerationCurved.layer_quality.refined_field_grid',side_effect=AssertionError('No retry needed')):
            _,report=layers._generated_layer(self.state(folder),0,1.,False)
            self.assertEqual(report['factor'],1);self.assertEqual(generate.call_count,1)

    def test_failed_normals_retry_is_bounded_and_never_force_faces(self):
        surface=pv.Plane(center=(1,1,1),direction=(0,1,0),i_resolution=1,j_resolution=1).triangulate()
        f=surface.regular_faces.copy();f[0]=f[0,::-1]
        # Geometry winding can be repaired by gradient signs. Instead use a
        # genuine trilinear normal conflict from the captured real T field.
        with np.load(Path(__file__).parent/'data/t_five_axis_contour_normals.npz') as d:
            field=GridField({k:d[k] for k in ('origin','spacing','shape')},d['values']);target=float(d['target'])
        bad=field.volume().contour([target],scalars='scalar').triangulate();before=bad.faces.copy()
        with TemporaryDirectory() as folder,patch.object(layers.tg,'extract_one_layer',side_effect=lambda *a,**kw:self.generated(bad.copy())) as generate:
            state=self.state(folder);state['field']=field;state['active']=field.volume()
            with self.assertRaisesRegex(ValueError,'bounded contour refinements'):layers._generated_layer(state,0,target,False)
            self.assertEqual(generate.call_count,3)
        np.testing.assert_array_equal(bad.faces,before)

    def test_retry_accepts_only_a_geometry_valid_consistent_surface(self):
        with np.load(Path(__file__).parent/'data/t_five_axis_contour_normals.npz') as d:
            field=GridField({k:d[k] for k in ('origin','spacing','shape')},d['values']);target=float(d['target'])
        def generate(shape,active,*args,**kwargs):return self.generated(active.contour([target],scalars='scalar').triangulate())
        with TemporaryDirectory() as folder,patch.object(layers.tg,'extract_one_layer',side_effect=generate) as call:
            state=self.state(folder);state.update(field=field,active=field.volume())
            generated,report=layers._generated_layer(state,0,target,False)
            self.assertEqual(report['factor'],2);self.assertEqual(call.call_count,2)
            self.assertTrue(report['attempts'][-1]['field_normal_consistency']['valid'])
        invalid=self.generated(pv.Plane().triangulate());invalid['geometry_bad_faces']=1
        with TemporaryDirectory() as folder,patch.object(layers.tg,'extract_one_layer',return_value=invalid) as call:
            with self.assertRaisesRegex(ValueError,'geometry validation'):layers._generated_layer(self.state(folder),0,1.,False)
            self.assertEqual(call.call_count,1)

    def test_shared_edge_conflicts_are_not_holes_or_normalized_away(self):
        field=GridField(dict(origin=np.zeros(3),spacing=1.,shape=(2,2,2)),np.indices((2,2,2))[1])
        v=np.array([[0.,.5,0.],[1.,.5,0.],[0.,.5,1.],[1.,.5,1.]])
        f=np.array([[0,2,1],[1,2,3]])
        self.assertTrue(quality.field_normal_consistency(v,f,field)['valid'])
        report=quality.field_normal_consistency(v,np.vstack((f,f[:1])),field)
        self.assertFalse(report['valid']);self.assertGreater(report['nonmanifold_edges'],0)

    def test_preparation_rejects_inconsistent_normals_with_mesh_name_before_planning(self):
        from test_paired_surface_toolpaths import fixture
        from surface_field_support import prepare_inputs
        with TemporaryDirectory() as folder:
            base=Path(folder);source=fixture(base/'source');mesh=source/'support_layers/0_0.obj'
            surface=pv.read(mesh);g=np.tile([0.,1.,0.],(surface.n_cells,1));g[0]*=-1
            save_gradients(mesh,g,'deliberately inconsistent fixture')
            config=dict(compatible_inputs=dict(export_root=str(source)),support_paths=dict(hole_repair=dict(enabled=False)))
            with self.assertRaisesRegex(ValueError,r'0_0.obj: saved-field normal preflight failed'):
                prepare_inputs(config,base,base/'combined','field_gradient')
            report=json.loads((base/'combined/field_normal_preflight.json').read_text())
            self.assertEqual(report['status'],'failed');self.assertEqual(report['failed_mesh'],'0_0.obj')
