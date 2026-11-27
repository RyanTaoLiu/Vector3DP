"""Clipping must not leave exported facets outside their scalar error budget."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import sys
import numpy as np
import pyvista as pv
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'CurvedSupportGenerator/runtime'))
from SupportGenerationCurved import layer_projection as module

class PostClipIsosurfaceTests(TestCase):
    def test_five_axis_uses_normal_accuracy_and_fixed_axis_keeps_height_chart_accuracy(self):
        from SupportGenerationCurved import saved_field_layers as layers
        class NearlyVerticalSurfaceField:
            def evaluate_scalars(self,p):
                p=np.asarray(p);return p[:,0]+.0001*p[:,1]
            def evaluate_scalars_and_gradients(self,p):
                return self.evaluate_scalars(p),np.tile([1.,.0001,0.],(len(p),1))
        surface=pv.PolyData(np.array([[.003,0.,0.],[.003,1.,0.],[.003,0.,1.]]),np.array([3,0,1,2]))
        def generated(*args,**kwargs):
            return dict(vertex_bad=0,centroid_bad=0,surface=surface.copy(),
                manifest=dict(layer=1,scalar=0.,file='unused'),timing={})
        for chart in (False,True):
            with self.subTest(fixed_axis=chart),TemporaryDirectory() as folder:
                out=Path(folder);(out/'layer_metadata').mkdir()
                state=dict(settings={},output=out,schedule=np.array([-1.,0.,1.]),shape=object(),active=object(),
                    bases=None,regions=[],roles=[],field=NearlyVerticalSurfaceField(),preserve_projected_chart=chart)
                surface.save(out/'projected.vtp')
                corrected=dict(layer=1,scalar=0.,file=str(out/'projected.vtp'),vertex_scalar_error_max=0.,interior_scalar_error_max=0.)
                with patch.object(layers,'_STATE',state),patch.object(layers.tg,'extract_one_layer',side_effect=generated), \
                     patch.object(module,'project_layer',return_value=corrected) as project:
                    result=layers.extract(1)
                if chart:
                    self.assertTrue(project.called)
                    self.assertAlmostEqual(project.call_args.kwargs['scalar_error_budget'],.02*.0001)
                    self.assertTrue(project.call_args.kwargs['preserve_projected_chart'])
                else:
                    project.assert_not_called()
                    self.assertLess(result['record']['vertex_scalar_error_max'],.005)

    def test_real_t_cell_boundary_projection_converges_without_relaxing_accuracy(self):
        from SupportGenerationCurved.field_grid import GridField
        with np.load(Path(__file__).parent/'data/t_five_axis_slow_projection.npz') as d:
            field=GridField(dict(origin=d['origin'],spacing=d['spacing'],shape=d['shape']),d['values'])
            points=d['points'];target=float(d['target'])
        result=module.project_points(field,points,target)
        np.testing.assert_allclose(field.evaluate_scalars(result),target,atol=1e-10,rtol=0)
        self.assertLess(np.linalg.norm(result-points,axis=1).max(),.75)

    def test_converged_points_are_not_requeried_for_one_slow_outlier(self):
        from SupportGenerationCurved.field_grid import GridField
        class CountingField(GridField):
            queries=0
            def evaluate_scalars_and_gradients(self,points):
                self.queries+=len(points)
                return super().evaluate_scalars_and_gradients(points)
        with np.load(Path(__file__).parent/'data/t_five_axis_slow_projection.npz') as d:
            field=CountingField(dict(origin=d['origin'],spacing=d['spacing'],shape=d['shape']),d['values'])
            points=np.vstack((np.repeat(d['roots'][:1],512,axis=0),d['points'][:1]));target=float(d['target'])
        result=module.project_points(field,points,target)
        np.testing.assert_allclose(field.evaluate_scalars(result),target,atol=1e-10,rtol=0)
        self.assertLess(field.queries,3*len(points))

    def test_t_five_axis_isosurface_finishes_within_original_refinement_budget(self):
        from SupportGenerationCurved.field_grid import GridField
        with np.load(Path(__file__).parent/'data/t_five_axis_iso_refinement.npz') as d:
            field=GridField(dict(origin=d['origin'],spacing=d['spacing'],shape=d['shape']),d['values'])
            points=d['points'];faces=d['faces'];target=float(d['scalar']);budget=float(d['budget']);schedule=d['schedule']
        class Interior:
            def evaluate(self,p):return np.full(len(p),-1.)
        surface=pv.PolyData(points,np.column_stack((np.full(len(faces),3),faces)).ravel())
        with TemporaryDirectory() as folder, patch('SupportGenerationCurved.planar_bases.settings_for',return_value=None):
            # This isolates the pre-clip isosurface loop that exhausted all 12
            # rounds in the real T5 run; no acceptance budget is increased.
            result=module.project_layer(dict(layer=1,scalar=target,file='unused'),Interior(),field,Path(folder),[],
                surface=surface,schedule=schedule,scalar_error_budget=budget,maximum_refinements=12)
        self.assertLessEqual(result['iso_refinement_passes'],12)
        self.assertLessEqual(result['vertex_scalar_error_max'],budget)
        self.assertLessEqual(result['interior_scalar_error_max'],budget)

    def test_grid_face_projection_uses_tangent_gradient_without_extrapolation(self):
        from SupportGenerationCurved.field_grid import GridField
        xyz=np.stack(np.meshgrid([0.,1.],[0.,1.],[0.,1.],indexing='ij'),axis=-1).reshape(-1,3)
        field=GridField(dict(origin=[0,0,0],spacing=1,shape=[2,2,2]),xyz[:,0]*xyz[:,1]+xyz[:,2])
        for point,target in [([0.,.5,.051],.05),([1.,.5,.049],.55)]:
            scalar,gradient=field.evaluate_scalars_and_gradients([point])
            old=np.array([point])-(scalar-target)[:,None]*gradient/np.sum(gradient*gradient,axis=1)[:,None]
            with self.assertRaisesRegex(ValueError,'outside grid'):field.evaluate_scalars(old)
            result=module.project_points(field,[point],target)
            self.assertTrue(((result>=0)&(result<=1)).all())
            np.testing.assert_allclose(field.evaluate_scalars(result),[target],atol=1e-10,rtol=0)
            self.assertEqual(result[0,0],point[0])

    def test_infeasible_grid_projection_still_fails_accuracy_check(self):
        from SupportGenerationCurved.field_grid import GridField
        xyz=np.stack(np.meshgrid([0.,1.],[0.,1.],[0.,1.],indexing='ij'),axis=-1).reshape(-1,3)
        field=GridField(dict(origin=[0,0,0],spacing=1,shape=[2,2,2]),xyz.sum(axis=1))
        with self.assertRaisesRegex(ValueError,'cannot meet its scalar accuracy'):
            module.project_points(field,[[0.,0.,0.]],-.01)

    def test_nonfinite_projection_cannot_pass_accuracy_check(self):
        class InvalidField:
            def evaluate_scalars_and_gradients(self,points):
                return np.full(len(points),np.nan),np.ones((len(points),3))
            def evaluate_scalars(self,points):return np.full(len(points),np.nan)
        with self.assertRaisesRegex(ValueError,'cannot meet its scalar accuracy'):
            module.project_points(InvalidField(),[[0.,0.,0.]],0.)

    def test_post_clip_chord_error_is_refined_with_original_tolerance(self):
        class Field:
            def evaluate_scalars(self,p):
                p=np.asarray(p);return p[:,1]+.5*p[:,0]*p[:,2]
            def evaluate_scalars_and_gradients(self,p):
                p=np.asarray(p);return self.evaluate_scalars(p),np.c_[.5*p[:,2],np.ones(len(p)),.5*p[:,0]]
        class Shape:
            def evaluate(self,p):return np.full(len(p),-1.)
        def triangle(size):return pv.PolyData(np.array([[0.,1,0],[size,1,0],[0,1,size]]),np.array([3,0,1,2]))
        with TemporaryDirectory() as folder:
            clipped=triangle(.03)
            with patch('SupportGenerationCurved.planar_bases.settings_for',return_value=None), \
                 patch.object(module.tg,'clip_layer',return_value=clipped), \
                 patch.object(module.tg,'refine_clipped_layer',side_effect=lambda mesh,*args:(mesh,0)):
                result=module.project_layer(dict(layer=1,scalar=1.,file='unused'),Shape(),Field(),Path(folder),[],
                    surface=triangle(.01),schedule=np.array([0.,1.,2.]),scalar_error_budget=.0001,maximum_refinements=6)
            self.assertGreater(result['iso_post_clip_refinement_passes'],0)
            self.assertEqual(result['iso_scalar_error_budget'],.0001)
            self.assertLessEqual(result['vertex_scalar_error_max'],.0001)
            self.assertLessEqual(result['interior_scalar_error_max'],.0001)
            saved=pv.read(result['file']);self.assertGreater(saved.n_cells,clipped.n_cells)
