"""Projection must not fold a valid implicit height chart at green triangles."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
import sys
import numpy as np
import pyvista as pv

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'CurvedSupportGenerator/runtime'),str(ROOT/'external_projected_pipeline/runtime')]
from SupportGenerationCurved import layer_projection as module
from SupportGenerationCurved.field_grid import GridField
from batch_generate_projected_hybrid_paths import ProjectedSurfaceLifter
from projection_mesh_repair import conflicts


def fixture():
    # Cropped values are the original saved field, with one grid-cell halo.
    with np.load(Path(__file__).parent/'data/t_projection_chart_fold.npz') as d:
        field=GridField({k:d[k] for k in ('origin','spacing','shape')},d['values'])
        surface=pv.PolyData(d['points'],np.c_[np.full(len(d['faces']),3),d['faces']].ravel(),deep=True)
        return field,surface,float(d['scalar'])


class ProjectionChartTopologyTests(TestCase):
    def test_real_t_failure_is_a_projection_fold_not_bad_scalar_accuracy(self):
        field,surface,target=fixture();points=module.project_points(field,surface.points,target)
        before=conflicts(ProjectedSurfaceLifter.build(surface.points,surface.regular_faces),1e-5)
        after=conflicts(ProjectedSurfaceLifter.build(points,surface.regular_faces),1e-5)
        self.assertEqual(len(before[0]),0)
        self.assertAlmostEqual(after[1],.0021334857623109826,places=10)
        self.assertLess(float(abs(field.evaluate_scalars(points)-target).max()),1e-7)
        self.assertEqual(int(module.projection_chart_folds(field,surface.points,points,surface.regular_faces).sum()),1)
        a=surface.points[surface.regular_faces];b=points[surface.regular_faces]
        na=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);nb=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0])
        self.assertTrue((np.einsum('ij,ij->i',na,nb)>0).all(),
                        'A 3D normal-dot guard misses this real projected fold.')

    def test_refines_unmoved_neighbours_and_passes_strict_projection_without_field_repair(self):
        field,surface,target=fixture()
        result,refinements,movement=module.project_surface(field,surface,target,6)
        self.assertEqual(refinements,2)
        self.assertEqual(len(conflicts(ProjectedSurfaceLifter.build(result.points,result.regular_faces),1e-5)[0]),0)
        self.assertLess(float(abs(field.evaluate_scalars(result.points)-target).max()),1e-7)
        self.assertLess(movement,.02)

    def test_exhausted_budget_rejects_fold_instead_of_exporting_it(self):
        field,surface,target=fixture()
        with self.assertRaisesRegex(ValueError,'would fold'):
            module.project_surface(field,surface,target,0)

    def test_negative_monotone_chart_is_protected_too(self):
        field,surface,target=fixture()
        field=GridField(dict(origin=field.origin,spacing=field.spacing,shape=field.shape),-field.values)
        result,refinements,_=module.project_surface(field,surface,-target,6)
        self.assertGreater(refinements,0)
        self.assertEqual(len(conflicts(ProjectedSurfaceLifter.build(result.points,result.regular_faces),1e-5)[0]),0)

    def test_genuine_nonmonotone_five_axis_region_is_not_classified_as_a_height_chart(self):
        field=GridField(dict(origin=[0,0,0],spacing=1.,shape=[2,3,2]),
                        np.broadcast_to(np.array([0.,1.,0.])[None,:,None],(2,3,2)))
        before=np.array([[0,.2,0],[1,.2,0],[0,.2,1]])
        after=np.array([[0,1.2,0],[0,1.2,1],[1,1.2,0]])
        self.assertFalse(module.projection_chart_folds(field,before,after,np.array([[0,1,2]])).any())

    def test_worker_selects_chart_policy_from_saved_motion_provenance(self):
        import json
        from SupportGenerationCurved import saved_field_layers as layers
        for metadata,expected in [(dict(collision_mode='fixed_axis',model_generator_axes=3),True),
                                  (dict(collision_mode='field_gradient',model_generator_axes=5),False),
                                  (dict(model_generator_axes=3),True),({},False)]:
            with self.subTest(metadata=metadata),TemporaryDirectory() as folder:
                folder=Path(folder);(folder/'support_field.json').write_text(json.dumps(metadata))
                actual_read=layers.read
                def read(path):
                    return actual_read(path) if Path(path).name=='support_field.json' else {}
                with patch.object(layers,'_STATE',None), \
                     patch.object(layers,'geometry',return_value=(object(),{},0,None,'test')), \
                     patch.object(layers.GridField,'load',return_value=object()), \
                     patch.object(layers.pv,'read',return_value=object()), \
                     patch.object(layers.np,'loadtxt',return_value=np.array([0.,1.])), \
                     patch.object(layers,'read',side_effect=read), \
                     patch('SupportGenerationCurved.planar_bases.settings_for',return_value=None):
                    layers.initialize_worker(dict(input=dict(support_field_source=str(folder)),settings={}),folder)
                    self.assertIs(layers._STATE['preserve_projected_chart'],expected)

    def test_full_layer_correction_keeps_accuracy_and_strict_single_sheet_checks(self):
        field,surface,target=fixture()
        class Interior:
            def evaluate(self,points):return np.full(len(points),-1.)
        with TemporaryDirectory() as folder,patch('SupportGenerationCurved.planar_bases.settings_for',return_value=None):
            result=module.project_layer(dict(layer=1,scalar=target,file='unused'),Interior(),field,Path(folder),[],
                surface=surface,schedule=np.array([target-.1,target,target+.1]),scalar_error_budget=8.251003458630727e-5,
                maximum_refinements=12,preserve_projected_chart=True)
            final=pv.read(result['file'])
        self.assertGreaterEqual(result['iso_projection_fold_refinements'],2)
        self.assertLessEqual(result['vertex_scalar_error_max'],result['iso_scalar_error_budget'])
        self.assertLessEqual(result['interior_scalar_error_max'],result['iso_scalar_error_budget'])
        self.assertEqual(len(conflicts(ProjectedSurfaceLifter.build(final.points,final.regular_faces),1e-5)[0]),0)
