"""Bounded residuals retain whole faces, never hide distant/missing geometry."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import contextlib,io,json,sys
import numpy as np
import pyvista as pv
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'CurvedSupportGenerator/runtime'))
from SupportGenerationCurved.trim_tolerance import classify_faces,configured
from SupportGenerationCurved import tree_geometry as tg

def small_face():
    y=np.sqrt(.75**2-.01**2)
    return pv.PolyData(np.array([[-.01,y,0],[.01,y,0],[0,.76,0]]),np.array([3,0,1,2]))

class Circular:
    def __init__(self,tolerance=0.,scale=1.):self.trim_boundary_tolerance_mm=tolerance;self.scale=scale
    def evaluate(self,p):return self.scale*(.75-np.linalg.norm(np.asarray(p)[:,:2],axis=1))

class TrimToleranceTests(TestCase):
    def test_strict_mode_still_identifies_the_curved_boundary_excursion(self):
        bad,accepted,report=classify_faces(small_face(),Circular(),include_vertices=True)
        self.assertTrue(bad[0]);self.assertFalse(accepted[0]);self.assertEqual(report['accepted_faces'],0)

    def test_whole_face_with_inside_witness_is_retained_and_distance_bounded(self):
        surface=small_face();g=Circular(.025)
        bad,accepted,report=classify_faces(surface,g,include_vertices=True)
        self.assertFalse(bad[0]);self.assertTrue(accepted[0]);self.assertLessEqual(report['maximum_deviation_bound_mm'],.025)
        # Dense independent samples; distance outside this simple analytic
        # allowed solid is known exactly and is below the recorded bound.
        w=np.random.default_rng(17).dirichlet([1,1,1],2000)
        violation=np.maximum(g.evaluate(w@surface.points),0)
        self.assertLessEqual(float(violation.max()),report['maximum_deviation_bound_mm'])
        result,removed=tg.refine_clipped_layer(surface,g,'adaptive')
        self.assertEqual(removed,0);np.testing.assert_array_equal(result.points,surface.points)
        np.testing.assert_array_equal(result.faces,surface.faces)

    def test_field_residual_is_not_mistaken_for_physical_distance(self):
        g=Circular(.025,scale=1e6)
        bad,accepted,report=classify_faces(small_face(),g,include_vertices=True)
        self.assertTrue(accepted[0]);self.assertFalse(bad[0])
        self.assertGreater(report['maximum_sampled_field_residual'],.025)
        self.assertLessEqual(report['maximum_deviation_bound_mm'],.025)

    def test_small_residual_without_an_inside_witness_is_rejected(self):
        class Outside:
            trim_boundary_tolerance_mm=.025
            def evaluate(self,p):return np.full(len(p),.001)
        bad,accepted,_=classify_faces(small_face(),Outside(),include_vertices=True)
        self.assertTrue(bad[0]);self.assertFalse(accepted[0])

    def test_large_face_crossing_a_gap_is_not_accepted(self):
        surface=pv.PolyData(np.array([[-.7,.4,0],[.7,.4,0],[0,1.2,0]]),np.array([3,0,1,2]))
        bad,accepted,_=classify_faces(surface,Circular(.025),include_vertices=True)
        self.assertTrue(bad[0]);self.assertFalse(accepted[0])

    def test_nan_is_not_accepted_as_a_small_excursion(self):
        class Invalid:
            trim_boundary_tolerance_mm=.025
            def evaluate(self,p):return np.full(len(p),np.nan)
        bad,accepted,_=classify_faces(small_face(),Invalid(),include_vertices=True)
        self.assertTrue(bad[0]);self.assertFalse(accepted[0])

    def test_interface_default_and_explicit_strict_override(self):
        from algorithms.curvedSupport.curvedSupport import GenerateCurvedSupportLayers
        self.assertEqual(GenerateCurvedSupportLayers.Parameters().trim_boundary_tolerance_mm,.025)
        self.assertEqual(GenerateCurvedSupportLayers.Parameters(trim_boundary_tolerance_mm=0).trim_boundary_tolerance_mm,0)
        for value in (-.01,float('inf'),float('nan'),True):
            with self.subTest(value=value),self.assertRaises(ValueError):configured(value)

    def test_legacy_cli_accepts_explicit_budget_and_retains_strict_default(self):
        from SupportGenerationCurved.generate import parse_args
        strict=parse_args(['--output','unused','--field-mode','analytic_y'])
        course=parse_args(['--output','unused','--field-mode','analytic_y','--trim-boundary-tolerance-mm','.025'])
        self.assertEqual(strict.trim_boundary_tolerance_mm,0.)
        self.assertEqual(course.trim_boundary_tolerance_mm,.025)

    def test_advanced_field_correction_preserves_scalar_and_chart_guards(self):
        from test_projection_chart_topology import fixture
        from SupportGenerationCurved.layer_projection import project_layer
        field,surface,target=fixture()
        class Interior:
            trim_boundary_tolerance_mm=.025
            def evaluate(self,p):return np.full(len(p),-1.)
        with TemporaryDirectory() as tmp,patch('SupportGenerationCurved.planar_bases.settings_for',return_value=None):
            result=project_layer(dict(layer=1,scalar=target,file='unused'),Interior(),field,Path(tmp),[],
                surface=surface,schedule=np.array([target-.1,target,target+.1]),
                scalar_error_budget=8.251003458630727e-5,maximum_refinements=12,preserve_projected_chart=True)
            self.assertLessEqual(result['interior_scalar_error_max'],result['iso_scalar_error_budget'])
            self.assertTrue(result['iso_projection_preserves_projected_chart'])
            self.assertEqual(result['trim_boundary_approximation']['accepted_faces'],0)

    def test_spawned_layer_worker_receives_the_physical_budget(self):
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        model=pv.Cube(center=(20,20,20)).triangulate()
        payload=dict(segments=np.array([[0.,0.,0.,0.,2.,0.,.6,.6,0.]]),mesh=model,
            direction=np.array([0.,1.,0.]),plate=0.,side_gap=.4,contact_gap=.4,terminal_cap='rounded')
        active=pv.ImageData(dimensions=(13,13,13),spacing=(.25,.25,.25),origin=(-1.5,-.5,-1.5))
        active['scalar']=np.asarray(active.points)[:,1]
        with TemporaryDirectory() as tmp,tg.worker_blas_environment(1):
            settings=dict(roof_settings=None,directory=tmp,spacing=.5,roof_layer_spacing=.2,
                layer_trim='surface_scalar',adaptive_layer_tolerance=.1,trim_boundary_tolerance_mm=.025)
            with ProcessPoolExecutor(max_workers=1,mp_context=get_context('spawn'),
                    initializer=tg.initialize_layer_worker,initargs=(payload,settings,active,1)) as pool:
                result=pool.submit(tg.run_layer_worker,(1,.5)).result(timeout=90)
            self.assertGreater(result['manifest']['cells'],0)
            self.assertEqual(result['manifest']['trim_boundary_approximation']['tolerance_mm'],.025)
            self.assertEqual(result['geometry_bad_faces'],0)

    def test_real_extractor_records_warning_without_clamping_field_or_deleting_faces(self):
        surface=small_face()
        class Source:
            def contour(self,*args,**kwargs):return surface.copy()
        with TemporaryDirectory() as tmp,patch.object(tg,'surface_scalar_trim',return_value=(surface.copy(),0)):
            text=io.StringIO()
            with contextlib.redirect_stdout(text):
                result=tg.extract_one_layer(Circular(),Source(),229,1.,Path(tmp),1.,.2,'surface_scalar',
                    trim_boundary_tolerance_mm=.025,_return_surface=True)
            self.assertEqual(result['geometry_bad_faces'],0)
            self.assertEqual(result['manifest']['trim_boundary_approximation']['accepted_faces'],1)
            self.assertIn('support_trim_approximation',text.getvalue())
            self.assertEqual(result['surface'].n_cells,1)
            self.assertEqual(int(result['surface'].field_data['trim_accepted_faces'][0]),1)
            np.testing.assert_allclose(result['surface']['support_field'],Circular().evaluate(surface.points))
            reread=pv.read(result['manifest']['file'])
            self.assertEqual(int(reread.field_data['trim_accepted_faces'][0]),1)
