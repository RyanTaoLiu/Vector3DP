from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'external_projected_pipeline/runtime'))
import surface_field_pipeline as surface
from unittest.mock import patch
from unittest import TestCase,main
class Fallback(TestCase):
    def test_normal_call_retains_requested_backend(self):
        value=np.arange(3.)
        with patch.object(surface,'solve_parallel_field',return_value=(value,None,None)) as call:
            field,backend,reason=surface.solve_surface_infill(np.zeros((3,3)),np.array([[0,1,2]]),0.,'signed_heat')
            self.assertIs(field,value);self.assertEqual(backend,'signed_heat');self.assertIsNone(reason);self.assertEqual(call.call_count,1)
    def test_only_factorization_retries_on_same_surface(self):
        v=np.zeros((3,3));f=np.array([[0,1,2]]);value=np.arange(3.)
        with patch.object(surface,'solve_parallel_field',side_effect=[ValueError('Solver internals->factorization failed'),(value,None,None)]) as call:
            field,backend,reason=surface.solve_surface_infill(v,f,0.,'signed_heat')
            self.assertEqual(backend,'vector_heat_stripe');self.assertIn('factorization',reason)
            for args in call.call_args_list:self.assertIs(args.args[0],v);self.assertIs(args.args[1],f)
    def test_unrelated_or_alternative_failure_is_not_swallowed(self):
        for backend,error in [('signed_heat','bad geometry'),('vector_heat_stripe','factorization failed')]:
            with patch.object(surface,'solve_parallel_field',side_effect=ValueError(error)) as call:
                with self.assertRaises(ValueError):surface.solve_surface_infill(np.zeros((3,3)),np.array([[0,1,2]]),0.,backend)
                self.assertEqual(call.call_count,1)
    def test_nonfinite_matrix_retries_matrix_free_on_the_same_arrays(self):
        v=np.zeros((3,3));f=np.array([[0,1,2]]);value=np.arange(3.)
        with patch.object(surface,'solve_parallel_field',side_effect=RuntimeError('checkFinite() failure: Non-finite matrix entry')) as heat, patch('manifold_surface_patches.signed_fast_marching_field',return_value=value) as fallback:
            field,backend,reason=surface.solve_surface_infill(v,f,0.,'vector_heat_stripe')
        self.assertIs(field,value);self.assertEqual(backend,'fast_marching_signed');self.assertIn('checkFinite',reason)
        self.assertEqual(heat.call_count,1);self.assertIs(fallback.call_args.args[0],v);self.assertIs(fallback.call_args.args[1],f)

    def test_nonfinite_returned_values_cannot_escape_the_fallback_checks(self):
        v=np.zeros((3,3));f=np.array([[0,1,2]]);finite=np.arange(3.)
        with patch.object(surface,'solve_parallel_field',return_value=(np.full(3,np.nan),None,None)),patch('manifold_surface_patches.signed_fast_marching_field',return_value=finite):
            field,backend,_=surface.solve_surface_infill(v,f,0.,'vector_heat_stripe')
            self.assertIs(field,finite);self.assertEqual(backend,'fast_marching_signed')
        with patch.object(surface,'solve_parallel_field',side_effect=RuntimeError('checkFinite() failure')),patch('manifold_surface_patches.signed_fast_marching_field',return_value=np.full(3,np.nan)):
            with self.assertRaisesRegex(ValueError,'Nonfinite signed fast'):surface.solve_surface_infill(v,f,0.,'vector_heat_stripe')

    def test_real_t_operator_failure_has_a_finite_same_geometry_recovery(self):
        with np.load(Path(__file__).parent/'data/t_five_axis_nonfinite_infill.npz') as data:v=data['vertices'];f=data['faces'];plane=float(data['plane'])
        original_v=v.copy();original_f=f.copy()
        field,backend,reason=surface.solve_surface_infill(v,f,plane,'vector_heat_stripe')
        self.assertTrue(np.isfinite(field).all());self.assertEqual(len(field),len(v))
        self.assertIn(backend,('vector_heat_stripe','fast_marching_signed'))
        if backend=='fast_marching_signed':self.assertIn('checkFinite',reason)
        np.testing.assert_array_equal(v,original_v);np.testing.assert_array_equal(f,original_f)

    def test_signed_fast_marching_preserves_the_plane_phase(self):
        from manifold_surface_patches import signed_fast_marching_field
        v=np.array([[x,0.,z] for z in range(-2,3) for x in range(-2,3)],float);f=[]
        for z in range(4):
            for x in range(4):
                a=5*z+x;f.extend(([a,a+1,a+6],[a,a+6,a+5]))
        f=np.asarray(f);plane=.17;field=signed_fast_marching_field(v,f,plane)
        self.assertTrue(np.isfinite(field).all());self.assertLess(field.min(),0);self.assertGreater(field.max(),0)
        side=field*(v[:,2]-plane)
        self.assertTrue(np.all(side>=-1e-9) or np.all(side<=1e-9))
        # First-order corner estimates depend on the coarse triangulation.
        # The straight-front interior and the signed phase remain exact here.
        interior=abs(v[:,0])<1.5
        np.testing.assert_allclose(abs(field[interior]),abs(v[interior,2]-plane),atol=1e-7)
        self.assertTrue(np.all(abs(field)>=abs(v[:,2]-plane)-1e-7))

if __name__=='__main__':main()
