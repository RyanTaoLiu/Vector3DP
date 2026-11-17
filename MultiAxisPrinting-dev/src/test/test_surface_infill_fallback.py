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
if __name__=='__main__':main()
