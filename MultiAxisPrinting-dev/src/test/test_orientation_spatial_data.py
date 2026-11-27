"""Rigid field placement preserves stress alignment and invalidates old supports."""
from unittest import TestCase
from types import SimpleNamespace
import json
import numpy as np
from test_support_generation_orientation import _build_single_tetra_mesh,_make_algorithm
from algorithms.tools.tetraOperator import tetraOperator

class OrientationSpatialDataTests(TestCase):
    def test_placement_uses_current_geometry_after_an_earlier_rotation(self):
        mesh=_build_single_tetra_mesh();mesh.point_data['scalar']=mesh.points[:,0].copy()
        tetraOperator.compute_cell_gradient(mesh,'scalar')
        # Deliberately model an earlier geometry edit that left its cache stale.
        rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        mesh.points=np.asarray(mesh.points)@rotation.T
        algorithm=_make_algorithm(zOffsetRatio=0.)
        result=algorithm.run(algorithm.params,mesh=SimpleNamespace(pv_mesh=mesh),field_name='scalar')
        actual=tetraOperator.compute_cell_gradient(result,'scalar',useCache=False,saveCache=False)[0]
        self.assertAlmostEqual(float(actual[0]),0.,places=12);self.assertAlmostEqual(float(actual[1]),0.,places=12)
        self.assertGreater(float(actual[2]),0.)

    def test_inactive_stress_directions_and_gradients_rotate_with_active_vector(self):
        mesh=_build_single_tetra_mesh();mesh.point_data['scalar']=mesh.points[:,0].copy()
        mesh.point_data['neural_gradient']=np.tile([1.,0.,0.],(4,1))
        mesh.cell_data['abs_max_principal_stress_direction']=np.array([[0.,0.,1.]])
        mesh.cell_data['abs_max_principal_stress_vector']=np.array([[0.,0.,5.]])
        mesh.cell_data['field_gradient']=np.array([[1.,0.,0.]])
        mesh.cell_data['principal_stress_values']=np.array([[5.,3.,2.]])
        mesh.set_active_vectors('abs_max_principal_stress_vector',preference='cell')
        original=mesh.copy(deep=True);algorithm=_make_algorithm(zOffsetRatio=0.)
        result=algorithm.run(algorithm.params,mesh=SimpleNamespace(pv_mesh=mesh),field_name='scalar')
        rotation=np.asarray(result.field_data['orientation_rotation_matrix']).reshape(3,3)
        transform=np.asarray(result.field_data['orientation_transform_matrix']).reshape(4,4)
        np.testing.assert_allclose(result.points,original.points@transform[:3,:3].T+transform[:3,3],atol=1e-12)
        for name in ('abs_max_principal_stress_direction','abs_max_principal_stress_vector','field_gradient'):
            np.testing.assert_allclose(result.cell_data[name],np.asarray(original.cell_data[name])@rotation.T,atol=1e-12)
            np.testing.assert_array_equal(mesh.cell_data[name],original.cell_data[name])
        np.testing.assert_allclose(result.point_data['neural_gradient'],original.point_data['neural_gradient']@rotation.T,atol=1e-12)
        np.testing.assert_array_equal(result.cell_data['principal_stress_values'],original.cell_data['principal_stress_values'])
        gradient=np.asarray(result.cell_data['_gradient_scalar'])[0];stress=np.asarray(result.cell_data['abs_max_principal_stress_direction'])[0]
        self.assertAlmostEqual(float(np.dot(gradient,stress)),0.,places=12)
        np.testing.assert_array_equal(mesh.points,original.points);np.testing.assert_array_equal(result.point_data['scalar'],original.point_data['scalar'])

    def test_stress_tensor_and_voigt_transform_preserve_principal_values(self):
        mesh=_build_single_tetra_mesh();tensor=np.diag([5.,3.,2.]);mesh.cell_data['stress_tensor']=tensor.reshape(1,9)
        mesh.cell_data['stress_voigt']=np.array([[5.,3.,2.,0.,0.,0.]])
        mesh.point_data['stress_tensor']=np.tile(tensor.reshape(1,9),(4,1))
        mesh.cell_data['principal_stress_values']=np.array([[5.,3.,2.]])
        algorithm=_make_algorithm(zOffsetRatio=0.);result=algorithm._rotate_mesh_about_center(mesh,np.array([1.,2.,3.]),37.)
        rotation=np.asarray(result.field_data['orientation_rotation_matrix']).reshape(3,3);actual=result.cell_data['stress_tensor'].reshape(3,3)
        np.testing.assert_allclose(np.linalg.eigvalsh(actual),[2.,3.,5.],atol=1e-12)
        for i,eigenvalue in enumerate((5.,3.,2.)):
            vector=rotation[:,i];np.testing.assert_allclose(actual@vector,eigenvalue*vector,atol=1e-12)
        np.testing.assert_allclose(result.cell_data['stress_voigt'][0],[actual[0,0],actual[1,1],actual[2,2],actual[0,1],actual[1,2],actual[0,2]],atol=1e-12)
        np.testing.assert_allclose(result.point_data['stress_tensor'],np.tile(actual.reshape(1,9),(4,1)),atol=1e-12)
        np.testing.assert_array_equal(result.cell_data['principal_stress_values'],mesh.cell_data['principal_stress_values'])

    def test_old_downstream_links_are_cleared_and_gradient_cache_rebuilt(self):
        mesh=_build_single_tetra_mesh();mesh.point_data['scalar']=mesh.points[:,0].copy()
        mesh.field_data['load_direction']=np.array([[0.,0.,-1.]])
        names=('support_field_source','curved_support_skeleton_source','compatible_export','pipeline_heights')
        for name in names:mesh.field_data[name]=['old job']
        tetraOperator.compute_cell_gradient(mesh,'scalar');old_cache=np.asarray(mesh.field_data['_gradient_volume_matrix']).copy()
        algorithm=_make_algorithm(zOffsetRatio=0.);result=algorithm.run(algorithm.params,mesh=SimpleNamespace(pv_mesh=mesh),field_name='scalar')
        for name in names:self.assertNotIn(name,result.field_data);self.assertIn(name,mesh.field_data)
        self.assertEqual(set(json.loads(str(result.field_data['orientation_invalidated_links_json'][0]))),set(names))
        self.assertEqual(int(result.field_data['orientation_requires_downstream_regeneration'][0]),1)
        rotation=np.asarray(result.field_data['orientation_rotation_matrix']).reshape(3,3)
        np.testing.assert_allclose(result.field_data['load_direction'],mesh.field_data['load_direction']@rotation.T,atol=1e-12)
        self.assertFalse(np.allclose(old_cache,result.field_data['_gradient_volume_matrix']))
        uncached=tetraOperator.compute_cell_gradient(result,'scalar',useCache=False,saveCache=False)
        np.testing.assert_allclose(result.cell_data['_gradient_scalar'],uncached,atol=1e-12)
