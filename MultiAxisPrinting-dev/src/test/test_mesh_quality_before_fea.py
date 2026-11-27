from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import pyvista as pv
from utils.tetraQuality import quality_report
from algorithms.utils.tetrahedronGeneration import TetrahedronGenerator
from algorithms.fea.simplePrincipalStressField import SimplePrincipalStressField

def tetra(height=1.):
    return pv.UnstructuredGrid([4,0,1,2,3],[10],np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,height]]))

class MeshQualityBeforeFEATests(TestCase):
    def test_right_tetrahedron_angles_match_known_geometry(self):
        report=quality_report(tetra())
        self.assertAlmostEqual(report['minimum_dihedral_degrees'],54.735610317245346)
        self.assertEqual(report['severely_thin_tetrahedra'],0)

    def test_thin_and_degenerate_tetrahedra_are_detected(self):
        self.assertEqual(quality_report(tetra(1e-8))['severely_thin_tetrahedra'],1)
        self.assertEqual(quality_report(tetra(0.))['degenerate_tetrahedra'],1)

    def test_new_defaults_allow_boundary_refinement_but_saved_choices_survive(self):
        self.assertEqual(TetrahedronGenerator.Parameters().switches(),'pq1.2/10a1')
        saved=TetrahedronGenerator.Parameters(cmd='pq1.2/10a1Y')
        self.assertTrue(saved.preserve_boundary);self.assertEqual(saved.switches(),'pq1.2/10a1Y')
        self.assertEqual(SimplePrincipalStressField.DEFAULT_TETGEN_CMD,'pq1.2/10a10')

    def test_good_fea_mesh_keeps_geometry_and_selections(self):
        algorithm=SimplePrincipalStressField();mesh=tetra();mesh['fix_mask']=[1,0,0,0]
        result=algorithm._ensure_tetra_mesh(mesh,algorithm.DEFAULT_TETGEN_CMD)
        np.testing.assert_array_equal(result.points,mesh.points)
        np.testing.assert_array_equal(result['fix_mask'],mesh['fix_mask'])
        self.assertEqual(result.field_data['fea_input_remeshed'][0],0)

    def test_poor_fea_mesh_is_regenerated_before_solve_without_mutating_input(self):
        import algorithms.fea.simplePrincipalStressField as module
        mesh=tetra(1e-8);before=mesh.copy(deep=True);calls=[]
        class Mesher:
            def __init__(self,surface):self.grid=tetra()
            def tetrahedralize(self,**options):calls.append(options['switches'])
        algorithm=SimplePrincipalStressField()
        with patch.object(module,'tetgen',SimpleNamespace(TetGen=Mesher)):
            result=algorithm._ensure_tetra_mesh(mesh,algorithm.DEFAULT_TETGEN_CMD)
        self.assertEqual(calls,['pq1.2/10a10'])
        self.assertEqual(quality_report(result)['severely_thin_tetrahedra'],0)
        self.assertEqual(result.field_data['fea_input_remeshed'][0],1)
        np.testing.assert_array_equal(mesh.points,before.points)
