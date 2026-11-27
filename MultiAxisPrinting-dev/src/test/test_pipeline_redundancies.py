"""Reuse exact work without omitting geometry checks or changing role splits."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pyvista as pv

from workspace_fixture import legacy_workspace
ROOT=legacy_workspace('generate_widened_support_layers.py')
PACKAGE=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'model_screening'),str(PACKAGE/'CurvedSupportGenerator/runtime')]
import generate_widened_support_layers as base
from SupportGenerationCurved import compatible_export as exporting


class RedundancyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)

    def plane(self):
        surface=pv.Plane(center=(0,1,0),direction=(0,1,0),i_resolution=2,j_resolution=2).triangulate()
        surface.clear_data();surface.points=np.asarray(surface.points,dtype=np.float64)
        return surface

    def test_support_context_omits_unused_model_locator_but_default_retains_it(self):
        protocol={key:key for key in ('mesh','tetrahedral_volume','field','domain')}
        protocol.update({key+'_sha256':'same' for key in tuple(protocol)})
        protocol['skeleton_sha256']='same'
        with patch.object(base,'read',return_value=protocol),patch.object(base,'sha',return_value='same'), \
             patch.object(base.np,'load',return_value={'values':np.zeros(1)}) as arrays, \
             patch.object(base,'GridField',return_value='grid') as grid,patch.object(base,'TetrahedralVertexField') as model:
            self.assertIsNone(base.context(include_model=False)[3]);model.assert_not_called()
            self.assertIs(base.context()[3],model.return_value);model.assert_called_once()
            arrays.reset_mock();grid.reset_mock()
            self.assertEqual(base.context(include_grid=False)[1:3],(None,None))
            arrays.assert_not_called();grid.assert_not_called()

    def test_projection_reuses_samples_and_supplied_schedule(self):
        class Shape:
            def __init__(self):self.queries=[]
            def evaluate(self,points):
                self.queries.extend(np.asarray(points).copy());return np.full(len(points),-1.)
        class Field:
            def evaluate_scalars(self,points):return np.asarray(points)[:,1]
            def evaluate_scalars_and_gradients(self,points):
                return self.evaluate_scalars(points),np.tile([0.,1.,0.],(len(points),1))
        surface=self.plane();shape=Shape()
        def clip(mesh,geometry,**kwargs):
            np.testing.assert_allclose(geometry.evaluate(mesh.points),-.995)
            return mesh
        def refine(mesh,geometry,*args):
            np.testing.assert_allclose(geometry.evaluate(mesh.points),-1.)
            return mesh,0
        with patch.object(base.tg,'clip_layer',side_effect=clip), \
             patch.object(base.tg,'refine_clipped_layer',side_effect=refine), \
             patch.object(base.np,'loadtxt',side_effect=AssertionError('schedule reread')), \
             patch('SupportGenerationCurved.planar_bases.settings_for',return_value=dict(plate=0.,height=.6)):
            result=base.project_layer(dict(layer=1,scalar=1.,file='unused'),shape,Field(),self.root,[],
                surface=surface,schedule=np.array([0.,1.,2.]))
        queries=np.asarray(shape.queries)
        self.assertEqual(len(queries),len(np.unique(queries,axis=0)))
        self.assertEqual(result['vertex_scalar_error_max'],0.)
        self.assertEqual(result['interior_scalar_error_max'],0.)

    def test_uniform_role_export_retains_exact_obj_without_reextracting_cells(self):
        model=pv.Cube(bounds=(3,5,0,2,-1,1)).triangulate()
        for flag in (0,2,4):
            surface=self.plane();surface.cell_data['support_role_flags']=np.full(surface.n_cells,flag,np.uint8)
            if flag==4:
                # Preserve the legacy removal of an unused vertex too.
                surface.points=np.vstack((surface.points,[[5.,1.,5.]]))
            source=self.root/f'source{flag}.vtp';surface.save(source)
            legacy=surface.extract_cells(np.ones(surface.n_cells,dtype=bool)).extract_surface(algorithm='dataset_surface').triangulate().clean()
            expected=self.root/f'expected{flag}.obj';legacy.save(expected)
            out=self.root/f'export{flag}';out.mkdir()
            with patch.object(pv.PolyData,'extract_cells',side_effect=AssertionError('whole layer reextracted')):
                exporting.export_compatible(self.root/'model.obj',model,[0.,1.,2.],[],
                    [dict(layer=1,scalar=1.,file=str(source))],out)
            self.assertEqual((out/'support_layers/1_0.obj').read_bytes(),expected.read_bytes())


if __name__=='__main__':unittest.main()
