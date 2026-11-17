"""Spatial contact bands preserve ordinary patches, feet and layer geometry."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np
import pyvista as pv

APP=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(APP.parent/'CurvedSupportGenerator/runtime'))
from SupportGenerationCurved.spatial_roles import region_specs,with_contact_band,classify_patches
from SupportGenerationCurved.layer_roles import role_indices,expand_contacts

class ContactBandTests(unittest.TestCase):
    def fixture(self):
        shape=SimpleNamespace(a=np.array([[0.,0,0],[4,1,0],[10,0,0]]),
            b=np.array([[0.,4,0],[4,2,0],[10,1,0]]),ra=np.ones(3),rb=np.full(3,.6),
            terminal=np.array([True,False,False]),model_bridge=np.zeros(3,bool),
            model_contact_roots=np.array([[4.,1,0]]),direction=np.array([0.,1,0]),plate=0.)
        field=SimpleNamespace(evaluate_scalars=lambda p:np.asarray(p)[:,1])
        schedule=np.arange(7.)
        return shape,field,schedule

    def patches(self,height):
        points=np.array([[x+dx,height,dz] for x in [0.,4.,10.] for dx,dz in [(-.25,-.2),(.25,-.2),(0.,.25)]])
        return pv.PolyData(points,faces=np.array([[3,0,1,2],[3,3,4,5],[3,6,7,8]]).ravel())

    def test_four_level_band_is_spatial_and_does_not_extend_model_footings_downward(self):
        shape,field,schedule=self.fixture()
        old=[s for s in region_specs(schedule,np.arange(7),shape,field,margin=.1) if s['flag']!=1]
        updated=with_contact_band(old,7,3)
        fresh=[s for s in region_specs(schedule,np.arange(7),shape,field,contact_layers_below=3,margin=.1) if s['flag']!=1]
        self.assertEqual(updated,fresh)
        self.assertEqual(old[0]['layers'],[4])
        for index in range(7):
            mesh=self.patches(float(index));points=mesh.points.copy();faces=mesh.faces.copy()
            flags=classify_patches(mesh,index,updated)
            np.testing.assert_array_equal(flags,[2 if 1<=index<=4 else 0,6 if index==1 else 0,0])
            np.testing.assert_array_equal(mesh.points,points);np.testing.assert_array_equal(mesh.faces,faces)
        self.assertEqual(role_indices(schedule,[4.],contact_layers_below=3)['contact_layer_indices'],[1,2,3,4])

    def test_explicit_zero_and_schedule_floor(self):
        shape,field,schedule=self.fixture()
        expanded=region_specs(schedule,np.arange(7),shape,field,contact_layers_below=3)
        restored=with_contact_band(expanded,7,0)
        self.assertEqual(restored,region_specs(schedule,np.arange(7),shape,field,contact_layers_below=0))
        self.assertEqual(expand_contacts([1],7,3),[0,1])
        for invalid in [-1,True,1.5]:
            with self.assertRaises(ValueError):with_contact_band(expanded,7,invalid)

    def test_interface_default_and_explicit_zero(self):
        sys.path.insert(0,str(APP/'src'))
        from algorithms.curvedSupport.curvedSupport import GenerateCurvedSupportLayers
        self.assertEqual(GenerateCurvedSupportLayers.Parameters().contact_layers_below,3)
        self.assertEqual(GenerateCurvedSupportLayers.Parameters(contact_layers_below=0).contact_layers_below,0)

    def test_cli_and_api_defaults(self):
        import inspect
        from SupportGenerationCurved.generate import parse_args
        from SupportGenerationCurved.tree_geometry import export_geometry
        args=parse_args(['--output','contact_band_cli_test'])
        self.assertEqual(args.contact_layers_below,3)
        self.assertEqual(parse_args(['--output','contact_band_cli_test','--contact-layers-below','0']).contact_layers_below,0)
        self.assertEqual(inspect.signature(export_geometry).parameters['contact_layers_below'].default,3)

if __name__=='__main__':unittest.main()
