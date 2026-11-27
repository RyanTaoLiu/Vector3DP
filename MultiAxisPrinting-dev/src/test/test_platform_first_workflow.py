"""Fresh model-independent routing; no saved FEA case or research imports."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pyvista as pv

RUNTIME=Path(__file__).resolve().parents[3]/'CurvedSupportGenerator/runtime'
sys.path.insert(0,str(RUNTIME))
from SupportGenerationCurved.platform_router.engine import route_model,model_signature,load_support_field
from SupportGenerationCurved.field_grid import GridField


class PlatformFirstWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.volume=pv.ImageData(dimensions=(5,3,5),spacing=(2,2,1.5),origin=(-4,20,-3)).to_tetrahedra()
        self.volume['scalar']=self.volume.points[:,1].copy();self.volume.save(self.root/'model.vtu')
        self.volume.extract_surface(algorithm='dataset_surface').triangulate().save(self.root/'model.obj')
        self.pipeline=dict(input=dict(field_mode='tetrahedral',mesh=str(self.root/'model.obj'),
            tetrahedral_volume=str(self.root/'model.vtu'),tetrahedral_scalar='scalar'))
        self.argv=['--clearance','.4','--contact-spacing','2','--maximum-contacts','200',
            '--contact-gradient-length','3','--contact-transition-length','3']

    def grid(self):
        folder=self.root/'field';folder.mkdir()
        data=dict(origin=np.array([-8.,0.,-8.]),spacing=2.,shape=np.array([9,15,9]))
        xyz=np.indices(tuple(data['shape'])).reshape(3,-1).T*2+data['origin']
        np.savez_compressed(folder/'domain.npz',**data)
        np.savez_compressed(folder/'optimized_field.npz',values=xyz[:,1])
        (folder/'support_field.json').write_text(json.dumps(dict(model=str(self.root/'model.vtu'),
            model_signature=model_signature(self.volume))))
        return folder

    def test_grid_affine_values_gradients_and_outside_rejection(self):
        data=dict(origin=np.zeros(3),spacing=2.,shape=np.array([3,4,3]))
        xyz=np.indices(tuple(data['shape'])).reshape(3,-1).T*2
        field=GridField(data,xyz@np.array([.2,1.,-.1]));q=np.array([[.3,1.1,2.3],[4,6,4]])
        v,g=field.evaluate_scalars_and_gradients(q)
        np.testing.assert_allclose(v,q@np.array([.2,1.,-.1]));np.testing.assert_allclose(g,[[.2,1.,-.1]]*2)
        with self.assertRaisesRegex(ValueError,'outside'):field.evaluate_scalars([[-.1,1,1]])

    def test_fresh_native_direction_tree_and_consolidation(self):
        output=self.root/'native'
        report=route_model(self.pipeline,output,self.argv,maximum_steps=100,recovery_time_budget=.2)
        self.assertEqual(report['unrooted_contacts'],0)
        self.assertEqual(report['routing_audit']['status'],'passed')
        self.assertEqual(report['field_source'],'model_local_direction')
        self.assertIsNone(report['maximum_components'])
        saved=json.loads((output/'summary.json').read_text())
        self.assertEqual(saved['arguments']['contact_gradient_length'],3.)
        self.assertEqual(saved['arguments']['contact_transition_length'],3.)

    def test_all_upward_contacts_return_inspectable_stalls_without_empty_index_crash(self):
        volume=self.volume.copy(deep=True);volume['scalar']=-volume['scalar'];volume.save(self.root/'model.vtu')
        report=route_model(self.pipeline,self.root/'blocked',self.argv,maximum_steps=100,recovery_time_budget=.2)
        graph=pv.read(self.root/'blocked/support_centerlines.vtp')
        self.assertEqual(report['rooted_contacts'],0)
        self.assertEqual(report['unrooted_contacts'],report['seed_count'])
        self.assertEqual(graph.n_lines,0)
        self.assertTrue(np.asarray(graph['is_stalled']).any())

    def test_fresh_conservative_grid_tree_uses_actual_gradient_and_scalar(self):
        output=self.root/'grid_router'
        report=route_model(self.pipeline,output,self.argv,support_field_source=self.grid(),maximum_steps=100,recovery_time_budget=.2)
        self.assertEqual(report['unrooted_contacts'],0)
        self.assertEqual(report['field_source'],'conservative_grid')
        self.assertEqual(report['routing_audit']['scalar_increase_violations'],0)
        self.assertEqual(report['routing_audit']['status'],'passed')

    def test_mismatched_model_is_rejected_before_routing(self):
        folder=self.grid();different=self.volume.copy();different['scalar']=different['scalar']+1
        different.save(self.root/'different.vtu')
        with self.assertRaisesRegex(ValueError,'differ'):
            load_support_field(folder,self.root/'different.vtu')

    def test_audit_direction_formula_matches_regular_native_guide(self):
        from SupportGenerationCurved.platform_router.routing_field import NativeRoutingGuide
        direction=np.array([.5,1.,.2]);direction/=np.linalg.norm(direction)
        class Field:
            def evaluate_scalars_and_gradients(self,p):return np.asarray(p)@direction,np.tile(direction,(len(p),1))
        guide=NativeRoutingGuide(Field(),lambda p:np.asarray(p)[:,0],lambda p:np.asarray(p)*0,
            inner_band=1,outer_band=3)
        p=np.array([[.3,1.,0],[1.5,1,0],[2.5,1,0],[4,1,0]])
        ordinary=guide.actual(p);reused=guide.actual_with_distances(p,p[:,0])
        for a,b in zip(ordinary,reused):np.testing.assert_allclose(a,b,atol=1e-14)

    def test_saved_grid_layers_reuse_voxels_and_flat_bases(self):
        from SupportGenerationCurved.saved_field_layers import run_job
        grid=self.grid();tree=self.root/'tree'
        route_model(self.pipeline,tree,self.argv,support_field_source=grid,maximum_steps=100,recovery_time_budget=.2)
        pipeline=json.loads(json.dumps(self.pipeline));pipeline['input'].update(skeleton_source=str(tree),support_field_source=str(grid))
        schedule=self.root/'levels.txt';np.savetxt(schedule,np.arange(0.,26.,2.))
        pipeline['input']['shared_layer_values']=str(schedule)
        pipeline['settings']=dict(layer_workers=1,all_layers=False,preview_layers=3,side_clearance=.4,contact_gap=.4,
            branch_sizing='bambu',support_preview_spacing=1.)
        report=run_job(pipeline,self.root/'layers')
        self.assertEqual(report['shared_levels'],13)
        self.assertIn('trilinear',report['field_representation'])
        meta=json.loads((self.root/'layers/compatible_export.json').read_text())
        self.assertEqual(meta['contact_gap'],.4)
        self.assertFalse(meta['complete_layers'])
        bases=json.loads((self.root/'layers/planar_platform_base_manifest.json').read_text())
        self.assertTrue(bases)
        for r in bases:
            surface=pv.read(r['file']);self.assertLess(np.ptp(surface.points[:,1]),1e-8)


if __name__=='__main__':unittest.main()
