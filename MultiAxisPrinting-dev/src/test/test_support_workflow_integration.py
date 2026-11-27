"""Provenance and real height-witness refinement contracts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

SRC=Path(__file__).resolve().parents[1];sys.path.insert(0,str(SRC))
from utils.supportWorkflow import paired_geometry_metadata,refinement_intervals


class SupportWorkflowIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.paired=self.root/'paired';self.paired.mkdir();self.heights=self.root/'heights';self.heights.mkdir()
    def write(self,p,value):p.write_text(json.dumps(value))
    def test_public_layer_action_forwards_exact_schedule_and_checked_posts(self):
        from algorithms.curvedSupport.curvedSupport import GenerateCurvedSupportLayers
        from components.dataManager.projectIO import _tool_setting_links
        skeleton=self.root/'skeleton';skeleton.mkdir()
        volume=self.root/'field.vtu';volume.write_text('fixture')
        self.write(skeleton/'summary.json',dict(mesh=str(self.root/'model.obj'),
            input=dict(field_mode='tetrahedral',tetrahedral_volume=str(volume),tetrahedral_scalar='scalar'),arguments=dict(plate=0)))
        schedule=self.root/'shared.txt';np.savetxt(schedule,[0.,.1,.2])
        posts=self.root/'posts.json';post=dict(center_xz=[2.,3.],top_y=4.,radius=.8)
        self.write(posts,dict(frame='support-internal-y-up-mm',posts=[post]))
        params=GenerateCurvedSupportLayers.Parameters(skeleton_folder=skeleton,shared_layer_values=schedule,
            reinforcement_posts_file=posts,output_folder=self.root/'jobs')
        with patch('algorithms.curvedSupport.curvedSupport.validate_inputs'),patch('algorithms.curvedSupport.curvedSupport.execute_job',return_value={}) as execute:
            GenerateCurvedSupportLayers().run(params)
        pipeline=execute.call_args.args[0]
        self.assertEqual(pipeline['input']['shared_layer_values'],str(schedule.resolve()))
        self.assertEqual(pipeline['settings']['reinforcement_posts'],[post])
        self.assertEqual(pipeline['settings']['trim_boundary_tolerance_mm'],.025)
        self.assertNotIn('reinforcement_posts_file',pipeline['settings'])
        self.assertTrue(pipeline['settings']['skip_unrooted_contacts'])
        with patch('algorithms.curvedSupport.curvedSupport.validate_inputs'),patch('algorithms.curvedSupport.curvedSupport.execute_job',return_value={}) as strict:
            GenerateCurvedSupportLayers().run(params.model_copy(update=dict(skip_unrooted_contacts=False)))
        self.assertFalse(strict.call_args.args[0]['settings']['skip_unrooted_contacts'])
        self.assertEqual(set(_tool_setting_links(params.model_dump(mode='json'))),{schedule,posts})
        self.write(posts,dict(frame='host-z-up',posts=[post]))
        with self.assertRaisesRegex(ValueError,'frame=support-internal'):GenerateCurvedSupportLayers().run(params)
        params=params.model_copy(update=dict(layer_values=schedule))
        with self.assertRaisesRegex(ValueError,'not both'):GenerateCurvedSupportLayers().run(params)

    def test_binary_course_viewers_match_roles_and_changed_sources_use_obj(self):
        import os
        import pyvista as pv
        from utils.curvedSupport import load_results
        source=pv.Plane().triangulate();obj=self.root/'source.obj';source.save(obj)
        records=[dict(file=str(obj),main_index=2,sub_index=1,layer_role='contact',is_contact_layer=True)]
        self.write(self.root/'compatible_export.json',dict(complete_layers=True))
        manifest=self.root/'support_layer_manifest.json';self.write(manifest,records)
        cached=pv.MultiBlock({'support_2_1':source});collection=self.root/'support_layers.vtm';cached.save(collection)
        stamp=max(obj.stat().st_mtime_ns,manifest.stat().st_mtime_ns)+1_000_000
        os.utime(collection,ns=(stamp,stamp))
        real=pv.read;reads=[]
        def read(path,*args,**kwargs):reads.append(Path(path));return real(path,*args,**kwargs)
        with patch('utils.curvedSupport.pv.read',side_effect=read):loaded=load_results(self.root,'z')['Support layers']
        self.assertEqual(reads,[collection]);self.assertEqual(loaded[0].field_data['layer_role'][0],'contact')
        np.testing.assert_allclose(loaded[0].points,source.points[:,[0,2,1]]*[1.,-1.,1.])
        moved=source.translate((2,0,0),inplace=False);moved.save(obj)
        os.utime(obj,ns=(stamp+1_000_000,stamp+1_000_000));reads.clear()
        with patch('utils.curvedSupport.pv.read',side_effect=read):loaded=load_results(self.root,'z')['Support layers']
        self.assertEqual(reads,[obj]);np.testing.assert_allclose(loaded[0].points[:,0],moved.points[:,0])
    def test_missing_gap_is_not_silently_replaced(self):
        self.write(self.paired/'compatible_export.json',{})
        with self.assertRaisesRegex(ValueError,'no saved'):paired_geometry_metadata(self.paired)
    def test_legacy_parent_gap_and_explicit_metadata_precedence(self):
        self.write(self.paired/'compatible_export.json',{})
        self.write(self.root/'print_job.json',dict(contact_gap_mm=.4,side_gap_mm=.6))
        self.assertEqual(paired_geometry_metadata(self.paired)['contact_gap'],.4)
        self.write(self.paired/'compatible_export.json',dict(contact_gap=.45,plate=1.))
        self.assertEqual(paired_geometry_metadata(self.paired)['contact_gap'],.45)
    def test_preview_cannot_become_printable(self):
        self.write(self.paired/'compatible_export.json',dict(contact_gap=.4,complete_layers=False))
        with self.assertRaisesRegex(ValueError,'preview'):paired_geometry_metadata(self.paired)
    def test_subset_diagnostic_rows_and_offset_select_local_scalar_intervals(self):
        self.write(self.paired/'compatible_export.json',dict(model_main_index_offset=1))
        np.savetxt(self.paired/'main_scalar_values.txt',np.arange(12.)*.2)
        np.savez(self.heights/'gaps.npz',row_indices=[101,703,900],support_normal_over_limit=[False,True,False],reference_main=[1,5,1])
        self.write(self.heights/'batch_3axis.meta.json',dict(layers=[dict(layer_main=8,support_validation=dict(
            support_normal_over_limit_points=1,diagnostic_file='gaps.npz'))]))
        levels,intervals,witnesses=refinement_intervals(self.paired,self.heights,guard_intervals=1)
        self.assertEqual(intervals,[3,4,5,6,7]);self.assertEqual(witnesses[0]['row'],703)
    def test_backing_failures_refine_even_when_normal_heights_pass(self):
        self.write(self.paired/'compatible_export.json',dict(model_main_index_offset=1))
        np.savetxt(self.paired/'main_scalar_values.txt',np.arange(12.)*.2)
        self.write(self.heights/'batch_3axis.meta.json',dict(layers=[]))
        raw=self.root/'toolpaths';raw.mkdir()
        self.write(raw/'support_backing.json',dict(after=dict(status='failed',findings=[
            dict(main=8,sub=2,lo=17,kind='no_sampled_backing')])))
        _,intervals,witnesses=refinement_intervals(self.paired,self.heights,guard_intervals=1)
        self.assertEqual(intervals,[5,6,7])
        self.assertEqual(witnesses,[dict(main=8,sub=2,row=17,reason='no_sampled_backing')])
    def test_tiny_valid_facets_have_scale_invariant_normals(self):
        runtime=SRC.parents[1]/'external_projected_pipeline/runtime';sys.path.insert(0,str(runtime))
        from toolpath_export import compute_path_normals
        vertices=np.array([[0.,0,0],[1,0,0],[0,1,0],[1,1,0]])*1e-7
        faces=np.array([[0,1,2],[1,3,2],[0,0,0]])
        q=np.array([[.2,.2,0],[.8,.8,0]])*1e-7
        np.testing.assert_allclose(compute_path_normals(vertices,faces,q),[[0,0,1],[0,0,1]],atol=1e-10)
        with self.assertRaisesRegex(ValueError,'nondegenerate'):compute_path_normals(vertices,np.array([[0,0,0]]),q)


if __name__=='__main__':unittest.main()
