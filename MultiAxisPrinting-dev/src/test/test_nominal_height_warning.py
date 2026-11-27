"""Explicit nominal fallback keeps the missing-backing diagnosis visible."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
PACKAGE=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(PACKAGE/'external_projected_pipeline/runtime'))
from support_height_validation import HeightValidator,resolve_height_settings
from extrusion_height import LayerKey
from height_warning_policy import check_height_issues
from machine_gcode_export import assert_resolved_support_heights


@unittest.skipUnless(os.environ.get('CLEANUP_JOB_DIR'),'Use tracked validation')
class NominalHeightWarningTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(os.environ['CLEANUP_JOB_DIR'])/'fixtures'/uuid4().hex
        self.root.mkdir(parents=True)

    def validate(self, nominal=.8, policy='nominal_warn', height=1.2, normal=(0,1,0), point=(0,40,0)):
        settings=resolve_height_settings(dict(nominal_layer_height=nominal,max_height=None,
            support_validation=dict(enabled=True,ambiguous_height_policy=policy)))
        validator=HeightValidator(settings['support_validation'],[],max_platform_height=settings['max_height'])
        rows=np.array([[*point,*normal,height]],float)
        report=validator.validate(rows,source=dict(part='model',scalar=10.),key=LayerKey(10,0),recent={},
            platform_mask=np.array([True]),output_path=self.root/'10_0_3axis.txt')
        return rows,report

    def job(self):
        rows,report=self.validate()
        rows=np.concatenate([rows,rows.copy()]);rows[1,0]=2.
        np.savetxt(self.root/'10_0_3axis.txt',rows)
        row=dict(layer_main=10,layer_sub=0,material_index=0,part='model',output_path_file='10_0_3axis.txt',
            path_point_count=2,support_validation=report,height_min=.8,height_max=.8)
        metadata=dict(width=.5,support_validation=report,layers=[row])
        (self.root/'batch_3axis.meta.json').write_text(json.dumps(metadata))
        return metadata

    def test_nominal_08_not_platform_distance_or_12_cap(self):
        rows,r=self.validate()
        self.assertAlmostEqual(rows[0,6],.8)
        self.assertEqual((r['unverified_support_points'],r['ambiguous_fallback_accepted_points'],r['unresolved_points']),(1,1,0))
        self.assertEqual(check_height_issues(dict(support_validation=r)),1)
        with np.load(self.root/r['diagnostic_file']) as d:
            self.assertFalse(d['support_verified'][0]);self.assertTrue(d['threshold_fallback'][0])
            self.assertAlmostEqual(d['uncapped_platform_distance'][0],40.)

    def test_nominal_scales_with_slicing_spacing(self):
        for h in (.2,.3,.6,.8):
            rows,r=self.validate(nominal=h)
            self.assertAlmostEqual(rows[0,6],h)
            self.assertEqual(check_height_issues(dict(support_validation=r),warn=False),1)

    def test_threshold_warn_is_separate_explicit_choice(self):
        rows,r=self.validate(policy='threshold_warn')
        self.assertAlmostEqual(rows[0,6],1.2)
        self.assertEqual(check_height_issues(dict(support_validation=r),warn=False),1)

    def test_actual_nearby_platform_contact_is_not_overridden(self):
        rows,r=self.validate(point=(0,.2,0),height=.2)
        self.assertAlmostEqual(rows[0,6],.2)
        self.assertEqual(r['ambiguous_fallback_accepted_points'],0)

    def test_legacy_strict_report_warns_and_continues(self):
        _,r=self.validate(policy='error')
        self.assertGreater(check_height_issues(dict(support_validation=r)),0)

    def test_legacy_fallback_is_not_silently_reclassified(self):
        rows,r=self.validate(policy='threshold')
        self.assertAlmostEqual(rows[0,6],1.2)
        self.assertEqual(check_height_issues(dict(support_validation=r)),1)

    def test_missing_numeric_heights_use_nominal(self):
        for height,normal in ((float('nan'),(0,1,0)),(0.,(0,1,0))):
            rows,r=self.validate(height=height,normal=normal)
            self.assertAlmostEqual(rows[0,6],.8)
            check_height_issues(dict(support_validation=r))

    def test_old_acceptance_metadata_is_not_an_export_gate(self):
        _,r=self.validate()
        for field,value in (('ambiguous_fallback_accepted_points',2),('ambiguous_fallback_height_mm',10.),
                            ('ambiguous_height_acceptance',''),('ambiguous_height_policy','error')):
            broken=dict(r,**{field:value})
            check_height_issues(dict(support_validation=broken))

    def test_bare_export_policy_accepts_qualified_warning(self):
        assert_resolved_support_heights(self.job(),start_main=0,end_main=20)

    def test_loaded_root_and_single_patch_keep_qualification(self):
        from utils.projectedPipeline import load_toolpaths
        from utils.generalExport import check_machine_flags
        self.job();paths=load_toolpaths(self.root)
        for item in (paths,paths[0]):
            self.assertEqual(int(item.field_data['unverified_support_points'][0]),1)
            self.assertEqual(int(item.field_data['ambiguous_fallback_accepted_points'][0]),1)
            check_machine_flags(item,check_support_backing=False)

    def test_a1_guard_passes_to_destination_selection(self):
        from utils.bambuExport import export_a1_job
        self.job()
        class ReachedDestination(Exception):pass
        with patch('utils.bambuExport.archive_destination',side_effect=ReachedDestination):
            with self.assertRaises(ReachedDestination):
                export_a1_job(SimpleNamespace(output_file=self.root/'final.3mf'),self.root,self.root,self.root,None)

    def test_cartesian_export_retains_warning_and_emits_gcode(self):
        from utils.projectedPipeline import load_toolpaths
        from utils.generalExport import MachineProfile,export_gcode
        self.job();paths=load_toolpaths(self.root)
        output=self.root/'warning.gcode'
        report=export_gcode(paths,output,MachineProfile(),check_support_backing=False)
        self.assertTrue(output.is_file())
        self.assertGreater(report['deposited_filament_mm'],0)

    def test_interface_defaults_and_override(self):
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedToolpaths,ProjectedModelSupportToolpaths
        for action in (ProjectedToolpaths,ProjectedModelSupportToolpaths):
            p=action.Parameters(nominal_layer_height=.8)
            self.assertEqual(p.ambiguous_height_policy,'Use nominal height and warn')
            self.assertEqual(action.Parameters(ambiguous_height_policy='Stop for review').ambiguous_height_policy,'Use nominal height and warn')

    def test_actual_model_only_height_stage_aggregates_accepted_fallbacks(self):
        import run_surface_pipeline as pipeline
        from connected_patch_planner import _write_obj
        meshes=self.root/'meshes';paths=self.root/'paths'
        meshes.mkdir();paths.mkdir()
        vertices=np.array([[-2,40,-2],[2,40,-2],[2,40,2],[-2,40,2]],float)
        _write_obj(meshes/'0_0.obj',vertices,np.array([[0,2,1],[0,3,2]],np.int64))
        np.savetxt(paths/'0_0.txt',[[0,40,0,0,1,0],[1,40,0,0,1,0]])
        (paths/'batch_paths.meta.json').write_text(json.dumps(dict(width=.5,input_dir=str(meshes),
            layers=[dict(layer_main=0,layer_sub=0,path_point_count=2,part='model')])))
        output=pipeline.run_height_stage(mesh_dir=meshes,path_dir=paths,output_dir=self.root/'heights',
            heights_cfg=dict(nominal_layer_height=.8,max_height=None,nearest_direct_height=None,layer_workers=1,
                support_validation=dict(enabled=True,ambiguous_height_policy='nominal_warn')),clean_output=False)
        metadata=json.loads((output/'batch_3axis.meta.json').read_text())
        self.assertEqual(metadata['support_validation']['unverified_support_points'],2)
        self.assertEqual(metadata['support_validation']['ambiguous_fallback_accepted_points'],2)
        np.testing.assert_allclose(np.loadtxt(output/'0_0_3axis.txt')[:,6],.8)
        self.assertEqual(check_height_issues(metadata,warn=False),2)

    def test_old_unresolved_unverified_and_overlimit_counts_do_not_block_export(self):
        from utils.projectedPipeline import load_toolpaths
        from utils.generalExport import check_machine_flags,export_gcode,MachineProfile
        from utils.bambuExport import export_a1_job
        metadata=self.job()
        for report in (metadata['support_validation'],metadata['layers'][0]['support_validation']):
            report.update(unresolved_points=2,unverified_support_points=2,invalid_height_points=2,
                support_normal_over_limit_points=2,support_normal_over_limit_clamped_points=0,
                ambiguous_height_policy='error',height_outlier_policy='require_refinement')
            report.pop('ambiguous_height_acceptance',None)
            report.pop('ambiguous_fallback_accepted_points',None)
        (self.root/'batch_3axis.meta.json').write_text(json.dumps(metadata))
        paths=load_toolpaths(self.root)
        check_machine_flags(paths,check_support_backing=False)
        report=export_gcode(paths,self.root/'legacy-warning.gcode',MachineProfile(),check_support_backing=False)
        self.assertGreater(report['deposited_filament_mm'],0)
        with patch('utils.bambuExport.archive_destination',side_effect=RuntimeError('destination reached')):
            with self.assertRaisesRegex(RuntimeError,'destination reached'):
                export_a1_job(SimpleNamespace(output_file=self.root/'final.3mf'),self.root,self.root,self.root,None)

    def test_private_export_snapshot_repairs_heights_without_editing_original(self):
        from export_input_guard import snapshot,digest
        base=self.root;self.root=base/'source';self.root.mkdir()
        self.job()
        path=self.root/'10_0_3axis.txt';rows=np.loadtxt(path);rows[:,6]=[float('nan'),-1.]
        np.savetxt(path,rows);original=path.read_bytes()
        report=snapshot(self.root,base/'private')
        copied=base/'private/10_0_3axis.txt'
        np.testing.assert_allclose(np.loadtxt(copied)[:,6],.8)
        self.assertEqual(path.read_bytes(),original)
        self.assertEqual(digest(copied),report['files']['10_0_3axis.txt'])

    def test_loaded_unusable_numeric_heights_warn_and_export(self):
        from utils.projectedPipeline import load_toolpaths
        from utils.generalExport import export_gcode,MachineProfile
        self.job();path=self.root/'10_0_3axis.txt'
        rows=np.loadtxt(path);rows[:,6]=[float('nan'),0.];np.savetxt(path,rows)
        loaded=load_toolpaths(self.root)
        np.testing.assert_allclose(loaded[0]['height'],.8)
        output=self.root/'repaired.gcode'
        export_gcode(loaded,output,MachineProfile(),check_support_backing=False)
        self.assertNotRegex(output.read_text(),r'(?i)\b(?:nan|inf)\b')

    def test_invalid_actual_coordinates_still_rejected(self):
        from utils.projectedPipeline import load_toolpaths
        self.job();path=self.root/'10_0_3axis.txt'
        rows=np.loadtxt(path);rows[0,0]=float('nan');np.savetxt(path,rows)
        with self.assertRaisesRegex(ValueError,'Invalid x y z'):
            load_toolpaths(self.root)


if __name__=='__main__':unittest.main()
