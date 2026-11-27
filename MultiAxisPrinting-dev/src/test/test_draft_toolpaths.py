"""Real paths-only runs, checkpoint fidelity and machine-export rejection."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json,sys,time,unittest
from unittest.mock import patch
import numpy as np
import pyvista as pv
from PyQt5.QtWidgets import QApplication

PACKAGE=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(PACKAGE/'external_projected_pipeline'),str(PACKAGE/'external_projected_pipeline/runtime')]
import api
from draft_toolpaths import write_draft,validate_outputs,enabled
from height_warning_policy import check_draft_paths,check_height_outliers
from utils.projectedPipeline import load_toolpaths
from utils.generalExport import check_machine_flags,export_points
from utils.bambuExport import export_a1_job
from algorithms.toolpathExport.bambuA1 import BambuA1Export
from algorithms.toolpathGeneration.projectedToolpaths import ProjectedToolpaths,ProjectedModelSupportToolpaths,configure_surface_workflow
from algorithms.algorithmWidget import AlgorithmWidget
from components.meshView.meshTreeModel import MeshTreeModel
from components.dataManager.projectIO import save_project,read_project,export_bundle,import_bundle
from utils.meshType import meshType
from test_toolpath_job_defaults import Model
from test_paired_surface_toolpaths import fixture

APP=QApplication.instance() or QApplication([])


def small_draft(folder):
    folder.mkdir()
    np.savetxt(folder/'0_0.txt',[[0,.2,0,0,1,0],[1,.2,0,0,1,0],[3,.2,0,0,1,0],[4,.2,0,0,1,0]])
    np.savetxt(folder/'0_0.widths.txt',[.5]*4)
    (folder/'0_0.breaks.txt').write_text('2\n')
    (folder/'0_0.tags.txt').write_text('0 4 outer_boundary\n')
    write_draft(folder,dict(width=.5,layers=[dict(layer_main=0,layer_sub=0,part='model',path_point_count=4,
        path_file='0_0.txt',width_profile_file='0_0.widths.txt',path_break_file='0_0.breaks.txt',path_tag_file='0_0.tags.txt')]))
    return folder


class DraftToolpathTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def test_settings_default_persist_and_dialog_disables_only_skipped_controls(self):
        for action in (ProjectedToolpaths,ProjectedModelSupportToolpaths):
            with self.subTest(action=action.__name__):
                self.assertEqual(action.Parameters().generation_mode,'Paths and heights')
                draft=action.Parameters(generation_mode='Draft: paths only')
                self.assertEqual(action.Parameters.model_validate_json(draft.model_dump_json()).generation_mode,draft.generation_mode)
                widget=AlgorithmWidget(action,model=Model());self.addCleanup(widget.close)
                widget.param_root.child('planning_approach').setValue('Projected')
                widget.param_root.child('tool_motion').setValue('Fixed-axis')
                field=widget.param_root.child('generation_mode');field.setValue('Draft: paths only')
                self.assertFalse(widget.param_root.child('max_height').opts.get('enabled',True))
                self.assertIn('not evaluated',widget.intro.text())
                field.setValue('Paths and heights')
                self.assertTrue(widget.param_root.child('max_height').opts.get('enabled',True))
                self.assertTrue(widget.param_root.child('previous_main_window').opts.get('enabled',True))
        config=self.root/'config.json';config.write_text('{}')
        configure_surface_workflow(config,ProjectedToolpaths.Parameters(generation_mode='Draft: paths only'))
        self.assertTrue(json.loads(config.read_text())['draft_paths_only'])

    def test_loaded_draft_has_normals_roles_travel_and_no_fake_height(self):
        folder=small_draft(self.root/'draft');blocks=load_toolpaths(folder)
        for item in (blocks,blocks[0]):
            self.assertEqual(item.field_data['draft_paths_only'][0],1)
            self.assertEqual(item.field_data['machine_export_supported'][0],0)
            self.assertEqual(item.field_data['height_status'][0],'not_evaluated')
            self.assertEqual(item.field_data['height_validation_checked'][0],0)
        self.assertNotIn('height',blocks[0].point_data)
        self.assertEqual(blocks.field_data['tool_motion'][0],'fixed_axis')
        with self.assertRaisesRegex(ValueError,'Draft paths'):
            BambuA1Export().run(BambuA1Export.Parameters(),mesh=SimpleNamespace(pv_mesh=blocks))
        np.testing.assert_array_equal(blocks[0].lines,[2,0,1,2,2,3])
        np.testing.assert_allclose(blocks[0].point_data['Normals'],[[0,0,1]]*4)
        self.assertIn('path_role',blocks[0].cell_data)
        output=self.root/'points';export_points(blocks,output)
        self.assertFalse(json.loads((output/'manifest.json').read_text())['machine_program'])

    def test_all_machine_entrypoints_reject_draft_even_with_old_height_metadata(self):
        folder=small_draft(self.root/'draft')
        (folder/'batch_3axis.meta.json').write_text(json.dumps({'layers':[]}))
        for operation in (lambda:api.export_bare(folder,self.root/'machine'),
                          lambda:export_a1_job(SimpleNamespace(),folder,PACKAGE/'external_projected_pipeline',PACKAGE/'standalone_bambu_layer_slicer',sys.executable),
                          lambda:check_draft_paths(folder),
                          lambda:check_height_outliers({'source_path_metadata':{'draft_paths_only':True}})):
            with self.assertRaisesRegex(ValueError,'Draft paths'):operation()
        from machine_gcode_export import load_batch_metadata
        with self.assertRaisesRegex(ValueError,'Draft paths'):load_batch_metadata(folder)
        with self.assertRaisesRegex(ValueError,'unambiguous'):load_toolpaths(folder)

    def test_checkpoint_and_portable_bundle_keep_individual_patch_guard(self):
        blocks=load_toolpaths(small_draft(self.root/'draft'))
        model=MeshTreeModel();model.add_mesh(blocks,'Draft',meshType.MULTIBLOCK)
        model.algorithm_settings={'ProjectedToolpaths':ProjectedToolpaths.Parameters(generation_mode='Draft: paths only').model_dump(mode='json')}
        project=self.root/'saved.mapproj';save_project(model,project)
        loaded=read_project(project);self.assertEqual(loaded['algorithm_settings']['ProjectedToolpaths']['generation_mode'],'Draft: paths only')
        for item in (loaded['scene'][0]['data'],loaded['scene'][0]['data'][0]):
            with self.assertRaisesRegex(ValueError,'Draft paths'):check_machine_flags(item)
        archive=self.root/'portable.zip';export_bundle(model,archive)
        imported=import_bundle(archive,self.root/'imported');restored=read_project(imported)['scene'][0]['data']
        for item in (restored,restored[0]):
            with self.assertRaisesRegex(ValueError,'Draft paths'):check_machine_flags(item)

    def test_fresh_output_and_boolean_guards_preserve_previous_files(self):
        config={'paths':{'toolpaths':'paths','heights':'heights'},'draft_paths_only':True}
        folder=self.root/'heights';folder.mkdir();old=folder/'old.txt';old.write_text('preserve')
        with self.assertRaisesRegex(ValueError,'fresh'):validate_outputs(config,self.root)
        self.assertEqual(old.read_text(),'preserve')
        for value in ('true',1,None):
            with self.assertRaisesRegex(ValueError,'boolean'):enabled({'draft_paths_only':value})
        self.assertFalse(enabled({}))

    def test_real_model_projected_paths_match_full_generation(self):
        inputs=self.root/'inputs';inputs.mkdir()
        for index,height in enumerate((.2,.4)):
            pv.Plane(center=(0,height,0),direction=(0,1,0),i_size=4,j_size=4,i_resolution=5,j_resolution=5).triangulate().save(inputs/f'{index}_0.obj')
        runs={}
        for name,draft in [('full',False),('draft',True)]:
            config=api.create_config(self.root/f'{name}.json',input_surfaces=inputs,output_root=self.root/name,
                boundary_count=1,layer_workers=1,overrides={'draft_paths_only':draft,'execution.native_threads_per_worker':1})
            result=api.run_config(config);runs[name]=result
            if draft:
                self.assertNotIn('heights',result.outputs)
                self.assertFalse(list((self.root/name/'heights').glob('*.txt')))
                self.assertTrue(load_toolpaths(result.outputs['draft_paths'])[0].n_cells)
            else:self.assertTrue((Path(result.outputs['heights'])/'batch_3axis.meta.json').is_file())
        for stem in ('0_0','1_0'):
            for suffix in ('.txt','.widths.txt','.tags.txt','.breaks.txt'):
                a,b=[Path(runs[mode].outputs['toolpaths'])/(stem+suffix) for mode in ('full','draft')]
                self.assertEqual(a.exists(),b.exists())
                if a.exists():self.assertEqual(a.read_bytes(),b.read_bytes())

    def test_real_paired_draft_retains_both_parts_and_skips_backing_and_heights(self):
        source=fixture(self.root/'paired')
        config=api.create_config(self.root/'paired.json',pipeline='support-model',export_root=source,output_root=self.root/'out',
            boundary_count=1,layer_workers=1,overrides={'draft_paths_only':True,'support_paths.hole_repair.enabled':False,
                'support_paths.backing_check.enabled':True,'support_paths.backing_repair.enabled':True,'execution.native_threads_per_worker':1})
        result=api.run_config(config);folder=Path(result.outputs['draft_paths'])
        meta=json.loads((folder/'draft_paths.meta.json').read_text());self.assertEqual({r['part'] for r in meta['layers']},{'model','support'})
        self.assertEqual(meta['support_backing']['status'],'not_evaluated')
        self.assertFalse((folder/'height_references').exists());self.assertFalse(list((self.root/'out/heights').glob('*')))
        blocks=load_toolpaths(folder);self.assertEqual(len(blocks),5)

    def test_real_gui_action_config_worker_and_loader_use_draft(self):
        layers=pv.MultiBlock({f'{i}_0':pv.Plane(center=(0,0,z),i_size=4,j_size=4,i_resolution=3,j_resolution=3).triangulate()
                             for i,z in enumerate((.2,.4))})
        params=ProjectedToolpaths.Parameters(generation_mode='Draft: paths only',planning_approach='Projected',
            boundary_count=1,layer_workers=1,output_folder=self.root/'jobs',
            model_solid=self.root/'height_only_source_not_needed.vtu')
        blocks=ProjectedToolpaths().run(params,mesh=SimpleNamespace(pv_mesh=layers))
        self.assertTrue(blocks.field_data['draft_paths_only'][0])
        self.assertNotIn('height',blocks[0].point_data)

    def test_real_surface_draft_never_calls_height_job(self):
        import surface_field_pipeline as surface
        inputs=self.root/'inputs';inputs.mkdir()
        for index,height in enumerate((.2,.4)):
            pv.Plane(center=(0,height,0),direction=(0,1,0),i_size=4,j_size=4,i_resolution=5,j_resolution=5).triangulate().save(inputs/f'{index}_0.obj')
        config=api.create_config(self.root/'surface.json',input_surfaces=inputs,output_root=self.root/'out',boundary_count=1,layer_workers=1,
            overrides={'draft_paths_only':True,'planning_approach':'surface_field','tool_motion':'layer_normal','height_mode':'5axis',
                'surface_field.normal_orientation':'mesh_winding','surface_field.infill_backend':'vector_heat_stripe'})
        with patch.object(surface,'height_job',side_effect=AssertionError('Draft must not query heights')):
            meta=surface.run(config)
        self.assertTrue(meta['draft_paths_only']);self.assertFalse((self.root/'out/heights').exists())
        blocks=load_toolpaths(self.root/'out/toolpaths');self.assertEqual(len(blocks),2)
        self.assertEqual(blocks.field_data['tool_motion'][0],'layer_normal')


if __name__=='__main__':unittest.main()
