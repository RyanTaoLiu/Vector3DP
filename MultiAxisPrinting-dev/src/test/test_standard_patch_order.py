"""One planned schedule for viewer, point exchange, Cartesian and A1 exports."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'external_projected_pipeline/runtime'),str(ROOT/'standalone_bambu_layer_slicer/common')]
from toolpath_order import plan_layers,ordered_layers,finalize_job,write_bare_order
from utils.projectedPipeline import load_toolpaths
from utils.generalExport import export_gcode,export_points,MachineProfile
from machine_gcode_export import LayerKey,emit_bare_export
from assemble_layer_paths import discover_snippets


def fixture(root):
    rows=[]
    for sub,x in enumerate((0.,60.,3.)):
        name=f'0_{sub}_3axis.txt'
        np.savetxt(root/name,[[x,.2,-10,0,1,0,.2],[x+1,.2,-10,0,1,0,.2]])
        rows.append(dict(layer_main=0,layer_sub=sub,scalar=0.,part='model',path_role='boundary_loop',
            output_path_file=name,path_file=name,source_mesh=f'0_{sub}.obj',path_point_count=2))
    return dict(width=.5,layers=rows,support_validation={})


class StandardPatchOrderTests(TestCase):
    def test_order_is_planned_once_and_all_geometry_exports_follow_it(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);meta=fixture(root);layers,report=plan_layers(root,meta)
            self.assertEqual([r['layer_sub'] for r in layers],[0,2,1])
            self.assertEqual(report['reordered_groups'],1)
            meta.update(layers=layers,toolpath_ordering=report)
            (root/'batch_3axis.meta.json').write_text(json.dumps(meta))
            data=load_toolpaths(root)
            self.assertEqual(list(data.keys()),['0_0','0_2','0_1'])
            out=root/'print.gcode';r=export_gcode(data,out,MachineProfile())
            self.assertFalse(r['patch_ordering']['reordered_by_exporter'])
            starts=[float(s.split()[1][1:]) for s in out.read_text().splitlines() if s.startswith('G0 X')]
            self.assertEqual(starts,[0,3,60])
            exported=export_points(data,root/'points',False)
            self.assertEqual([r['source'] for r in exported['paths']],['/0_0','/0_2','/0_1'])

    def test_original_order_is_available_and_old_export_option_is_ignored(self):
        with TemporaryDirectory() as tmp:
            meta=fixture(Path(tmp));layers,_=plan_layers(tmp,meta,False)
            self.assertEqual([r['layer_sub'] for r in layers],[0,1,2])
            self.assertNotIn('order_nearby_patches',MachineProfile.model_fields)
            self.assertEqual(MachineProfile.model_validate({'order_nearby_patches':True}).travel_strategy,'Printed height')

    def test_saved_order_rejects_partial_duplicate_and_dependency_crossings(self):
        rows=[dict(layer_main=0,layer_sub=0,toolpath_order=0),dict(layer_main=1,layer_sub=0,toolpath_order=1)]
        for ranks in ((0,0),(1,0),(0,None)):
            bad=[dict(r,toolpath_order=v) for r,v in zip(rows,ranks)]
            with self.subTest(ranks=ranks),self.assertRaises(ValueError):ordered_layers(bad)

    def test_scalar_part_base_and_hatch_order_remain_locked(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);meta=fixture(root)
            for row in meta['layers']:row['scalar']=float(row['layer_sub'])
            self.assertEqual([r['layer_sub'] for r in plan_layers(root,meta)[0]],[0,1,2])
            for row in meta['layers']:row['scalar']=0.;row['is_planar_base_layer']=True
            self.assertEqual([r['layer_sub'] for r in plan_layers(root,meta)[0]],[0,1,2])
            for row in meta['layers']:row['is_planar_base_layer']=False
            meta['layers'][1]['path_tag_values']=['support_backing_repair']
            self.assertEqual([r['layer_sub'] for r in plan_layers(root,meta)[0]],[0,1,2])

    def test_standard_finalization_persists_same_rank_in_raw_and_height_jobs(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);height=root/'heights';raw=root/'paths';height.mkdir();raw.mkdir()
            meta=fixture(height)
            (height/'batch_3axis.meta.json').write_text(json.dumps(meta))
            (raw/'batch_paths.meta.json').write_text(json.dumps(meta))
            config=root/'config.json';config.write_text(json.dumps(dict(paths=dict(heights='heights',toolpaths='paths'))))
            report=finalize_job(config)
            a=json.loads((height/'batch_3axis.meta.json').read_text());b=json.loads((raw/'batch_paths.meta.json').read_text())
            self.assertEqual([r['layer_sub'] for r in a['layers']],[0,2,1])
            self.assertEqual(a['toolpath_ordering'],b['toolpath_ordering'])
            self.assertEqual(report['schema'],'map.toolpath-order.v1')

    def test_actual_bare_export_and_a1_assembly_follow_the_standard_sequence(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);meta=fixture(root);meta['layers'],report=plan_layers(root,meta)
            (root/'batch_3axis.meta.json').write_text(json.dumps(meta))
            out=root/'bare'
            emit_bare_export(root,out,machine_dir=ROOT/'external_projected_pipeline/machines',machine_name='example_machine',
                start_main=0,end_main=0,travel_feedrate=9000,print_feedrate=1800,path_start_slowdown_fraction=0,
                path_start_feedrate_scale=1,first_layer_extrusion_scale=1,first_layer_count=0,
                first_layer_print_feedrate=None,include_material_index_in_name=False,layer_workers=1)
            snippets=discover_snippets(out,dict(single_material_default_material=0,material_to_tool={'0':0}))
            self.assertEqual([s.sub_index for s in snippets],[0,2,1])
            schedule=json.loads((out/'toolpath_order.json').read_text())
            schedule['layers'].pop();(out/'toolpath_order.json').write_text(json.dumps(schedule))
            with self.assertRaisesRegex(ValueError,'do not match'):discover_snippets(out,dict(single_material_default_material=0,material_to_tool={'0':0}))

    def test_disconnected_internal_patch_arrays_are_ordered_before_export(self):
        from connected_patch_planner import plan_connected_patches
        triangles=[(np.array([[x,0,0],[x+1,0,0],[x,0,1]],float),np.array([[0,1,2]])) for x in (0,60,3)]
        def planner(mesh_path,output_dir,*,_mesh_arrays=None,_path_arrays=None,_write_artifacts=True):
            x=float(_mesh_arrays[0][0,0]);points=np.array([[x,.2,-10,0,1,0],[x+1,.2,-10,0,1,0]])
            _path_arrays.update(rows=points,widths=np.full(2,.5),tags=np.array(['boundary_loop']*2),breaks=[])
            return output_dir/(mesh_path.stem+'.txt'),dict(path_file=mesh_path.stem+'.txt',path_point_count=2)
        for enabled,expected in [('1',[0,3,60]),('0',[0,60,3])]:
            with self.subTest(enabled=enabled),TemporaryDirectory() as tmp:
                root=Path(tmp);source=root/'0_0.obj';source.write_text('v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\n')
                out=root/'out';out.mkdir()
                with patch('connected_patch_planner.surface_components',return_value=iter(triangles)),patch.dict('os.environ',{'MAP_ORDER_PATCHES':enabled,'PROJECTED_KEEP_PATCH_ARTIFACTS':'0'}):
                    path,meta=plan_connected_patches(planner)(source,out)
                points=np.loadtxt(path)
                self.assertEqual(points[::2,0].tolist(),expected)
                self.assertEqual((out/meta['path_break_file']).read_text(),'2\n4\n')

    def test_model_only_worker_saves_the_plan_before_interface_reload(self):
        from external_projected_pipeline.api import create_config,run_config
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'surfaces';source.mkdir()
            for sub,x in enumerate((0.,60.,10.)):
                (source/f'0_{sub}.obj').write_text(f'v {x} 0.2 -10\nv {x+4} 0.2 -10\nv {x+4} 0.2 -14\nv {x} 0.2 -14\nf 1 2 3\nf 1 3 4\n')
            config=root/'config.json'
            create_config(config,input_surfaces=source,output_root=root/'outputs',model_pattern='contours',
                          spacing=.5,resample_spacing=.5,boundary_count=1,layer_workers=1)
            run=run_config(config)
            self.assertEqual(run.returncode,0)
            meta=json.loads((Path(run.outputs['heights'])/'batch_3axis.meta.json').read_text())
            self.assertEqual([r['layer_sub'] for r in ordered_layers(meta)],[0,2,1])
            self.assertEqual(list(load_toolpaths(run.outputs['heights']).keys()),['0_0','0_2','0_1'])
