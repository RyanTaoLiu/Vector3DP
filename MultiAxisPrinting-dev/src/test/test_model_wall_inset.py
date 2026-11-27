"""Dimensional wall compensation, hole handling and public worker plumbing."""
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from test_single_wall_attachment import BUNDLE, _write_obj, read_path
from batch_generate_projected_hybrid_paths import process_projected_hybrid_layer

sys.path.insert(0,str(BUNDLE))
import api


class ModelWallInsetTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.source=self.root/'2_0.obj'
        _write_obj(self.source,np.array([[0.,1,0],[20,1,0],[20,1,16],[0,1,16]]),np.array([[0,2,1],[0,3,2]]))
        cfg=json.loads((BUNDLE/'configs/projected.example.json').read_text())['hybrid_contours']
        parameters=inspect.signature(process_projected_hybrid_layer).parameters
        self.base={k:v for k,v in cfg.items() if k in parameters}
        self.base.update(parallel_spacing=.5,parallel_resample_spacing=.5,boundary_count=2,axis_mode='fixed',axis='x')

    def plan(self,name,**kwargs):
        out=self.root/name;out.mkdir()
        return process_projected_hybrid_layer(self.source,out,**dict(self.base,**kwargs))

    def test_dense_sparse_and_solid_keep_overlap_after_all_walls_shift(self):
        for mode in ('dense','sparse','solid'):
            path,m=self.plan(mode,planar_infill=dict(enabled=mode!='dense',solid=mode=='solid',
                model_half_width_inset=True,wall_attachment_overlap=.1,density=.35,angle_degrees=0))
            p,w,t,b=read_path(path,m)
            wall=p[t=='boundary_loop'][:,[0,2]]
            near=np.minimum.reduce((wall[:,0],20-wall[:,0],wall[:,1],16-wall[:,1]))
            np.testing.assert_allclose(np.unique(np.round(near,7)),[.25,.75])
            fill=np.array([x in ('inner_raster','sparse_infill','solid_infill') for x in t])
            ends=p[fill][:,[0,2]]
            near=np.minimum.reduce((ends[:,0],20-ends[:,0],ends[:,1],16-ends[:,1]))
            self.assertAlmostEqual(float(near.min()),1.15,places=6)
            self.assertTrue(m['model_half_width_inset']);self.assertEqual(m['outer_contour_center_offset'],.25)

    def test_disabled_is_identical_to_legacy_and_raster_only_is_unchanged(self):
        for contours in (0,2):
            results=[]
            for label,value in (('absent',None),('off',False),('on',True)):
                controls=dict(enabled=False,wall_attachment_overlap=.1)
                if value is not None:controls['model_half_width_inset']=value
                path,m=self.plan(f'{contours}_{label}',boundary_count=contours,planar_infill=controls)
                results.append(read_path(path,m)[:3])
            for a,b in zip(results[0],results[1]):np.testing.assert_array_equal(a,b)
            if not contours:
                for a,b in zip(results[0],results[2]):np.testing.assert_array_equal(a,b)

    def test_hole_expands_into_material_and_connectors_remain_inside_inset(self):
        vertices=np.array([[x,1+.03*x,z] for z in range(17) for x in range(21)],float);faces=[]
        for z in range(16):
            for x in range(20):
                if 8<=x<12 and 6<=z<10:continue
                a=z*21+x;faces.extend([[a,a+22,a+1],[a,a+21,a+22]])
        _write_obj(self.source,vertices,np.asarray(faces))
        material=Polygon([(0,0),(20,0),(20,16),(0,16)],holes=[[(8,6),(12,6),(12,10),(8,10)]])
        path,m=self.plan('hole',boundary_count=1,disable_parallel=True,planar_infill=dict(model_half_width_inset=True))
        p,w,t,b=read_path(path,m);p=p[:,[0,2]]
        allowed=material.buffer(-.25).buffer(1e-7)
        for i in range(1,len(p)):
            if i not in b:self.assertTrue(allowed.covers(LineString(p[i-1:i+1])))
        hole=Polygon([(8,6),(12,6),(12,10),(8,10)])
        # GEOS represents circular offset corners by chords (sub-micron error).
        clearance=min(hole.distance(Point(v)) for v in p)
        self.assertGreater(clearance,.249);self.assertLessEqual(clearance,.2500001)
        self.assertTrue(any(np.isclose(p[:,0],7.75)))

    def test_option_rejects_nonboolean_and_narrow_patch_disappears_cleanly(self):
        with self.assertRaisesRegex(ValueError,'boolean'):
            self.plan('bad',planar_infill=dict(model_half_width_inset='false'))
        _write_obj(self.source,np.array([[0.,1,0],[.4,1,0],[.4,1,5],[0,1,5]]),np.array([[0,2,1],[0,3,2]]))
        path,m=self.plan('narrow',boundary_count=1,disable_parallel=True,planar_infill=dict(model_half_width_inset=True))
        self.assertEqual(m['path_point_count'],0)

    def test_seam_trimming_does_not_backtrack_over_short_corner_edges(self):
        from test_hybrid_contours import open_closed_loop_with_half_width
        # The closing arc contains several edges shorter than the .125 trim.
        loop=np.array([[0.,0,0],[2,0,0],[2,0,2],[0,0,2],[0,0,.2],[0,0,.1],[0,0,.05],[0,0,0]])
        opened=open_closed_loop_with_half_width(loop,0,split_width=.5,tolerance=1e-8)
        self.assertAlmostEqual(np.linalg.norm(np.diff(opened,axis=0),axis=1).sum(),7.75)
        self.assertGreaterEqual(float(opened[opened[:,0]==0,2].min()),.125)

    def test_public_serial_spawn_and_combined_routes_forward_option(self):
        inputs=self.root/'inputs';inputs.mkdir()
        vertices=np.array([[0.,.2,0],[20,.2,0],[20,.2,16],[0,.2,16]])
        faces=np.array([[0,2,1],[0,3,2]])
        for main in range(2):
            v=vertices.copy();v[:,1]+=.2*main
            _write_obj(inputs/f'{main}_0.obj',v,faces)
        paired=self.root/'paired';paired.mkdir()
        (paired/'model_layers').mkdir();(paired/'support_layers').mkdir()
        manifests={'model':[],'support':[]}
        for main in range(2):
            for part in manifests:
                v=vertices.copy();v[:,1]+=.2*main
                if part=='support':v[:,0]+=30
                _write_obj(paired/f'{part}_layers/{main}_0.obj',v,faces)
                manifests[part].append(dict(file=f'{main}_0.obj',layer_scalar=.2+.2*main))
        for part,rows in manifests.items():(paired/f'{part}_layer_manifest.json').write_text(json.dumps(rows))
        (paired/'compatible_export.json').write_text('{}')
        for pipeline,workers in (('projected',1),('projected',2),('support-model',2)):
            name=f'{pipeline}_{workers}';out=self.root/name
            overrides={'hybrid_contours.model_half_width_inset':True,'hybrid_contours.infill_wall_overlap':.1,
                'hybrid_contours.planar_infill.solid_base_main_layers':0,'hybrid_contours.planar_infill.solid_top_main_layers':0,
                'hybrid_contours.top_layer_classifier.enabled':False,'hybrid_contours.top_layer_overrides.enabled':False,
                'short_fragment_filter.enabled':False,'heights_3axis.support_validation.enabled':False,
                'support_paths.regular.contour_count':1}
            cfg=api.create_config(self.root/f'{name}.json',pipeline=pipeline,output_root=out,input_surfaces=inputs,
                export_root=paired,model_pattern='sparse',layer_workers=workers,overrides=overrides)
            result=api.run_config(cfg)
            meta=json.loads((out/'toolpaths/batch_paths.meta.json').read_text())
            for row in meta['layers']:
                if pipeline=='support-model' and row.get('part')=='support':continue
                if row.get('layer_role','').startswith('support'):continue
                self.assertTrue(row['model_half_width_inset'])
                self.assertEqual(row['outer_contour_center_offset'],.25)
            self.assertEqual(result.returncode,0)

    def test_both_menu_actions_expose_and_save_the_option(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import pyvista as pv
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from algorithms.toolpathGeneration import projectedToolpaths as menu
        paired=self.root/'gui_paired';paired.mkdir()
        for name,data in (('compatible_export',{}),('model_layer_manifest',[]),
                ('support_layer_manifest',[dict(role_classification='connected_patch_endpoint_proximity_v1')])):
            (paired/f'{name}.json').write_text(json.dumps(data))
        for cls in (menu.ProjectedToolpaths,menu.ProjectedModelSupportToolpaths):
            self.assertFalse(cls.Parameters().model_half_width_inset)
            self.assertIn('Inset model walls',cls.Parameters.model_json_schema()['properties']['model_half_width_inset']['title'])
            params=cls.Parameters(model_half_width_inset=True,output_folder=self.root,compatible_folder=paired)
            result=dict(outputs=dict(heights=str(self.root)),report_file=str(self.root/'report.json'))
            with patch.object(menu,'default_pipeline_python',return_value=sys.executable), \
                    patch.object(menu,'run_cli',return_value=result) as cli, \
                    patch.object(menu,'export_layers'),patch.object(menu,'load_toolpaths',return_value=pv.MultiBlock()), \
                    patch('utils.supportWorkflow.paired_geometry_metadata',return_value=dict(contact_gap=.4)):
                action=cls()
                if cls is menu.ProjectedToolpaths:
                    action.run(params,mesh=SimpleNamespace(pv_mesh=pv.MultiBlock()))
                else:action._run_once(params)
                init=next(call.args for call in cli.call_args_list if call.args[2]=='init-config')
                self.assertIn('hybrid_contours.model_half_width_inset=true',init)


if __name__=='__main__':unittest.main()
