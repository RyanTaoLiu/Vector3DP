"""Disconnected layers export with scratch disabled and legacy metadata intact."""
import inspect,json,os,shutil,sys,unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
import numpy as np

PACKAGE=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(PACKAGE/'external_projected_pipeline/runtime'))
from export_input_guard import snapshot,verify_snapshot
from surface_hatch_metric import layer_surface_spacings
from surface_metric_source import retained_metric_source


@unittest.skipUnless(os.environ.get('CLEANUP_JOB_DIR'),'Use tracked export-source validation')
class ExportMetricSourceTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(os.environ['CLEANUP_JOB_DIR'])/'fixtures'/uuid4().hex
        self.root.mkdir(parents=True)

    def obj(self,path,*,stacked=False):
        path.parent.mkdir(parents=True,exist_ok=True)
        vertices=[];faces=[]
        for i in range(2):
            x=0 if stacked else 8*i
            points=np.array([[x,0,0],[x+4,0,0],[x+4,0,4],[x,0,4]],float)
            points[:,1]=.2 if i==0 or not stacked else 1.2+.5*points[:,2]
            offset=len(vertices);vertices.extend(points);faces.extend([[offset,offset+1,offset+2],[offset,offset+2,offset+3]])
        with path.open('w') as stream:
            np.savetxt(stream,np.array(vertices),fmt='v %.17g %.17g %.17g')
            np.savetxt(stream,np.array(faces)+1,fmt='f %d %d %d')
        return path

    def job(self,*,legacy=True):
        import connected_patch_planner as connected
        from batch_generate_projected_hybrid_paths import process_projected_hybrid_layer
        source=self.obj(self.root/'input_layers/0_0.obj')
        paths=self.root/'paths';paths.mkdir()
        config=json.loads((PACKAGE/'external_projected_pipeline/configs/projected.example.json').read_text())['hybrid_contours']
        parameters=inspect.signature(process_projected_hybrid_layer).parameters
        options={key:value for key,value in config.items() if key in parameters}
        options.setdefault('parallel_spacing',None);options.setdefault('parallel_resample_spacing',None)
        with patch.dict(os.environ,{'PROJECTED_KEEP_PATCH_ARTIFACTS':'0'}),patch.object(connected,'_write_obj',side_effect=AssertionError('Patch scratch OBJ written')):
            path,meta=process_projected_hybrid_layer(source,paths,**options)
        self.assertFalse((paths/'patches').exists())
        self.assertEqual(meta['surface_metric_mesh'],str(source.resolve()))
        self.assertEqual(meta['surface_metric_components'],'connected_regions')
        heights=self.root/'heights';heights.mkdir()
        rows=np.loadtxt(path,ndmin=2);rows=np.column_stack((rows,np.full(len(rows),.2)))
        np.savetxt(heights/'0_0_3axis.txt',rows)
        for name in ('width_profile_file','path_tag_file','path_break_file'):
            if meta.get(name):shutil.copy2(paths/meta[name],heights/meta[name])
        rawrow=dict(meta,layer_main=0,layer_sub=0,source_mesh=source.name,part='model')
        if legacy:
            rawrow['surface_metric_mesh']=str(paths/'patches/0_0/0000/input/0_0.obj')
            rawrow.pop('surface_metric_components')
        layer=dict(layer_main=0,layer_sub=0,source_mesh=source.name,part='model',material_index=0,
            output_path_file='0_0_3axis.txt',path_point_count=len(rows),
            **{name:meta.get(name) for name in ('width_profile_file','path_tag_file','path_break_file')})
        metadata=dict(width=.5,input_mesh_dir=str(source.parent),output_dir=str(heights),
            support_validation=dict(nominal_layer_height=.2),layers=[layer],
            source_path_metadata=dict(width=.5,input_dir=str(source.parent),layers=[rawrow]))
        (heights/'batch_3axis.meta.json').write_text(json.dumps(metadata))
        return heights,source

    def test_new_memory_only_planner_and_legacy_snapshot_use_retained_geometry(self):
        heights,source=self.job()
        original=(heights/'batch_3axis.meta.json').read_bytes()
        frozen=self.root/'frozen';snapshot(heights,frozen);verify_snapshot(frozen)
        metadata=json.loads((frozen/'batch_3axis.meta.json').read_text());layer=metadata['layers'][0]
        self.assertEqual(Path(layer['surface_metric_mesh']).read_bytes(),source.read_bytes())
        self.assertIn('surface_metric_source_recovery',layer)
        self.assertEqual(layer['surface_metric_components'],'connected_regions')
        self.assertEqual((heights/'batch_3axis.meta.json').read_bytes(),original)

    def test_overlapping_disconnected_charts_get_their_own_hatch_metric(self):
        source=self.obj(self.root/'0_0.obj',stacked=True)
        rows=np.array([[1,.2,2,0,1,0,.2],[3,.2,2,0,1,0,.2],
                       [1,2.2,2,0,1,0,.2],[3,2.2,2,0,1,0,.2]])
        layer=dict(surface_metric_mesh=str(source),surface_metric_components='connected_regions',surface_hatch_directions={'inner_raster':[1,0]})
        spacing,report=layer_surface_spacings(rows,np.full(4,.4),np.array(['inner_raster']*4),[2],layer,{})
        np.testing.assert_allclose(spacing,[.4,0,.4*np.sqrt(1.25)],rtol=1e-7)
        self.assertEqual(report['source_chart_count'],2)
        self.assertEqual(report['qualified_segments'],2)

    def test_missing_real_mesh_is_not_silently_replaced(self):
        source=self.obj(self.root/'input/0_0.obj')
        layer=dict(layer_main=0,layer_sub=0,source_mesh=source.name,surface_metric_mesh=str(self.root/'real-but-missing.obj'))
        with self.assertRaises(FileNotFoundError):retained_metric_source(layer,dict(input_mesh_dir=str(source.parent)))

    def test_no_metric_source_does_not_enable_a_new_correction(self):
        source=self.obj(self.root/'input/0_0.obj')
        self.assertEqual(retained_metric_source(dict(source_mesh=source.name),dict(input_mesh_dir=str(source.parent))),(None,None))

    def test_omitted_degenerate_chart_does_not_break_export_metric(self):
        source=self.obj(self.root/'0_0.obj',stacked=True)
        with source.open('a') as stream:
            stream.write('v 20 0 0\nv 20 1 0\nv 20 0 1\nf 9 10 11\n')
        rows=np.array([[1,.2,2,0,1,0,.2],[3,.2,2,0,1,0,.2],
                       [1,2.2,2,0,1,0,.2],[3,2.2,2,0,1,0,.2]])
        # Chart indices follow the same PyVista component order as planning.
        from connected_patch_planner import surface_components
        from mesh_distance_workflow import load_obj_mesh
        charts=list(surface_components(*load_obj_mesh(source)))
        keep=[i for i,(v,f) in enumerate(charts) if np.ptp(v[:,0])>0]
        layer=dict(surface_metric_mesh=str(source),surface_metric_components='connected_regions',
                   surface_metric_chart_indices=keep,surface_hatch_directions={'inner_raster':[1,0]})
        spacing,report=layer_surface_spacings(rows,np.full(4,.4),np.array(['inner_raster']*4),[2],layer,{})
        np.testing.assert_allclose(spacing,[.4,0,.4*np.sqrt(1.25)],rtol=1e-7)
        self.assertEqual(report['source_chart_count'],2)

    def test_retained_scratch_reference_also_uses_the_complete_layer(self):
        source=self.obj(self.root/'input/0_0.obj')
        scratch=self.obj(self.root/'paths/patches/0_0/0000/input/0_0.obj')
        layer=dict(layer_main=0,layer_sub=0,source_mesh=source.name,surface_metric_mesh=str(scratch))
        resolved,recovery=retained_metric_source(layer,dict(input_mesh_dir=str(source.parent)))
        self.assertEqual(resolved,source)
        self.assertTrue(recovery['reference_existed'])
        self.assertEqual(layer['surface_metric_components'],'connected_regions')

    def test_legacy_layer_exports_through_a_real_a1_3mf(self):
        heights,_=self.job()
        from algorithms.toolpathExport.bambuA1 import BambuA1Export,_BUNDLE,_A1
        from utils.bambuExport import export_a1_job
        import zipfile
        output=self.root/'out/A1_disconnected.gcode.3mf';output.parent.mkdir()
        params=BambuA1Export.Parameters(output_file=output,model_width_from_spacing=True)
        job=export_a1_job(params,heights,_BUNDLE,_A1,sys.executable)
        self.assertTrue(output.is_file())
        with zipfile.ZipFile(output) as archive:
            self.assertIsNone(archive.testzip())
            self.assertIn(b'assembled layer path body start',archive.read('Metadata/plate_1.gcode'))

if __name__=='__main__':unittest.main()
