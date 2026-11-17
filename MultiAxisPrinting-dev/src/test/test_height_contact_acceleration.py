"""Exact contact-query reuse and one-write height processing regressions."""
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import igl

RUNTIME=Path(__file__).resolve().parents[3]/'external_projected_pipeline/runtime'
sys.path.insert(0,str(RUNTIME))
import batch_compute_manifest_support_heights as stage
from batch_compute_projected_nearest_heights import _compute_nearest_height_group
from contact_support_height import correct_contact_heights
import contact_support_height as contact
from extrusion_height import LayerKey,apply_axis_lift
from mesh_distance_workflow import load_obj_mesh


class CountedTree:
    def __init__(self,tree):self.tree=tree;self.distance_calls=0
    def squared_distance(self,*args):self.distance_calls+=1;return self.tree.squared_distance(*args)
    def intersect_ray_first(self,v,f,points,directions):
        hits=np.asarray(self.tree.intersect_ray_first(v,f,points,directions)[0]).reshape(-1)
        hits[::2]=-1  # Force the existing nearest-triangle edge recovery path.
        return hits,None,None


class HeightContactAccelerationTests(unittest.TestCase):
    def test_native_thread_budget_and_explicit_override(self):
        with patch.dict(os.environ,{},clear=True),patch.object(stage.os,'cpu_count',return_value=20):
            self.assertEqual(stage._height_native_thread_budget(10),2)
            self.assertEqual(stage._height_native_thread_budget(4),5)
            stage._initialize_height_worker(2)
            self.assertEqual(os.environ['IGL_NUM_THREADS'],'2')
            os.environ['IGL_NUM_THREADS']='7'
            self.assertEqual(stage._height_native_thread_budget(10),7)
            os.environ['IGL_NUM_THREADS']='invalid'
            self.assertEqual(stage._height_native_thread_budget(10),2)
        with patch.dict(os.environ,{},clear=True),patch.object(stage.os,'cpu_count',return_value=None):
            self.assertEqual(stage._height_native_thread_budget(10),1)

    def reference(self):
        v=np.array([[-5.,0.,-5.],[5.,0.,-5.],[5.,0.,5.],[-5.,0.,5.]])
        f=np.array([[0,1,2],[0,2,3]],np.int64);tree=igl.AABB();tree.init(v,f)
        return v,f,tree

    def config(self,mode='model_normal'):
        return dict(enabled=True,direction_mode=mode,gap=.3,max_query_distance=2.)

    def test_cached_queries_match_native_fallback_and_nearest_modes(self):
        v,f,tree=self.reference();x,z=np.meshgrid(np.linspace(-5,5,31),np.linspace(-5,5,31))
        rows=np.column_stack((x.ravel(),np.full(x.size,.5),z.ravel(),np.zeros(x.size),np.ones(x.size),np.zeros(x.size),np.full(x.size,.5)))
        squared,faces,_=tree.squared_distance(v,f,rows[:,:3]);queries=[(np.asarray(squared).reshape(-1),np.asarray(faces).reshape(-1))]
        for mode in ('model_normal','nearest'):
            for source,metadata in (({'part':'model'},{'part':'support','is_contact_layer':True}),
                    ({'part':'support','is_model_base_layer':True},{'part':'model'})):
                a,b=rows.copy(),rows.copy();ordinary=CountedTree(tree);cached=CountedTree(tree)
                expected=correct_contact_heights(a,[(v,f,metadata,ordinary)],self.config(mode),source_layer=source)
                actual=correct_contact_heights(b,[(v,f,metadata,cached)],self.config(mode),source_layer=source,nearest_queries=queries)
                np.testing.assert_array_equal(a,b);self.assertEqual(actual,expected)
                self.assertGreater(ordinary.distance_calls,0);self.assertEqual(cached.distance_calls,0)

    def test_cached_query_alignment_is_validated(self):
        v,f,tree=self.reference();rows=np.array([[0.,.5,0.,0.,1.,0.,.5]])
        with self.assertRaisesRegex(ValueError,'Cached contact queries'):
            correct_contact_heights(rows,[(v,f,{'part':'support'},tree)],self.config(),nearest_queries=[])

    def test_larger_ray_batches_preserve_edge_hits_and_reports(self):
        v,f,tree=self.reference();x=np.linspace(-5.,5.,70001)
        rows=np.column_stack((x,np.full(len(x),.5),x,np.zeros(len(x)),np.ones(len(x)),np.zeros(len(x)),np.full(len(x),.5)))
        refs=[(v,f,{'part':'support','is_contact_layer':True},tree)]
        a,b=rows.copy(),rows.copy()
        with patch.object(contact,'RAY_QUERY_BATCH_SIZE',16384):expected=correct_contact_heights(a,refs,self.config())
        with patch.object(contact,'RAY_QUERY_BATCH_SIZE',65536):actual=correct_contact_heights(b,refs,self.config())
        np.testing.assert_array_equal(a,b);self.assertEqual(actual,expected)

    def fixture(self,root,precise):
        inputs=root/'inputs';inputs.mkdir();v,f,_=self.reference();refs=[]
        for sub,metadata in enumerate((dict(part='model'),dict(part='support',is_contact_layer=True))):
            p=inputs/f'ref{sub}.obj'
            with p.open('w') as stream:
                np.savetxt(stream,v,fmt='v %.17g %.17g %.17g');np.savetxt(stream,f+1,fmt='f %d %d %d')
            refs.append((LayerKey(0,sub),p,metadata))
        sources=[dict(part='model'),dict(part='support',is_model_base_layer=True),dict(part='support'),
            dict(part='support',is_planar_base_layer=True,is_platform_layer=True,physical_height=.2),dict(part='model')]
        jobs=[]
        for index,source in enumerate(sources,1):
            key,mesh,meta=refs[1 if index in (1,5) else 0];p=inputs/f'{index}_0.txt'
            if index==5:p.write_bytes(b'')
            else:
                x=.12345678904999998 if precise else .125
                np.savetxt(p,[[x,.5,0.,0.,1.,0.]],fmt='%.17g')
            jobs.append(dict(key=LayerKey(index,0),path_path=p,source_layer=source,
                reference_items=[(key,mesh)],reference_metadata=[meta]))
        return jobs

    def legacy(self,jobs,target,config,kwargs):
        results=_compute_nearest_height_group(jobs,output_dir=target,**kwargs)
        for job,result in zip(jobs,results):
            source=job['source_layer'];path=result['output_path']
            if source.get('is_planar_base_layer'):
                thickness=float(source['physical_height'])-kwargs['platform_value']
                if path.stat().st_size:
                    rows=np.loadtxt(path,ndmin=2);rows[:,6]=thickness;np.savetxt(path,rows,fmt='%.10f')
                result.update(height_min=thickness,height_max=thickness,physical_planar_thickness=thickness)
            eligible=(source.get('part')=='model' or source.get('is_model_base_layer',False))
            if not eligible or not path.stat().st_size:continue
            references=[]
            for (_,p),metadata in zip(job['reference_items'],job['reference_metadata']):
                v,f=load_obj_mesh(str(p))
                if kwargs['model_lift']:v=apply_axis_lift(v,axis=kwargs['model_lift_axis'],amount=kwargs['model_lift'])
                tree=igl.AABB();tree.init(v,f);references.append((v,f,metadata,tree))
            rows=np.loadtxt(path,ndmin=2)
            result['contact_support_height']=correct_contact_heights(rows,references,config,source_layer=source)
            np.savetxt(path,rows,fmt='%.10f');result.update(height_min=float(rows[:,6].min()),height_max=float(rows[:,6].max()))
        return results

    def test_fused_worker_preserves_decimal_results_and_writes_each_file_once(self):
        for precise in (False,True):
            for mode in ('model_normal','nearest'):
                with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
                    root=Path(temporary);jobs=self.fixture(root,precise);a=root/'old';b=root/'new';a.mkdir();b.mkdir()
                    kwargs=dict(platform_value=0.,max_platform_height=.3,nearest_direct_height=.3,model_lift=.125,model_lift_axis='y')
                    expected=self.legacy(jobs,a,self.config(mode),kwargs)
                    writes=[];cached=[];save=np.savetxt;load=np.loadtxt;correct=stage.correct_contact_heights
                    def saved(target,*args,**kw):
                        if isinstance(target,(str,Path)):writes.append(Path(target).name)
                        return save(target,*args,**kw)
                    def loaded(source,*args,**kw):
                        if isinstance(source,(str,Path)):self.assertNotEqual(Path(source).parent,b)
                        return load(source,*args,**kw)
                    def corrected(*args,**kw):cached.append(kw['nearest_queries']);return correct(*args,**kw)
                    with patch.object(np,'savetxt',side_effect=saved),patch.object(np,'loadtxt',side_effect=loaded),patch.object(stage,'correct_contact_heights',side_effect=corrected):
                        actual=stage._compute_manifest_height_group(jobs,contact_config=self.config(mode),output_dir=b,**kwargs)
                    self.assertEqual(len(writes),len(jobs));self.assertEqual(len(set(writes)),len(jobs))
                    self.assertTrue(all((q is None)==precise for q in cached))
                    for x,y in zip(expected,actual):
                        self.assertEqual(x.pop('output_path').read_bytes(),y.pop('output_path').read_bytes())
                        self.assertEqual(x,y)

if __name__=='__main__':unittest.main()
