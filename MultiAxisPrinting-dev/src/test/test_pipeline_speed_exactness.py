"""Reference ordering, cache lifetime and trim checks are correctness contracts."""
from pathlib import Path
import sys,unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pyvista as pv
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'external_projected_pipeline/runtime'),str(ROOT/'CurvedSupportGenerator/runtime')]
from batch_compute_manifest_support_heights import ManifestReferenceIndex
from extrusion_height import LayerKey
from reference_geometry_cache import CostAwareLRU
from support_height_validation import resolve_height_settings,HeightValidator
from SupportGenerationCurved import tree_geometry as tg

def legacy_references(keys,current,sources,window):
    refs=[k for k in keys if current.main-window<=k.main<current.main or (k.main==current.main and k.sub<current.sub)]
    refs=sorted(set(refs)|{k for k in keys if k.main<current.main and sources[(k.main,k.sub)].get('is_planar_base_layer')},key=lambda k:(k.main,k.sub))
    src=sources[(current.main,current.sub)]
    return [k for k in refs if sources[(k.main,k.sub)].get('path_point_count')!=0
        and not(src.get('part')=='model' and k.main==current.main and sources[(k.main,k.sub)].get('part')=='model')
        and not(src.get('part')=='support' and sources[(k.main,k.sub)].get('part')=='support'
            and abs(float(src['scalar'])-float(sources[(k.main,k.sub)]['scalar']))<=1e-9)]

class ReferenceIndexTests(unittest.TestCase):
    def test_sparse_mixed_schedule_all_windows(self):
        rng=np.random.default_rng(2026)
        keys=[LayerKey(m,s) for m in (0,1,3,4,9,14,28) for s in range(13)]
        sources={(k.main,k.sub):dict(part='support' if k.sub%3 else 'model',scalar=k.main+(.0000000005 if k.sub%5==0 else .05*(k.sub//4)),
            path_point_count=0 if k.sub==7 else 12,is_planar_base_layer=k.main==0 and k.sub<3) for k in keys}
        for window in (0,1,2,3,12,50):
            order=rng.permutation(len(keys));index=ManifestReferenceIndex([keys[i] for i in order],sources,window)
            for key in keys:
                self.assertEqual(index.references(key),legacy_references(keys,key,sources,window),(window,key))
    def test_empty_and_negative(self):
        self.assertEqual(ManifestReferenceIndex([],{},0).keys,[])
        with self.assertRaises(ValueError):ManifestReferenceIndex([],{},-1)

class CacheLifetimeTests(unittest.TestCase):
    def test_default_budget_recorded_and_saved_override_preserved(self):
        cfg={'nominal_layer_height':.2,'support_validation':{'enabled':True}}
        with patch('height_cache_budget.available_memory_bytes',return_value=None):
            result=resolve_height_settings(cfg)['support_validation']
        self.assertEqual(result['reference_cache_max_entries'],512)
        self.assertEqual(result['reference_cache_max_bytes'],256*1024*1024)
        self.assertEqual(HeightValidator(result,[]).cache.max_entries,512)
        cfg['support_validation'].update(reference_cache_max_entries=32,reference_cache_max_bytes=12345)
        result=resolve_height_settings(cfg)['support_validation']
        self.assertEqual((result['reference_cache_max_entries'],result['reference_cache_max_bytes']),(32,12345))
        for invalid in (0,-1,True,1.5):
            cfg['support_validation']['reference_cache_max_entries']=invalid
            with self.assertRaises(ValueError):resolve_height_settings(cfg)
    def assert_consistent(self,c):
        self.assertEqual(c.bytes,sum(v[1] for v in c.items.values()))
        self.assertEqual(c._tokens_by_key,{token[0]:token for token in c.items})
    def test_versions_recency_count_and_byte_limits(self):
        c=CostAwareLRU(2,7)
        load=lambda value,cost:lambda:(value,cost)
        self.assertEqual(c.get('a','v1',load(1,3)),1)
        c.get('b','v1',load(2,3));c.get('a','v1',lambda:self.fail('Unexpected load'))
        c.get('c','v1',load(3,3));self.assertNotIn(('b','v1'),c.items)
        c.get('a','v2',load(4,5));self.assertEqual(list(c.items),[('a','v2')])
        self.assert_consistent(c);self.assertEqual((c.loads,c.hits,c.evictions),(4,1,3))
    def test_oversized_is_returned_without_retention(self):
        c=CostAwareLRU(3,5);c.get('a',1,lambda:('old',2))
        self.assertEqual(c.get('a',2,lambda:('large',9)),'large')
        self.assertFalse(c.items);self.assert_consistent(c)
        c.get('a',2,lambda:('small',2));self.assert_consistent(c)
    def test_failure_and_invalid_cost_remove_stale_version(self):
        c=CostAwareLRU();c.get('a',1,lambda:(None,1))
        def fail():raise RuntimeError('loader failure')
        with self.assertRaises(RuntimeError):c.get('a',2,fail)
        self.assert_consistent(c);self.assertFalse(c.items)
        with self.assertRaises(ValueError):c.get('a',3,lambda:(None,-1))
        self.assert_consistent(c)
        c.get('a',3,lambda:(None,1));self.assert_consistent(c)
    def test_repeated_churn(self):
        c=CostAwareLRU(7,30)
        for i in range(500):
            c.get(i%19,i//37,lambda i=i:(i,i%11))
            self.assert_consistent(c);self.assertLessEqual(c.bytes,30);self.assertLessEqual(len(c),7)

class TrimMaskTests(unittest.TestCase):
    def test_initial_mask_reuses_first_probe_and_preserves_refined_output(self):
        surface=pv.PolyData(np.array([[0.,0,0],[.03,0,0],[0,0,.03]]),faces=[3,0,1,2])
        refined=pv.PolyData(np.array([[0.,0,0],[.003,0,0],[0,0,.003]]),faces=[3,0,1,2])
        bad=np.ones(1,dtype=bool);counts=[]
        for initial in (None,bad):
            with patch.object(tg,'sampled_face_violations',return_value=bad) as check, \
                 patch.object(tg,'subdivide_face_neighbourhood',return_value=refined) as split, \
                 patch.object(tg,'clip_layer',return_value=refined):
                result,removed=tg.refine_clipped_layer(surface,object(),'adaptive',initial_bad=initial)
                self.assertEqual(result.n_cells,0);self.assertEqual(removed,1)
                self.assertEqual(split.call_count,1);counts.append(check.call_count)
        self.assertEqual(counts[0],counts[1]+1)
    def test_clean_initial_mask_needs_no_duplicate_check(self):
        surface=SimpleNamespace(n_cells=1)
        with patch.object(tg,'sampled_face_violations',side_effect=AssertionError('Repeated initial check')):
            self.assertEqual(tg.refine_clipped_layer(surface,object(),'adaptive',initial_bad=np.zeros(1,bool)),(surface,0))

if __name__=='__main__':unittest.main()
