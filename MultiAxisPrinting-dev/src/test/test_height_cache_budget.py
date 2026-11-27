from pathlib import Path
import sys,unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'external_projected_pipeline/runtime'))
from height_cache_budget import reference_budget,MIB,_linux_cgroup_headroom,available_memory_bytes
from support_height_validation import resolve_height_settings


class HeightCacheBudgetTests(unittest.TestCase):
    def test_total_budget_tracks_available_memory_worker_count_and_cap(self):
        for available in (32*MIB,256*MIB,1024*MIB,2*1024*MIB,4*1024*MIB,8*1024*MIB,16*1024*MIB,32*1024*MIB,56*1024*MIB,128*1024*MIB):
            for workers in (1,2,4,8,16,32,64):
                budget=reference_budget(workers,available)
                self.assertLessEqual(workers*budget,available//4)
                self.assertLessEqual(budget,4096*MIB)
        self.assertEqual(reference_budget(4,None),256*MIB)
        self.assertEqual(reference_budget(4,0),1)
        for workers in (0,-1,True,1.5):
            with self.assertRaises(ValueError):reference_budget(workers,1024*MIB)

    def test_cgroup_v2_nested_ancestor_and_v1_headroom(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);proc=root/'proc';cg=root/'cgroup'
            (proc/'self').mkdir(parents=True);(cg/'team/task').mkdir(parents=True)
            (proc/'self/cgroup').write_text('0::/team/task\n')
            (cg/'memory.max').write_text('max');(cg/'memory.current').write_text('100')
            (cg/'memory').mkdir()
            (cg/'memory/memory.max').write_text('1');(cg/'memory/memory.current').write_text('1')
            (cg/'team/memory.max').write_text('1000');(cg/'team/memory.current').write_text('400')
            (cg/'team/task/memory.max').write_text('900');(cg/'team/task/memory.current').write_text('100')
            self.assertEqual(_linux_cgroup_headroom(proc,cg),600)
            (cg/'team/memory.current').write_text('1100')
            self.assertEqual(_linux_cgroup_headroom(proc,cg),0)
            (cg/'memory/memory.max').unlink();(cg/'memory/memory.current').unlink()
            (proc/'self/cgroup').write_text('4:memory:/job\n')
            (cg/'memory/job').mkdir(parents=True)
            (cg/'memory/job/memory.limit_in_bytes').write_text('2000')
            (cg/'memory/job/memory.usage_in_bytes').write_text('500')
            self.assertEqual(_linux_cgroup_headroom(proc,cg),1500)

    def test_linux_budget_uses_lower_of_host_and_container_and_other_os_keeps_host(self):
        for platform,expected in (('linux',2*1024*MIB),('win32',64*1024*MIB),('darwin',64*1024*MIB)):
            with patch('height_cache_budget.sys.platform',platform),patch('height_cache_budget._system_available_memory_bytes',return_value=64*1024*MIB),patch('height_cache_budget._linux_cgroup_headroom',return_value=2*1024*MIB):
                self.assertEqual(available_memory_bytes(),expected)

    def test_explicit_saved_budget_wins_and_resolution_freezes_auto_budget(self):
        config=dict(nominal_layer_height=.2,layer_workers=4,support_validation=dict(enabled=True))
        with patch('height_cache_budget.available_memory_bytes',return_value=64*1024*MIB):
            result=resolve_height_settings(config)
        self.assertEqual(result['support_validation']['reference_cache_max_bytes'],4096*MIB)
        with patch('height_cache_budget.available_memory_bytes',side_effect=AssertionError('Must not resample')):
            self.assertEqual(resolve_height_settings(result),result)
            config['support_validation']['reference_cache_max_bytes']=128*MIB
            explicit=resolve_height_settings(config)
        self.assertEqual(explicit['support_validation']['reference_cache_max_bytes'],128*MIB)
        self.assertNotIn('reference_cache_budget_policy',explicit['support_validation'])
        self.assertNotIn('reference_cache_max_entries',config['support_validation'])

if __name__=='__main__':unittest.main()
