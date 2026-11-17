"""Preserve height sidecar bytes, ordering and legacy shared-file semantics."""
from copy import deepcopy
import os
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

RUNTIME=Path(__file__).resolve().parents[3]/'external_projected_pipeline/runtime'
sys.path.insert(0,str(RUNTIME))
import batch_compute_heights as old
from extrusion_height import LayerKey
import height_output_sidecars as output


class HeightOutputSidecarTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.source=self.root/'source';self.source.mkdir()

    def original(self,metadata,keys,target):
        last={(e['layer_main'],e['layer_sub']):e for e in metadata['layers']}
        results=[]
        for key in keys:
            row={field:copier(source_batch_metadata=metadata,key=key,source_dir=self.source,
                output_dir=target) for copier,field in output.COPIERS}
            jump=last[(key.main,key.sub)].get('path_jump_file')
            if jump:shutil.copy2(self.source/jump,target/jump)
            results.append(row)
        return results

    def test_parallel_bytes_order_missing_fields_and_jump_timestamp(self):
        rows=[];keys=[]
        for i in range(7):
            key=LayerKey(i,0);keys.append(key);stem=key.stem
            row=dict(layer_main=i,layer_sub=0,width_profile_file=stem+'.widths.txt',
                path_tag_file=stem+'.tags.txt',path_break_file=stem+'.breaks.txt',
                path_jump_file=stem+'.jumps.txt',role='unchanged')
            for field in ('width_profile_file','path_tag_file','path_break_file','path_jump_file'):
                (self.source/row[field]).write_bytes(f'{i} -0.0000000000 unchanged\r\n'.encode())
            os.utime(self.source/row['path_jump_file'],ns=(1600000000000000000,1600000000000000000+i))
            rows.append(row)
        rows[-1].update(width_profile_file='absent.txt',path_tag_file=42,path_break_file=None)
        metadata=dict(layers=rows);before=deepcopy(metadata)
        serial=self.root/'serial';parallel=self.root/'parallel';serial.mkdir();parallel.mkdir()
        expected=self.original(metadata,keys,serial)
        original_lookup=old.find_layer_metadata_entry
        def lookup(data,key):
            self.assertEqual(len(data['layers']),1)
            return original_lookup(data,key)
        with patch.object(old,'find_layer_metadata_entry',side_effect=lookup):
            actual=output.copy_height_sidecars(metadata,keys,self.source,parallel,workers=4)
        self.assertEqual(actual,expected);self.assertEqual(metadata,before)
        self.assertEqual({p.name:p.read_bytes() for p in serial.iterdir()},
            {p.name:p.read_bytes() for p in parallel.iterdir()})
        for row in rows:
            name=row['path_jump_file']
            self.assertEqual((parallel/name).stat().st_mtime_ns,(serial/name).stat().st_mtime_ns)

    def test_duplicate_keys_keep_first_sidecar_lookup_and_last_jump(self):
        for name in ('first.txt','last.txt','jump.txt'):(self.source/name).write_text(name)
        metadata=dict(layers=[dict(layer_main=1,layer_sub=0,width_profile_file='first.txt'),
            dict(layer_main=1,layer_sub=0,width_profile_file='last.txt',path_jump_file='jump.txt')])
        keys=[LayerKey(1,0)];a=self.root/'a';b=self.root/'b';a.mkdir();b.mkdir()
        self.assertEqual(output.copy_height_sidecars(metadata,keys,self.source,b,workers=4),
            self.original(metadata,keys,a))
        self.assertEqual({p.name:p.read_bytes() for p in a.iterdir()},
            {p.name:p.read_bytes() for p in b.iterdir()})

    def test_colliding_flattened_names_keep_serial_last_write(self):
        rows=[]
        for i in range(2):
            folder=self.source/str(i);folder.mkdir();(folder/'shared.txt').write_text(str(i))
            rows.append(dict(layer_main=i,layer_sub=0,width_profile_file=f'{i}/shared.txt'))
        target=self.root/'target';target.mkdir()
        with patch.object(output,'ThreadPoolExecutor',side_effect=AssertionError('shared target')):
            output.copy_height_sidecars(dict(layers=rows),[LayerKey(i,0) for i in range(2)],
                self.source,target,workers=4)
        self.assertEqual((target/'shared.txt').read_text(),'1')

    def test_existing_hardlinked_outputs_keep_serial_order(self):
        rows=[];target=self.root/'target';target.mkdir()
        (target/'a.txt').write_text('old')
        try:os.link(target/'a.txt',target/'b.txt')
        except OSError as exc:self.skipTest(str(exc))
        for i,name in enumerate(('a.txt','b.txt')):
            (self.source/name).write_text(str(i));rows.append(dict(layer_main=i,layer_sub=0,width_profile_file=name))
        with patch.object(output,'ThreadPoolExecutor',side_effect=AssertionError('linked target')):
            output.copy_height_sidecars(dict(layers=rows),[LayerKey(i,0) for i in range(2)],
                self.source,target,workers=4)
        self.assertEqual((target/'a.txt').read_text(),'1');self.assertEqual((target/'b.txt').read_text(),'1')

    def test_missing_jump_error_propagates_and_empty_batch_avoids_pool(self):
        target=self.root/'target';target.mkdir()
        with patch.object(output,'ThreadPoolExecutor',side_effect=AssertionError('empty')):
            self.assertEqual(output.copy_height_sidecars(dict(layers=[]),[],self.source,target,workers=4),[])
        rows=[dict(layer_main=i,layer_sub=0,path_jump_file=f'missing{i}.txt') for i in range(2)]
        with self.assertRaises(FileNotFoundError):
            output.copy_height_sidecars(dict(layers=rows),[LayerKey(i,0) for i in range(2)],
                self.source,target,workers=4)

    def test_link_report_forces_serial_without_requiring_link_permissions(self):
        target=self.root/'target';target.mkdir()
        rows=[]
        for i in range(2):
            name=f'{i}.txt';(self.source/name).write_text(str(i))
            rows.append(dict(layer_main=i,layer_sub=0,width_profile_file=name))
        entry=SimpleNamespace(path=str(target/'0.txt'),is_symlink=lambda:False,
            stat=lambda:SimpleNamespace(st_nlink=2))
        with patch.object(output.os,'scandir') as scan, \
                patch.object(output,'ThreadPoolExecutor',side_effect=AssertionError('linked output')):
            scan.return_value.__enter__.return_value=iter([entry])
            output.copy_height_sidecars(dict(layers=rows),[LayerKey(i,0) for i in range(2)],
                self.source,target,workers=4)
        self.assertEqual((target/'0.txt').read_text(),'0')

    def test_compact_metadata_preserves_all_values_and_order(self):
        value=dict(layers=[dict(key='1_0',normal=[-0.,1e-17,1.2345678901234567],
            roles=['support',None,True],unicode='contact \u03b4')],count=3,huge=2**60)
        target=self.root/'metadata.json';output.write_height_metadata(target,value)
        self.assertEqual(json.loads(target.read_text()),json.loads(json.dumps(value,indent=2)))
        self.assertEqual(list(json.loads(target.read_text())),list(value))
        self.assertIn('-0.0',target.read_text())
        self.assertLess(target.stat().st_size,len(json.dumps(value,indent=2).encode()))

    def test_unavailable_directory_probe_keeps_legacy_copy_behavior(self):
        target=self.root/'target';target.mkdir();rows=[]
        for i in range(2):
            name=f'{i}.txt';(self.source/name).write_text(str(i))
            rows.append(dict(layer_main=i,layer_sub=0,width_profile_file=name))
        with patch.object(output.os,'scandir',side_effect=PermissionError('no listing')), \
                patch.object(output,'ThreadPoolExecutor',side_effect=AssertionError('unknown aliases')):
            copied=output.copy_height_sidecars(dict(layers=rows),[LayerKey(i,0) for i in range(2)],
                self.source,target,workers=4)
        self.assertEqual([v['width_profile_file'] for v in copied],['0.txt','1.txt'])

if __name__=='__main__':unittest.main()
