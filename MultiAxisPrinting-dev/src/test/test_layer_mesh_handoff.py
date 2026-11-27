"""Mesh handoffs must preserve canonical files, viewer arrays and validation."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyvista as pv

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'CurvedSupportGenerator/runtime'))
from SupportGenerationCurved.layer_viewers import LayerViewerWriter,_plain_obj_surface,_same_obj_representation
from SupportGenerationCurved.compatible_export import export_compatible
from SupportGenerationCurved.tree_geometry import extract_one_layer

TEST_JOBS=ROOT/'MultiAxisPrinting-dev'/'jobs'
TEST_JOBS.mkdir(exist_ok=True)


def temporary_directory():
    return TemporaryDirectory(prefix='mesh_handoff_',dir=TEST_JOBS)


def assert_surface(test,left,right):
    test.assertEqual(type(left),type(right))
    for key in ('points','faces','lines','verts','strips'):
        a,b=np.asarray(getattr(left,key)),np.asarray(getattr(right,key))
        test.assertEqual(a.dtype,b.dtype,key);np.testing.assert_array_equal(a,b)
    test.assertEqual(left.active_scalars_info,right.active_scalars_info)
    for association in ('point_data','cell_data','field_data'):
        a,b=getattr(left,association),getattr(right,association)
        test.assertEqual(list(a),list(b),association)
        for name in a:
            test.assertEqual(a[name].dtype,b[name].dtype,name)
            np.testing.assert_array_equal(a[name],b[name])


def plane(y=1.):
    mesh=pv.Plane(center=(0,y,0),direction=(0,1,0),i_resolution=2,j_resolution=2).triangulate()
    mesh.clear_data();mesh.points=np.asarray(mesh.points,dtype=np.float64)+np.array([.123456789012345,0,0])
    return mesh


class LayerMeshHandoffTests(unittest.TestCase):
    def test_plain_obj_contract_retains_float_precision_and_reader_arrays(self):
        with temporary_directory() as folder:
            for dtype in (np.float32,np.float64):
                source=plane();source.points=source.points.astype(dtype)
                source['discarded_diagnostic']=np.arange(source.n_points)
                path=Path(folder)/'mesh.obj';source.save(path)
                self.assertTrue(_same_obj_representation(_plain_obj_surface(source),pv.read(path)))

    def test_normal_texture_and_nontriangle_cases_use_reader_fallback(self):
        source=plane().compute_normals()
        self.assertIsNone(_plain_obj_surface(source))
        source=plane();source.active_texture_coordinates=np.zeros((source.n_points,2))
        self.assertIsNone(_plain_obj_surface(source))
        self.assertIsNone(_plain_obj_surface(pv.Line()))
        source=plane();source.cell_data['GroupIds']=np.ones(source.n_cells)
        self.assertIsNone(_plain_obj_surface(source))

    def test_streamed_collections_match_legacy_with_copy_fallback_and_all_paths(self):
        with temporary_directory() as folder:
            root=Path(folder);old=root/'old';new=root/'new';old.mkdir();new.mkdir()
            collections={p:pv.MultiBlock() for p in ('model','support')}
            writer=LayerViewerWriter(new)
            records=[]
            for index,(part,native,normal) in enumerate((('model',True,False),('support',False,False),('support',False,True),('support',True,False))):
                source=plane(2.+index)
                source.field_data['layer_role_flags']=np.array([1],dtype=np.int32)
                source.field_data['layer_role']=['platform']
                if normal:source=source.compute_normals()
                record=dict(part=part,main_index=index+1,sub_index=0,is_platform_layer=part=='model',roles=['platform'])
                for output in (old,new):
                    (output/f'{part}_layers').mkdir(exist_ok=True)
                    source.save(output/f'{part}_layers/{index+1}_0.obj')
                    if native:source.save(output/f'{index+1}_0.vtp')
                record.update(file=str(new/f'{part}_layers/{index+1}_0.obj'),native_file=str(new/f'{index+1}_0.vtp') if native else None)
                records.append(record)
                legacy=pv.read(old/f'{index+1}_0.vtp' if native else old/f'{part}_layers/{index+1}_0.obj')
                if part=='model':
                    legacy.field_data['layer_role_flags']=[0];legacy.field_data['layer_role']=['regular']
                    legacy.save(old/f'{index+1}_0.vtp')
                collections[part].append(legacy,name=f'{part}_{index+1}_0')
                writer.add(record,source)
            for part,collection in collections.items():collection.save(old/f'{part}_layers.vtm')
            combined=pv.MultiBlock()
            for part in collections:
                for index in range(len(collections[part])):
                    combined.append(collections[part][index],name=collections[part].get_block_name(index))
            combined.save(old/'layers.vtm')
            with patch('SupportGenerationCurved.layer_viewers.os.link',side_effect=PermissionError('not supported')) as link:
                report=writer.finish()
            self.assertEqual(link.call_count,1)
            self.assertEqual(report['combined_copies'],4)
            self.assertEqual(report['combined_hardlinks'],0)
            self.assertEqual(report['native_surface_reuses'],1)
            self.assertEqual(report['obj_surface_reuses'],1)
            self.assertEqual(report['mesh_reads'],3)
            writer.update_model_records(records)
            self.assertFalse(records[0]['is_platform_layer']);self.assertEqual(records[0]['roles'],[])
            for name in ('model_layers.vtm','support_layers.vtm','layers.vtm'):
                a,b=pv.read(old/name),pv.read(new/name)
                self.assertEqual(a.keys(),b.keys())
                for left,right in zip(a,b):assert_surface(self,left,right)
            self.assertTrue((new/'layers/layers_2.vtp').is_file())
            assert_surface(self,pv.read(old/'1_0.vtp'),pv.read(new/'1_0.vtp'))

    def test_failed_obj_contract_retains_file_reader(self):
        with temporary_directory() as folder:
            root=Path(folder);source=plane();path=root/'surface.obj';source.save(path)
            writer=LayerViewerWriter(root)
            record=dict(part='support',main_index=1,sub_index=0,is_platform_layer=False,file=str(path))
            with patch('SupportGenerationCurved.layer_viewers._same_obj_representation',return_value=False):
                writer.add(record,source);writer.add(dict(record,sub_index=1),source)
            self.assertEqual(writer.stats['mesh_reads'],2)
            self.assertEqual(writer.stats['obj_surface_reuses'],0)

    def test_extraction_handoff_is_optional_and_matches_saved_surface(self):
        class Geometry:
            direction=np.array([0.,1,0]);plate=0.
        class Field:
            def evaluate(self,points):return np.full(len(points),-1.)
        with temporary_directory() as folder:
            source=plane()
            kwargs=dict(_prepared=(source,Field(),0,0.,0.),layer_compression='lz4')
            result=extract_one_layer(Geometry(),None,1,1.,folder,1.,.2,'surface_scalar',_return_surface=True,**kwargs)
            assert_surface(self,result['surface'],pv.read(result['manifest']['file']))
            result=extract_one_layer(Geometry(),None,1,1.,folder,1.,.2,'surface_scalar',**kwargs)
            self.assertNotIn('surface',result)

    def test_compatible_export_callback_preserves_mesh_files_and_role_splitting(self):
        with temporary_directory() as folder:
            root=Path(folder);model=pv.Cube(bounds=(5,7,0,2,-1,1)).triangulate();model.save(root/'model.obj')
            support=plane(.4);support.cell_data['support_role_flags']=np.array([0,1,2,0,1,2,0,1],dtype=np.uint8)
            support.save(root/'slice.vtp');outputs=[]
            for variant in ('old','new'):
                out=root/variant;out.mkdir();writer=LayerViewerWriter(out) if variant=='new' else None
                export_compatible(root/'model.obj',model,[0.,.4,.8],[1],
                    [dict(layer=1,scalar=.4,file=str(root/'slice.vtp'))],out,native_model_layers=True,
                    _surface_callback=writer.add if writer else None)
                if writer:writer.finish()
                outputs.append(out)
            for part in ('model','support'):
                files=sorted((outputs[0]/f'{part}_layers').glob('*.obj'))
                for path in files:self.assertEqual(path.read_bytes(),(outputs[1]/f'{part}_layers'/path.name).read_bytes())
            a=json.loads((outputs[0]/'support_layer_manifest.json').read_text())
            b=json.loads((outputs[1]/'support_layer_manifest.json').read_text())
            for x,y in zip(a,b):x.pop('file');y.pop('file')
            self.assertEqual(a,b)

    def test_refinement_uses_supplied_surface_without_reopening_raw_file(self):
        from SupportGenerationCurved import layer_projection as base
        class Field:
            def evaluate_scalars(self,points):return np.asarray(points)[:,1]
            def evaluate_scalars_and_gradients(self,points):
                return self.evaluate_scalars(points),np.tile([0.,1.,0.],(len(points),1))
        class Shape:
            def evaluate(self,points):return np.full(len(points),-1.)
        with temporary_directory() as folder:
            root=Path(folder);source=plane(1.00001);source.save(root/'raw.vtp')
            np.savetxt(root/'main_scalar_values.txt',[0.,1.,2.])
            record=dict(layer=1,scalar=1.,file=str(root/'raw.vtp'))
            outputs=[]
            with patch('SupportGenerationCurved.planar_bases.settings_for',return_value=dict(plate=0.,height=.6)):
                for name in ('disk','memory'):
                    target=root/name;target.mkdir()
                    if name=='disk':result=base.project_layer(record,Shape(),Field(),target,[],schedule=np.array([0.,1.,2.]))
                    else:
                        with patch.object(base.pv,'read',side_effect=AssertionError('raw mesh reopened')):
                            result=base.project_layer(record,Shape(),Field(),target,[],surface=source,schedule=np.array([0.,1.,2.]))
                    outputs.append(result)
            assert_surface(self,pv.read(outputs[0]['file']),pv.read(outputs[1]['file']))
            for result in outputs:
                result.pop('file');result.pop('iso_projection_seconds')
            self.assertEqual(*outputs)


if __name__=='__main__':unittest.main()
