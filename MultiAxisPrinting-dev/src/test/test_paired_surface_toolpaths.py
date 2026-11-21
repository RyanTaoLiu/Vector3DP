"""Shared surface solver, paired schedule, normals and real interface checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
import hashlib
import json
import sys
import numpy as np
import pyvista as pv

PACKAGE=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(PACKAGE/'external_projected_pipeline'),str(PACKAGE/'external_projected_pipeline/runtime')]
import api
from surface_field_pipeline import plan_job, surface_paths
from surface_field_support import prepare_inputs, support_paths, height_references
from field_orientation import load_gradients, save_gradients
from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths as Action
from algorithms.algorithmWidget import AlgorithmWidget
from test_toolpath_job_defaults import Model
from utils.bambuExport import read_export_path, export_a1_job


def plane(y=.2,x=0.,size=4.):
    return pv.Plane(center=(x,y,0),direction=(0,1,0),i_size=size,j_size=size,i_resolution=12,j_resolution=12).triangulate()


def settings(**values):
    result=dict(spacing=.5,pitch=.5,resample_spacing=.5,boundary_count=1,overlap=.1,inset=True,
        pattern='hybrid',sparse=False,density=.25,angle=0.,field_backend='vector_heat_stripe',reduce_waypoints=True)
    result.update(values);return result


def fixture(root):
    root.mkdir();(root/'model_layers').mkdir();(root/'support_layers').mkdir()
    models=[];supports=[]
    for main,sub,y,role in [(0,0,.2,'platform'),(1,0,.3,'regular'),(1,1,.4,'contact')]:
        plane(y).save(root/'support_layers'/f'{main}_{sub}.obj')
        supports.append(dict(file=f'{main}_{sub}.obj',main_index=main,sub_index=sub,scalar=y,
            roles=[role] if role!='regular' else [],role_classification='connected_patch_endpoint_proximity_v1'))
    for main,y in [(0,.2),(1,.4)]:
        plane(y,x=7).save(root/'model_layers'/f'{main}_0.obj')
        models.append(dict(file=f'{main}_0.obj',main_index=main,sub_index=0,scalar=y))
    for part,rows in [('model',models),('support',supports)]:
        (root/f'{part}_layer_manifest.json').write_text(json.dumps(rows))
    (root/'compatible_export.json').write_text(json.dumps(dict(field_mode='analytic_y',contact_gap=.4,plate=0,complete_layers=True)))
    return root


class PairedSurfaceTests(TestCase):
    def test_real_dialog_switch_and_persistence(self):
        model=Model();widget=AlgorithmWidget(Action,model=model);self.addCleanup(widget.close)
        root=widget.param_root
        self.assertEqual(root.child('planning_approach').value(),'Projected')
        root.child('planning_approach').setValue('Surface-field (experimental)')
        self.assertEqual(root.child('tool_motion').value(),'Layer-normal (experimental)')
        self.assertFalse(root.child('tool_motion').opts['enabled'])
        self.assertTrue(root.child('surface_infill_backend').opts['enabled'])
        self.assertFalse(root.child('repair_small_support_holes').opts['enabled'])
        self.assertFalse(root.child('refine_support_heights').opts['enabled'])
        root.child('surface_remesh').setValue(True)
        self.assertTrue(root.child('remesh_target_edge').opts['enabled'])
        widget.remember_settings();restored=AlgorithmWidget(Action,model=model);self.addCleanup(restored.close)
        self.assertEqual(restored.param_root.child('planning_approach').value(),'Surface-field (experimental)')
        root.child('planning_approach').setValue('Projected')
        self.assertEqual(root.child('tool_motion').value(),'Fixed-axis')
        self.assertTrue(root.child('repair_small_support_holes').opts['enabled'])
        self.assertFalse(root.child('surface_infill_backend').opts['enabled'])

    def test_support_roles_widths_density_and_small_patch_restore(self):
        m=plane();v=m.points;f=m.faces.reshape(-1,4)[:,1:]
        cfg=dict(width=.5,resample_spacing=.5,regular=dict(contour_count=1),
            contact=dict(contour_count=2,density=.25,filled_wall_width=.4,min_fill_area=5.,infill_wall_overlap=.1,reduce_contour_for_infill=True),
            platform=dict(contour_count=1))
        outputs={}
        for role in ('regular','platform','contact'):
            entry=dict(is_platform_layer=role=='platform',is_contact_layer=role=='contact',original_main=0)
            rows,widths,tags,breaks,diag,profile=support_paths(v,f,settings(),entry,cfg)
            outputs[role]=(rows,widths,tags,breaks,diag)
            self.assertGreater(len(rows),4);self.assertTrue(np.isfinite(rows).all())
            self.assertTrue(set(tags).issubset({f'support_{role}_boundary',f'support_{role}_infill'}))
            if role=='regular':
                self.assertEqual(set(tags),{'support_regular_boundary','support_regular_infill'})
                self.assertAlmostEqual(profile['line_spacing'],.5/.15)
            if role=='platform':self.assertEqual(profile['line_spacing'],.5)
            if role=='contact':
                self.assertEqual(profile['line_spacing'],2.)
                np.testing.assert_allclose(widths[tags=='support_contact_boundary'],.4)
                np.testing.assert_allclose(widths[tags=='support_contact_infill'],.5)
                self.assertTrue(diag[0]['fill_enabled']);self.assertEqual(diag[0]['effective_contour_count'],1)
        cfg['regular']['infill_enabled']=False
        _,_,tags,_,_,_=support_paths(v,f,settings(),
            dict(is_platform_layer=False,is_contact_layer=False,original_main=0),cfg)
        self.assertEqual(set(tags),{'support_regular_boundary'})
        small=plane(size=1.)
        rows,widths,tags,_,diag,_=support_paths(small.points,small.faces.reshape(-1,4)[:,1:],settings(),
            dict(is_platform_layer=False,is_contact_layer=True,original_main=0),cfg)
        self.assertFalse(diag[0]['fill_enabled']);np.testing.assert_allclose(widths,.5)
        self.assertNotIn('support_contact_infill',tags)
        cfg['contact']['min_fill_area']=0
        small=plane(size=.8)
        _,widths,tags,_,diag,_=support_paths(small.points,small.faces.reshape(-1,4)[:,1:],settings(),
            dict(is_platform_layer=False,is_contact_layer=True,original_main=0),cfg)
        self.assertTrue(diag[0]['hollow_wall_restored']);np.testing.assert_allclose(widths,.5)

    def test_ordinary_model_solver_unchanged_with_equal_wall_width(self):
        m=plane();args=(m.points,m.faces.reshape(-1,4)[:,1:])
        a=surface_paths(*args,settings());b=surface_paths(*args,settings(wall_width=.5))
        for i in range(3):np.testing.assert_array_equal(a[i],b[i])
        self.assertEqual(a[3],b[3])

    def test_only_previously_printed_same_main_and_prior_mains_are_references(self):
        layers=[dict(layer_main=m,layer_sub=s,print_order=i,path_point_count=4) for i,(m,s) in enumerate([(0,0),(1,0),(1,1),(1,2),(2,0)])]
        lookup={(r['layer_main'],r['layer_sub']):Path(f"{r['layer_main']}_{r['layer_sub']}.obj") for r in layers}
        refs=height_references(layers[2],layers,lookup,[0,1,2],{0:0,1:1,2:2},1)
        self.assertEqual(refs,['0_0.obj','1_0.obj'])
        layers[1]['path_point_count']=0
        self.assertEqual(height_references(layers[2],layers,lookup,[0,1,2],{0:0,1:1,2:2},1),['0_0.obj'])

    def test_source_sidecars_preserved_and_tampering_rejected(self):
        with TemporaryDirectory() as tmp:
            root=fixture(Path(tmp)/'source')
            for folder in ('model_layers','support_layers'):
                for mesh in (root/folder).glob('*.obj'):
                    m=pv.read(mesh);save_gradients(mesh,np.tile([0,1,0],(m.n_cells,1)),'fixture source field')
            config=dict(compatible_inputs=dict(export_root=str(root)),support_paths=dict(hole_repair=dict(enabled=False)))
            meshes,entries,_=prepare_inputs(config,Path(tmp),Path(tmp)/'combined','field_gradient')
            self.assertEqual(len(meshes),5)
            for m in meshes:self.assertEqual(load_gradients(m,288)[1],'fixture source field')
            mesh=root/'model_layers/0_0.obj';mesh.write_text(mesh.read_text()+'\n# changed\n')
            with self.assertRaisesRegex(ValueError,'does not match'):
                prepare_inputs(config,Path(tmp),Path(tmp)/'changed','field_gradient')

    def test_missing_source_field_fails_without_guessing_adjacent_normals(self):
        with TemporaryDirectory() as tmp:
            root=fixture(Path(tmp)/'source');meta=json.loads((root/'compatible_export.json').read_text());meta['field_mode']='tetrahedral'
            (root/'compatible_export.json').write_text(json.dumps(meta))
            config=dict(compatible_inputs=dict(export_root=str(root)),support_paths=dict(hole_repair=dict(enabled=False)))
            with self.assertRaisesRegex(ValueError,'Saved support field is unavailable'):
                prepare_inputs(config,Path(tmp),Path(tmp)/'combined','field_gradient')

    def test_original_tetrahedral_and_support_grid_gradients_are_reused(self):
        with TemporaryDirectory() as tmp:
            root=fixture(Path(tmp)/'source')
            v=np.array([[-5.,-1.,-5.],[30.,-1.,-5.],[-5.,30.,-5.],[-5.,-1.,30.]])
            grid=pv.UnstructuredGrid(np.array([4,0,1,2,3]),np.array([10],np.uint8),v)
            grid['my_scalar']=2*v[:,1];grid.save(root/'model_field.vtu')
            folder=root/'field';folder.mkdir();shape=(21,6,6);origin=np.array([-3.,0.,-3.])
            np.savez(folder/'domain.npz',origin=origin,spacing=1.,shape=shape)
            values=np.indices(shape)[1].astype(float)*.7
            np.savez(folder/'optimized_field.npz',values=values.ravel())
            (root/'rebuild_pipeline.json').write_text(json.dumps(dict(input=dict(
                tetrahedral_volume=str(root/'model_field.vtu'),tetrahedral_scalar='my_scalar',support_field_source=str(folder)))))
            meta=json.loads((root/'compatible_export.json').read_text());meta['field_mode']='tetrahedral'
            (root/'compatible_export.json').write_text(json.dumps(meta))
            config=dict(compatible_inputs=dict(export_root=str(root)),support_paths=dict(hole_repair=dict(enabled=False)))
            meshes,entries,_=prepare_inputs(config,Path(tmp),Path(tmp)/'combined','field_gradient')
            for mesh,entry in zip(meshes,entries):
                gradients,_=load_gradients(mesh,288)
                np.testing.assert_allclose(gradients,np.tile([0,2. if entry['part']=='model' else .7,0],(288,1)),atol=1e-12)

    def test_projected_repair_request_is_explicitly_rejected_by_surface_backend(self):
        with TemporaryDirectory() as tmp:
            root=fixture(Path(tmp)/'source')
            config=dict(compatible_inputs=dict(export_root=str(root)),support_paths=dict(hole_repair=dict(enabled=True)))
            with self.assertRaisesRegex(ValueError,'Projected support-hole repair is unavailable'):
                prepare_inputs(config,Path(tmp),Path(tmp)/'combined','field_gradient')
            self.assertFalse((Path(tmp)/'combined').exists())

    def test_vertical_support_uses_surface_solver_and_explicit_travels(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);m=pv.Plane(direction=(1,0,0),i_size=4,j_size=4,i_resolution=12,j_resolution=12).triangulate()
            m.save(root/'1_0.obj');(root/'paths').mkdir()
            entry=dict(part='support',source_mesh='1_0.obj',original_main=1,layer_main=1,layer_sub=0,
                print_order=0,is_contact_layer=True,is_platform_layer=False)
            result=plan_job(dict(mesh=str(root/'1_0.obj'),output=str(root/'paths'),settings=settings(),
                normal_orientation='mesh_winding',approach='surface_field',entry=entry,
                support_config=dict(width=.5,contact=dict(contour_count=1,density=.3,min_fill_area=0))))
            self.assertEqual(result['planner_backend'],'surface_field')
            self.assertEqual(result['part'],'support');self.assertGreater(result['path_point_count'],10)
            self.assertEqual(result['path_geometry_audit']['off_surface_midpoints'],0)
            self.assertGreater(result['path_break_count'],0)

    def test_real_interface_worker_and_reload_both_parts(self):
        with TemporaryDirectory() as tmp:
            tmp=Path(tmp);source=fixture(tmp/'source')
            hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
            outputs=[]
            for workers,remesh in ((1,False),(2,False),(2,True)):
                params=Action.Parameters(compatible_folder=source,output_folder=tmp/f'jobs{workers}_{remesh}',
                    planning_approach='Surface-field (experimental)',tool_motion='Layer-normal (experimental)',
                    build_axis='y',boundary_count=1,model_half_width_inset=True,layer_workers=workers,
                    platform_contours=1,contact_min_fill_area=0,contact_density=.25,
                    surface_remesh=remesh,remesh_iterations=2)
                blocks=Action().run(params)
                self.assertEqual(len(blocks),5)
                self.assertEqual(int(blocks.field_data['machine_export_supported'][0]),0)
                heights=read_export_path(blocks,'pipeline_heights');outputs.append(heights)
                meta=json.loads((heights/'batch_5axis.meta.json').read_text())
                self.assertEqual(meta['remeshing']['enabled'],remesh)
                self.assertEqual(meta['support_validation']['unresolved_points'],0)
                self.assertEqual([r['part'] for r in meta['layers']],['support','model','support','support','model'])
                contact=meta['layers'][3]
                self.assertIn('1_0',contact['reference_layers'])
                self.assertNotIn('1_2',contact['reference_layers'])
                self.assertTrue(all(r['path_geometry_audit']['off_surface_midpoints']==0 for r in meta['layers']))
                self.assertEqual([str(b.field_data['part'][0]) for b in blocks],['support','model','support','support','model'])
                with self.assertRaisesRegex(ValueError,'fixed-axis'):api.export_bare(heights,tmp/'bare')
                with self.assertRaisesRegex(ValueError,'fixed-axis'):export_a1_job(None,heights,tmp,tmp,sys.executable)
            for p in outputs[0].glob('*.txt'):
                self.assertEqual(p.read_bytes(),(outputs[1]/p.name).read_bytes(),p.name)
            self.assertEqual(hashes,{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()})
