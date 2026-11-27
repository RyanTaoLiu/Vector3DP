"""Preview resolution must not change printable support layer geometry."""
import json
from pathlib import Path
import sys
import unittest
from uuid import uuid4

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.curvedSupport import BUNDLE, JOBS
from utils.bambuExport import read_export_path
from algorithms.curvedSupport.curvedSupport import RunCurvedSupportJob, GenerateCurvedSupportLayers
sys.path.insert(0, str(BUNDLE/'runtime'))
from SupportGenerationCurved.layer_extraction import adaptive_candidate, fem_layer_source, near_sweep_faces
from SupportGenerationCurved.tree_geometry import TaperedTree, CachedLayerField, refined_clip_layer, sampled_face_violations, extract_layer_batch, extract_one_layer


class AdaptiveSupportExtractionTests(unittest.TestCase):
    def test_real_five_axis_narrow_gap_recovers_without_discarding_coarse_material(self):
        import igl
        from SupportGenerationCurved.tree_geometry import refine_clipped_layer
        with np.load(Path(__file__).parent/'data/t_five_axis_clip_detail.npz') as d:
            shape=TaperedTree(d['segments'],pv.Cube(bounds=(100,102,100,102,100,102)).triangulate(),
                [0,1,0],0,.4,.4,terminal_normals=d['normals'],terminal_cap='rounded',prune_pairs=True)
            source=pv.PolyData(d['points'],np.column_stack((np.full(len(d['faces']),3),d['faces'])).ravel())
        with self.assertRaisesRegex(ValueError,'no coarse material was discarded'):
            refine_clipped_layer(source,CachedLayerField(shape),'adaptive',_detail_retry=False)
        result,_=refine_clipped_layer(source,CachedLayerField(shape),'adaptive')
        self.assertFalse(sampled_face_violations(result,shape).any())
        self.assertEqual(float(result.field_data['nonlinear_clip_detail_recovery_mm'][0]),.005)
        triangles=np.asarray(source.points)[source.regular_faces]
        probes=triangles.mean(axis=1);probes=probes[shape.evaluate(probes)<-.02]
        self.assertGreater(len(probes),0)
        distance,_,_=igl.point_mesh_squared_distance(probes,np.asarray(result.points),np.asarray(result.regular_faces,dtype=np.int64))
        self.assertLessEqual(float(np.sqrt(distance).max()),.02)

    @classmethod
    def setUpClass(cls):
        # Match the saved-field workflow's deterministic one-thread VTK
        # budget, including its Windows sequential-backend workaround.
        from SupportGenerationCurved.tree_geometry import configure_geometry_threads
        configure_geometry_threads(1)

    def test_triangle_budget_uses_exact_conforming_face_count(self):
        from SupportGenerationCurved.tree_geometry import subdivide_selected_faces
        mesh=pv.Plane(i_resolution=1,j_resolution=1).triangulate()
        original=np.asarray(mesh.points).copy()
        refined=subdivide_selected_faces(mesh,[True,False],maximum_triangles=6)
        self.assertIsNotNone(refined)
        self.assertEqual(refined.n_cells,6)
        self.assertAlmostEqual(float(refined.area),float(mesh.area),places=12)
        self.assertIsNone(subdivide_selected_faces(mesh,[True,False],maximum_triangles=5))
        np.testing.assert_array_equal(mesh.points,original)

    def test_whole_face_exclusions_do_not_drop_interior_barycentric_points(self):
        rng=np.random.default_rng(716)
        rows=np.array([[-1,1,0,1,3,0,.4,1.2,0],[2,0,0,2,.6,0,1.8,1.,3],
            [0,1,2,0,3,2,.8,.3,1],[2,1,2,2,3,2,1.,.4,2]],dtype=float)
        geometry=TaperedTree(rows,pv.Cube(bounds=(-.5,.5,4,5,-.5,.5)).triangulate(),[0,1,0],0,.3,.3,terminal_cap='flat_disc')
        centers=rng.uniform([-3,-1,-3],[5,5,5],size=(600,3))
        triangles=centers[:,None,:]+rng.normal(0,.5,(600,3,3))
        excluded=~geometry.possible_intersection_triangles(triangles)
        self.assertGreater(int(excluded.sum()),20)
        weights=rng.dirichlet([1,1,1],size=30)
        probes=np.einsum('bk,nki->nbi',weights,triangles[excluded]).reshape(-1,3)
        self.assertTrue((geometry.evaluate(probes)>=-1e-6).all())

    def test_whole_face_certificates_hold_at_unsampled_barycentric_points(self):
        rng=np.random.default_rng(915)
        rows=np.array([[-1,1,0,1,3,0,.4,1.2,0],[2,0,0,2,.6,0,1.8,1.,3],
            [0,1,2,0,3,2,.8,.3,1],[2,1,2,2,3,2,1.,.4,2]],dtype=float)
        model=pv.Cube(bounds=(-.5,.5,4,5,-.5,.5)).triangulate()
        chosen=rng.integers(len(rows),size=500);t=rng.uniform(-.15,1.15,size=500)
        centers=rows[chosen,:3]+t[:,None]*(rows[chosen,3:6]-rows[chosen,:3])+rng.normal(0,.12,(500,3))
        triangles=centers[:,None,:]+rng.normal(0,.06,(500,3,3))
        weights=rng.dirichlet([1,1,1],size=25)
        for cap in ('rounded','flat_disc'):
            geometry=TaperedTree(rows,model,[0,1,0],0,.3,.3,terminal_cap=cap)
            certified=geometry.certified_inside_triangles(triangles,inset=.005)
            self.assertGreater(int(certified.sum()),20)
            probes=np.einsum('bk,nki->nbi',weights,triangles[certified]).reshape(-1,3)
            self.assertLessEqual(float((geometry.evaluate(probes)+.005).max()),1e-6)

    def test_all_inside_face_probes_do_not_certify_a_union_of_separate_branches(self):
        self._check_separate_branch_face()

    def test_repeated_clipping_workflows_keep_native_buffers_valid(self):
        for _ in range(10):self._check_separate_branch_face()

    def test_exact_compaction_merges_shared_points_and_preserves_layer_labels(self):
        from SupportGenerationCurved.tree_geometry import subset_triangles,_BATCH_LAYER_ID
        points=np.array([[0.,2,0],[1,2,0],[1,2,1],[0,2,0],[1,2,1],[0,2,1]])
        mesh=pv.PolyData(points,[3,0,1,2,3,3,4,5]);mesh[_BATCH_LAYER_ID]=np.full(6,7,dtype=np.int64)
        compact=subset_triangles(mesh,np.array([True,True]))
        self.assertEqual(compact.n_points,4);self.assertEqual(compact.n_cells,2)
        self.assertAlmostEqual(float(compact.area),1.,places=12)
        np.testing.assert_array_equal(compact[_BATCH_LAYER_ID],np.full(4,7))
        np.testing.assert_array_equal(mesh.points,points)

    def _check_separate_branch_face(self):
        import igl
        corners=np.array([[0.,0.],[2.,0.],[0.,2.]])
        centers=np.vstack((corners,(corners+np.roll(corners,-1,axis=0))*.5,corners.mean(axis=0),[.3,.3]))
        rows=np.array([[x,1,z,x,3,z,.12,.12,0] for x,z in centers])
        geometry=TaperedTree(rows,pv.Cube(bounds=(10,12,10,12,10,12)).triangulate(),[0,1,0],0,.3,.3,terminal_cap='rounded')
        face=pv.PolyData(np.c_[corners[:,0],np.full(3,2.),corners[:,1]],[3,0,1,2])
        self.assertTrue((geometry.evaluate(face.points)<0).all())
        self.assertFalse(sampled_face_violations(face,geometry).any())
        candidate,_=adaptive_candidate(face,CachedLayerField(geometry),.05)
        result,_=refined_clip_layer(candidate,CachedLayerField(geometry),root_method='adaptive',presubdivide=False)
        for point,inside in [([.3,2,.3],True),([1.25,2,.25],False)]:
            squared,_,_=igl.point_mesh_squared_distance(np.array([point]),np.asarray(result.points,dtype=float),np.asarray(result.regular_faces,dtype=np.int64))
            if inside:self.assertLess(float(squared[0]),1e-16)
            else:self.assertGreater(float(squared[0]),.02)
        self.assertFalse(sampled_face_violations(result,geometry).any())

    def test_refinement_preserves_valid_strip_in_reduced_t_support_layer(self):
        import igl
        with np.load(Path(__file__).parent/'data/t_support_clipping_strip.npz') as fixture:
            rows=fixture['segments'];normals=fixture['normals'];points=fixture['points'];faces=fixture['faces'];witness=fixture['witness']
            self.assertGreater(float(fixture['pre_fix_distance_mm']),.06)
        geometry=TaperedTree(rows,pv.Cube(bounds=(100,102,100,102,100,102)).triangulate(),[0,1,0],0,.4,.4,
            terminal_normals=normals,terminal_cap='rounded',prune_pairs=True)
        self.assertLess(float(geometry.evaluate(witness)[0]),-.3)
        patch=pv.PolyData(points,np.column_stack((np.full(len(faces),3),faces)).ravel())
        candidate,_=adaptive_candidate(patch,CachedLayerField(geometry),.05)
        result,_=refined_clip_layer(candidate,CachedLayerField(geometry),root_method='adaptive',presubdivide=False)
        squared,_,_=igl.point_mesh_squared_distance(witness,np.asarray(result.points,dtype=float),np.asarray(result.regular_faces,dtype=np.int64))
        self.assertLess(float(np.sqrt(squared[0])),.005)
        self.assertFalse(sampled_face_violations(result,geometry).any())
        self.assertLessEqual(float(geometry.evaluate(result.points).max()),1e-6)

    def test_nonlinear_clipping_retains_a_disconnected_branch_inside_a_face(self):
        import igl
        model=pv.Cube(bounds=(10,12,10,12,10,12)).triangulate()
        centers=np.array([[0.,0.],[2.,0.],[0.,2.],[.4,.4]])
        rows=np.array([[x,1,z,x,3,z,.15,.15,0] for x,z in centers])
        geometry=TaperedTree(rows,model,[0,1,0],0,.3,.3,terminal_cap='rounded')
        face=pv.PolyData(np.array([[0.,2,0],[2.,2,0],[0.,2,2]]),[3,0,1,2])
        self.assertTrue((geometry.evaluate(face.points)<0).all())
        self.assertGreater(float(geometry.evaluate(face.points.mean(axis=0)[None])[0]),0)
        result,_=refined_clip_layer(face,CachedLayerField(geometry),root_method='adaptive',presubdivide=False)
        # This fourth cylinder is wholly inside the original face. Its valid
        # section used to disappear while clipping the nonlinear face edges.
        point=np.array([[.4,2,.4]])
        squared,_,_=igl.point_mesh_squared_distance(point,np.asarray(result.points,dtype=float),
            np.asarray(result.regular_faces,dtype=np.int64))
        self.assertLess(float(squared[0]),1e-16)
        self.assertFalse(sampled_face_violations(result,geometry).any())
        self.assertLessEqual(float(geometry.evaluate(result.points).max()),1e-6)

    def test_thin_branch_is_found_when_all_original_vertices_are_outside(self):
        model = pv.Cube(bounds=(10,12,10,12,10,12)).triangulate()
        geometry = TaperedTree(np.array([[0.,1,0,0,3,0,.2,.2,0]]), model, [0,1,0], 0,.3,.3, terminal_cap='rounded')
        plane = pv.Plane(center=(0,2,0), direction=(0,1,0), i_size=3,j_size=3,i_resolution=1,j_resolution=1).triangulate()
        self.assertTrue((geometry.evaluate(plane.points)>0).all())
        self.assertTrue(near_sweep_faces(plane, geometry).all())
        cached = CachedLayerField(geometry)
        candidate, report = adaptive_candidate(plane,cached,tolerance=.02)
        result, _ = refined_clip_layer(candidate,cached,root_method='adaptive',presubdivide=False)
        self.assertGreater(report['refinement_passes'],0)
        self.assertGreater(result.area,np.pi*.2**2*.85)
        self.assertLessEqual(result.area,np.pi*.2**2*1.01)
        self.assertFalse(sampled_face_violations(result, geometry).any())

    def test_direct_fem_source_retains_scalar_and_leaves_input_arrays_intact(self):
        domain=pv.ImageData(dimensions=(3,3,3)).to_tetrahedra()
        domain['scalar']=domain.points[:,1]+.2*domain.points[:,0]**2
        domain['diagnostic']=np.arange(domain.n_points)
        source=fem_layer_source(domain)
        self.assertEqual(source.n_cells,domain.n_cells)
        np.testing.assert_array_equal(source['scalar'],domain['scalar'])
        self.assertIn('diagnostic',domain.point_data)
        self.assertNotIn('diagnostic',source.point_data)
        self.assertEqual(source.points.dtype,np.float64)

    def test_batched_adaptive_layers_match_separate_exports(self):
        folder=JOBS/('adaptive_batch_'+uuid4().hex[:8]);folder.mkdir(parents=True)
        model=pv.Cube(bounds=(10,12,10,12,10,12)).triangulate()
        geometry=TaperedTree(np.array([[0.,1,0,0,3,0,.2,.2,0]]),model,[0,1,0],0,.3,.3,terminal_cap='rounded')
        active=pv.ImageData(dimensions=(2,5,2),spacing=(2,.5,2),origin=(-1,1,-1)).to_tetrahedra()
        active['scalar']=active.points[:,1]
        settings=dict(directory=str(folder),spacing=1.,roof_layer_spacing=.1,layer_trim='surface_scalar',
                      adaptive_layer_tolerance=.03,layer_compression='none')
        tasks=[(1,2.),(2,2.5)]
        batch=extract_layer_batch(geometry,active,tasks,**settings)
        for item,(index,value) in zip(batch,tasks):
            batched=pv.read(item['manifest']['file'])
            separate=extract_one_layer(geometry,active,index,value,**settings)
            single=pv.read(separate['manifest']['file'])
            self.assertAlmostEqual(batched.area,single.area,places=10)
            self.assertLess(float(np.max(np.abs(batched.points[:,1]-value))),1e-10)
            self.assertEqual(item['vertex_bad'],0)
            self.assertEqual(item['centroid_bad'],0)
            self.assertIsNotNone(item['timing']['adaptive_extraction'])

    def test_two_preview_resolutions_export_identical_layers_with_worker_processes(self):
        folder=JOBS/('adaptive_validation_'+uuid4().hex[:8]);folder.mkdir(parents=True)
        volume=pv.ImageData(dimensions=(5,3,5),origin=(-2,4,-2)).to_tetrahedra()
        volume['scalar']=volume.points[:,1].copy();volume.save(folder/'field.vtu')
        model=volume.extract_surface(algorithm='dataset_surface').triangulate().clean();model.save(folder/'model.obj')
        graph=pv.PolyData(np.array([[0.,3.7,0],[.3,2,0],[0,0,0]]),lines=[2,0,1,2,1,2]);graph['is_root']=[0,0,1]
        graph.save(folder/'support_centerlines.vtp')
        (folder/'module_report.json').write_text(json.dumps(dict(unrooted_contacts=0,seed_count=1,clearance_mm=.3)))
        (folder/'summary.json').write_text(json.dumps(dict(mesh=str(folder/'model.obj'))))
        np.savetxt(folder/'schedule.txt',np.arange(0,6.01,.5))
        outputs=[]
        for preview in (.2,.8):
            settings=dict(envelope_mode='convex',spacing=1,padding=2,sample_count=100,plate=0,
                export_compatible_layers=True,export_envelope_layers=False,all_layers=True,
                side_clearance=.3,contact_gap=.3,terminal_cap='rounded',tip_radius=.2,
                branch_diameter=1.2,maximum_trunk_diameter=5,tree_spacing=preview,geometry_threads=2,
                layer_workers=2,vtk_threads_per_worker=1,platform_base_radius_factor=1.8,platform_base_height=.6,
                planar_platform_bases=True,platform_base_layer_height=.2,support_field_mode='relaxed',
                adaptive_layer_tolerance=.05)
            job=folder/f'job_{preview}.json'
            job.write_text(json.dumps(dict(output='unused',pipeline=dict(input=dict(field_mode='tetrahedral',mesh='model.obj',
                tetrahedral_volume='field.vtu',tetrahedral_scalar='scalar',model_volume='field.vtu',
                layer_values='schedule.txt',skeleton_source='.'),settings=settings))))
            results=RunCurvedSupportJob().run(RunCurvedSupportJob.Parameters(config_file=job,output_folder=folder,display_build_axis='y'))
            out=read_export_path(results['Support solid'],'curved_support_output')
            report=json.loads((out/'tree_geometry_report.json').read_text())
            self.assertEqual(report['layer_extraction_source'],'transferred_FEM_mesh')
            self.assertEqual(report['vertex_constraint_violations'],0)
            self.assertEqual(report['centroid_constraint_violations'],0)
            self.assertLess(report['maximum_vertex_scalar_error'],1e-6)
            self.assertEqual(report['layer_workers'],2)
            outputs.append(out)
        first=json.loads((outputs[0]/'tree_layer_manifest.json').read_text())
        second=json.loads((outputs[1]/'tree_layer_manifest.json').read_text())
        self.assertEqual([r['cells'] for r in first],[r['cells'] for r in second])
        for a,b in zip(first,second):
            left,right=pv.read(a['file']),pv.read(b['file'])
            np.testing.assert_array_equal(left.points,right.points)
            np.testing.assert_array_equal(left.faces,right.faces)
        self.assertNotEqual(pv.read(outputs[0]/'support_solid.vtp').n_points,pv.read(outputs[1]/'support_solid.vtp').n_points)
        self.assertEqual(GenerateCurvedSupportLayers.Parameters().adaptive_layer_tolerance,.05)


if __name__=='__main__':unittest.main()
