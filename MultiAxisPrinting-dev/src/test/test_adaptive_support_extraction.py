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
