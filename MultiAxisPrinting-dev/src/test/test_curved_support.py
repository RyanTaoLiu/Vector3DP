"""Real CLI/geometry round trips; no neural stack or legacy tree fixtures."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from uuid import uuid4

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algorithms.curvedSupport.curvedSupport import ExtendSupportField, RunCurvedSupportJob, GenerateCurvedSupportLayers, PreviewCurvedSupportTree, CreateCurvedSupportTree,OptimizeConservativeSupportField,LoadConservativeSupportField,LoadPairedSupportLayers
from utils.curvedSupport import JOBS, export_tetra, load_job, validate_inputs
from utils.bambuExport import read_export_path


class CurvedSupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = JOBS / ("validation_" + uuid4().hex[:8])
        cls.folder.mkdir(parents=True)

    def tetra(self):
        volume = pv.ImageData(dimensions=(4, 4, 5), spacing=(1, 1, 1), origin=(-1.5, -1.5, 0)).to_tetrahedra()
        volume['height'] = volume.points[:, 2].copy()
        return volume

    def test_shared_schedule_covers_support_below_rotated_model_scalar_range(self):
        from utils.curvedSupport import BUNDLE
        sys.path.insert(0, str(BUNDLE/'runtime'))
        try:
            from SupportGenerationCurved.layers import extend_schedule
        finally:
            sys.path.pop(0)
        original = np.array([.15, .16, .18, .20])
        extended, report = extend_schedule(original, [.06, .24])
        self.assertLessEqual(extended[0], .06)
        self.assertGreaterEqual(extended[-1], .24)
        offset = report['original_model_index_offset']
        np.testing.assert_array_equal(extended[offset:offset+len(original)], original)
        self.assertTrue(np.all(np.diff(extended) > 0))
        unchanged, info = extend_schedule(original, [.16, .19])
        np.testing.assert_array_equal(unchanged, original)
        self.assertEqual((info['prepended_levels'], info['appended_levels']), (0, 0))
        # A support branch occupying lower scalar values was entirely omitted
        # by the model-only schedule; the extended schedule actually slices it.
        branch = pv.ImageData(dimensions=(2, 8, 2), spacing=(1., .01, 1.), origin=(0., .06, 0.)).to_tetrahedra()
        branch['scalar'] = branch.points[:, 1]
        self.assertEqual(branch.contour(original, scalars='scalar').n_cells, 0)
        self.assertGreater(branch.contour(extended, scalars='scalar').n_cells, 0)
        with self.assertRaisesRegex(ValueError, 'maximum layer count'):
            extend_schedule(original, [-10, 10], maximum_count=5)

    def test_layer_thread_controls_are_per_worker_and_migrate_old_settings(self):
        params = GenerateCurvedSupportLayers.Parameters()
        self.assertTrue(params.trim_pair_pruning)
        self.assertEqual((params.layer_workers, params.vtk_threads_per_worker), (8,1))
        migrated = GenerateCurvedSupportLayers.Parameters(layer_workers=4, geometry_threads=8)
        self.assertEqual(migrated.vtk_threads_per_worker, 2)
        old_single = GenerateCurvedSupportLayers.Parameters(geometry_threads=8)
        self.assertEqual((old_single.layer_workers, old_single.vtk_threads_per_worker), (1,8))
        with self.assertRaises(ValueError):
            GenerateCurvedSupportLayers.Parameters(vtk_threads_per_worker=0)
        with self.assertRaises(ValueError):
            GenerateCurvedSupportLayers.Parameters(geometry_threads=0)
        with self.assertRaisesRegex(ValueError, 'Maximum trunk diameter'):
            GenerateCurvedSupportLayers.Parameters(branch_diameter=6, maximum_trunk_diameter=5)

    def test_safe_vtk_budget_reports_requested_and_effective_threads(self):
        from utils.curvedSupport import BUNDLE
        sys.path.insert(0,str(BUNDLE/'runtime'))
        try:
            from SupportGenerationCurved.tree_geometry import configure_geometry_threads
        finally:
            sys.path.pop(0)
        report=configure_geometry_threads(8)
        self.assertEqual(report['requested_threads'],8)
        self.assertEqual(report['effective_threads'],1 if sys.platform=='win32' else 8)
        if sys.platform=='win32':self.assertEqual(report['backend'],'Sequential')
        configure_geometry_threads(1)

    def test_distance_batches_preserve_signed_float32_values_and_return_copies(self):
        from utils.curvedSupport import BUNDLE
        sys.path.insert(0,str(BUNDLE/'runtime'))
        try:
            from SupportGenerationCurved.tree_geometry import sample_mesh_distance,configure_geometry_threads
        finally:
            sys.path.pop(0)
        from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
        from vtkmodules.vtkFiltersGeneral import vtkSampleImplicitFunctionFilter
        import gc
        configure_geometry_threads(1)
        function=vtkImplicitPolyDataDistance();function.SetInput(pv.Cube().triangulate())
        sampler=vtkSampleImplicitFunctionFilter();sampler.SetImplicitFunction(function);sampler.SetComputeGradients(False)
        scratch=pv.PolyData();rng=np.random.default_rng(2810);retained=[]
        for index in range(60):
            points=rng.uniform(-1,1,((33,200,1,65,32)[index%5],3))
            expected=np.asarray([function.EvaluateFunction(p) for p in points],dtype=np.float32)
            result=sample_mesh_distance(function,sampler,points,scratch)
            np.testing.assert_array_equal(result,expected)
            retained.append((result,expected))
            del points
            if index%10==0:gc.collect()
        for actual,expected in retained:np.testing.assert_array_equal(actual,expected)

    def test_prepared_model_volume_reuses_loaded_data_without_mutating_field(self):
        from unittest.mock import patch
        from utils.curvedSupport import BUNDLE
        sys.path.insert(0,str(BUNDLE/'runtime'))
        try:
            from SupportGenerationCurved.compatible_export import model_volume
        finally:
            sys.path.pop(0)
        source=self.tetra();source.points=np.asarray(source.points,dtype=np.float32)
        path=self.folder/'prepared_model.vtu';source.save(path)
        surface=source.extract_surface(algorithm='dataset_surface').triangulate()
        expected,name=model_volume(path,surface,path)
        original_points=source.points.copy();original_arrays=set(source.point_data)
        with patch('SupportGenerationCurved.compatible_export.pv.read',side_effect=AssertionError('Unexpected duplicate VTU read')):
            actual,loaded_name=model_volume(path,surface,path,_loaded_volume=source)
        self.assertEqual(name,loaded_name)
        np.testing.assert_array_equal(actual.points,expected.points)
        np.testing.assert_array_equal(actual.cells,expected.cells)
        np.testing.assert_array_equal(actual['height'],expected['height'])
        actual['compatible_scalar']=np.arange(actual.n_points,dtype=float)
        self.assertEqual(set(source.point_data),original_arrays)
        self.assertEqual(source.points.dtype,np.dtype(np.float32))
        np.testing.assert_array_equal(source.points,original_points)

    def test_fast_trimming_preserves_inside_values_and_membership(self):
        from utils.curvedSupport import BUNDLE
        sys.path.insert(0, str(BUNDLE/'runtime'))
        try:
            from SupportGenerationCurved.tree_geometry import TaperedTree, CachedLayerField
        finally:
            sys.path.pop(0)
        # Include long trunks, short terminal tapers and model-rooted bridges.
        segments = np.array([[0,1,0, 0,40,0, 1,.6,0],
                             [0,4,0, 2,4,0, .4,.2,1],
                             [20,1,0, 20,3,0, 2,1,2]], dtype=float)
        geometry = TaperedTree(segments, pv.Cube().triangulate(), [0,1,0], 0, .3, .3,
                              terminal_cap='rounded')
        points = np.random.default_rng(42).uniform([-4,-1,-4], [24,42,4], (4000,3))
        points = np.vstack((points, [[0,20,0], [2,4,0], [20,2,0], [1,20,0]]))
        distances = np.full(len(points), 10.)
        before = geometry.evaluate(points, distances=distances)
        geometry.prune_pairs = True
        after = geometry.evaluate(points, distances=distances)
        np.testing.assert_array_equal(before <= 0, after <= 0)
        np.testing.assert_allclose(before[before <= 0], after[before <= 0], rtol=0, atol=1e-12)
        cached = CachedLayerField(geometry)
        first = cached.evaluate(points)
        evaluated = cached.evaluated
        np.testing.assert_array_equal(cached.evaluate(points[::-1]), first[::-1])
        self.assertEqual(cached.evaluated, evaluated)

    def test_merged_trunks_thicken_beyond_the_minimum_branch_radius(self):
        from utils.curvedSupport import BUNDLE
        sys.path.insert(0, str(BUNDLE/'runtime'))
        try:
            from SupportGenerationCurved.skeleton_geometry import sweep_rows
        finally:
            sys.path.pop(0)
        points = np.array([[x,8.,z] for x in (-1.,0.,1.) for z in (-1.,0.,1.)] +
                          [[0.,6.,0.],[0.,3.,0.],[0.,0.,0.]])
        edges = np.array([[2,i,9] for i in range(9)] + [[2,9,10],[2,10,11]])
        skeleton = pv.PolyData(points, lines=edges.ravel())
        rows, _, _, sizing = sweep_rows(skeleton,9,base_radius=1.2,tip_radius=.6,maximum_radius=2.5)
        np.testing.assert_allclose(rows[-2,6:8], [2.5,2.5])
        np.testing.assert_allclose(rows[:9,7], .6)
        self.assertEqual(sizing['maximum_body_radius_mm'], 2.5)
        old, _, _, _ = sweep_rows(skeleton,9,base_radius=1.2,tip_radius=.6,maximum_radius=1.2)
        self.assertTrue(np.all(rows[-2,6:8] > old[-2,6:8]))

    def test_gradual_widening_grows_single_stems_and_respects_cap_and_tips(self):
        from utils.curvedSupport import BUNDLE
        sys.path.insert(0, str(BUNDLE/'runtime'))
        try:
            from SupportGenerationCurved.skeleton_geometry import sweep_rows
            from SupportGenerationCurved.bambu_sizing import branch_radius
        finally:
            sys.path.pop(0)
        graph = pv.PolyData(np.array([[0.,40,0],[0,30,0],[0,20,0],[0,0,0]]),
                            lines=np.array([2,0,1,2,1,2,2,2,3]))
        common = dict(base_radius=1.2,tip_radius=.6,maximum_radius=2.5,
                      plate=0,platform_base_radius_factor=1.8)
        plain, _, _, _ = sweep_rows(graph,1,**common)
        wide, _, _, report = sweep_rows(graph,1,**common,branch_sizing='bambu',branch_diameter_angle=5)
        np.testing.assert_allclose(plain[:3,6],1.2)
        np.testing.assert_allclose(wide[:3,6],np.minimum(2.5,branch_radius([10,20,40],2.4,5)))
        self.assertEqual(wide[0,7],.6)
        self.assertAlmostEqual(wide[-1,6],2.5*1.8)
        self.assertEqual(report['branch_sizing'],'bambu')
        zero, _, _, _ = sweep_rows(graph,1,**common,branch_sizing='bambu',branch_diameter_angle=0)
        np.testing.assert_allclose(zero,plain)
        self.assertTrue(GenerateCurvedSupportLayers.Parameters().gradual_widening)
        with self.assertRaises(ValueError):
            GenerateCurvedSupportLayers.Parameters(branch_diameter_angle=16)

    def test_platform_cap_is_independent_of_model_footed_branches_and_tips(self):
        from utils.curvedSupport import BUNDLE
        sys.path.insert(0,str(BUNDLE/'runtime'))
        from SupportGenerationCurved.skeleton_geometry import sweep_rows
        count=36
        seeds=np.array([[offset+x,80.,z] for offset in (0.,50.)
                        for x in range(6) for z in range(6)],float)
        points=np.vstack((seeds,[[2.5,60,2.5],[2.5,0,2.5],
                                [52.5,60,2.5],[52.5,10,2.5]]))
        edges=np.array([[2,i,72 if i<count else 74] for i in range(72)]+
                       [[2,72,73],[2,74,75]])
        graph=pv.PolyData(points,lines=edges.ravel())
        before=graph.points.copy()
        rows,_,model_roots,report=sweep_rows(graph,72,base_radius=1.2,tip_radius=.6,
            maximum_radius=2.5,maximum_platform_radius=4.,plate=0.,
            platform_base_radius_factor=1.8,planar_platform_bases=True)
        # Branches with equal contact populations have different caps solely
        # because one reaches the platform and the other ends on the model.
        np.testing.assert_allclose(rows[72,6:8],[4.,4.])
        self.assertEqual(rows[73,7],2.5)
        np.testing.assert_allclose(rows[:72,7],.6)
        np.testing.assert_allclose(rows[-1,6:8],[7.2,4.])
        np.testing.assert_allclose(model_roots,[[52.5,10,2.5]])
        np.testing.assert_array_equal(graph.points,before)
        self.assertEqual(report['maximum_platform_body_radius_mm'],4.)
        self.assertEqual(report['maximum_model_body_radius_mm'],2.5)
        no_feet,_,_,_=sweep_rows(graph,72,base_radius=1.2,tip_radius=.6,
            maximum_radius=2.5,maximum_platform_radius=4.,plate=0.)
        self.assertEqual(no_feet[72,6],4.)
        defaults=GenerateCurvedSupportLayers.Parameters()
        self.assertEqual(defaults.maximum_platform_trunk_diameter,8.)
        self.assertEqual(defaults.maximum_trunk_diameter,5.)
        with self.assertRaises(ValueError):
            GenerateCurvedSupportLayers.Parameters(maximum_platform_trunk_diameter=2.)
        with self.assertRaisesRegex(ValueError,'explicit build plate'):
            sweep_rows(graph,72,maximum_platform_radius=6.)

    def test_larger_platform_cap_allows_gradual_widening_without_forcing_full_size(self):
        from utils.curvedSupport import BUNDLE
        sys.path.insert(0,str(BUNDLE/'runtime'))
        from SupportGenerationCurved.skeleton_geometry import sweep_rows
        graph=pv.PolyData(np.array([[0.,80,0],[0,60,0],[0,30,0],[0,0,0]]),
            lines=np.array([2,0,1,2,1,2,2,2,3]))
        rows,_,_,_=sweep_rows(graph,1,base_radius=1.2,tip_radius=.6,maximum_radius=2.5,
            maximum_platform_radius=6.,plate=0.,platform_base_radius_factor=1.8,
            branch_sizing='bambu',branch_diameter_angle=5.)
        self.assertLess(rows[0,6],rows[1,6])
        self.assertLess(rows[1,6],rows[2,6])
        self.assertLess(rows[0,6],6.)
        self.assertEqual(rows[2,6],6.)
        self.assertEqual(rows[0,7],.6)

    def test_platform_feet_use_trunk_radius_and_leave_model_roots_unchanged(self):
        from utils.curvedSupport import BUNDLE
        sys.path.insert(0, str(BUNDLE/'runtime'))
        try:
            from SupportGenerationCurved.skeleton_geometry import sweep_rows
        finally:
            sys.path.pop(0)
        points = np.array([[0.,5,0],[4,5,0],[0,3,0],[0,0,0],[4,3,0],[4,1,0]])
        graph = pv.PolyData(points, lines=np.array([[2,0,2],[2,2,3],[2,1,4],[2,4,5]]).ravel())
        graph.point_data['root_contact_radius'] = [0.,0,0,0,0,.8]
        bare, _, _, _ = sweep_rows(graph,2,base_radius=1.2,tip_radius=.2,maximum_radius=2.5,plate=0)
        rows, _, roots, report = sweep_rows(graph,2,base_radius=1.2,tip_radius=.2,maximum_radius=2.5,
            plate=0,platform_base_radius_factor=1.8,platform_base_height=.6)
        self.assertEqual(report['platform_root_count'], 1)
        self.assertEqual(report['platform_base_count'], 1)
        np.testing.assert_allclose(roots, [[4,1,0]])
        np.testing.assert_allclose(rows[-1,:6], [0,0,0,0,.6,0])
        np.testing.assert_allclose(rows[-1,6:8], [2.16,1.2])
        np.testing.assert_allclose(rows[2:4], bare[2:4])
        self.assertAlmostEqual(rows[1,6], 1.2)
        from SupportGenerationCurved.tree_geometry import TaperedTree
        geometry = TaperedTree(rows,pv.Cube(bounds=(20,22,20,22,20,22)).triangulate(),
            [0,1,0],0,.3,.3,terminal_cap='rounded')
        values = geometry.evaluate(np.array([[2.,0,0],[2.,-.01,0],[2.3,0,0]]))
        self.assertAlmostEqual(values[0],0,places=8)
        self.assertGreater(values[1],0)
        self.assertGreater(values[2],0)

    def test_spatial_roles_separate_unrelated_patches_and_first_layer_above_plate(self):
        from utils.curvedSupport import BUNDLE
        sys.path.insert(0,str(BUNDLE/'runtime'))
        try:
            from SupportGenerationCurved.spatial_roles import region_specs,classify_patches
        finally:
            sys.path.pop(0)
        geometry=SimpleNamespace(a=np.array([[10.,0,0],[0,.1,0]]),b=np.array([[10.,2,0],[0,.5,0]]),
            ra=np.array([2.,.2]),rb=np.array([1.,.2]),terminal=np.array([False,True]),
            model_bridge=np.array([False,False]),direction=np.array([0,1,0]),plate=0.,
            model_contact_roots=np.empty((0,3)))
        specs=region_specs([0.,.4,.8],[1,2],geometry,None,margin=.3)
        surface=pv.merge([pv.Plane(center=(x,.4,0),direction=(0,1,0),i_size=1,j_size=1,
                                   i_resolution=2,j_resolution=2).triangulate() for x in (0,10,20)])
        flags=classify_patches(surface,1,specs)
        centers=surface.cell_centers().points
        self.assertTrue(np.all(flags[centers[:,0]>19]==0))
        self.assertTrue(np.all(flags[(centers[:,0]>9)&(centers[:,0]<11)]==1))
        self.assertTrue(np.all((flags[centers[:,0]<1]&2)!=0))
        self.assertFalse(np.any(classify_patches(surface,2,specs)))
        # Export one scalar plane containing all three roles; no triangle may
        # be duplicated or lost when assigning independent support sublayers.
        classify_patches(surface,1,specs)
        from SupportGenerationCurved.compatible_export import export_compatible
        folder=self.folder/('mixed_roles_'+uuid4().hex[:8]);folder.mkdir()
        source=folder/'slice.vtp';surface.save(source)
        model=pv.Cube(bounds=(30,32,0,2,-1,1)).triangulate()
        model_path=folder/'model.obj';model.save(model_path)
        export_compatible(model_path,model,[0.,.4,.8],[1],
            [dict(layer=1,scalar=.4,file=str(source))],folder)
        records=json.loads((folder/'support_layer_manifest.json').read_text())
        self.assertEqual({r['layer_role'] for r in records},{'regular','platform','contact'})
        self.assertEqual(sum(r['cells'] for r in records),surface.n_cells)
        self.assertEqual(len({r['sub_index'] for r in records}),3)
        for record in records:
            part=pv.read(record['file'])
            x=part.points[:,0]
            if record['layer_role']=='contact':self.assertLess(x.max(),1)
            elif record['layer_role']=='platform':self.assertTrue(np.all((x>9)&(x<11)))
            else:self.assertGreater(x.min(),19)
        geometry.model_contact_roots=np.array([[20.,.4,0]])
        landed=region_specs([0.,.4,.8],[1,2],geometry,None,margin=.3)
        self.assertTrue(any(s['flag']==6 and s['layers']==[1] for s in landed))
        base_flags=classify_patches(surface,1,landed)
        self.assertTrue(np.all(base_flags[centers[:,0]>19]==6))

    def test_platform_base_solid_is_flat_on_plate_and_layers_export(self):
        source = self.folder/('platform_fixture_'+uuid4().hex[:8])
        source.mkdir()
        volume = pv.ImageData(dimensions=(5,3,5),origin=(-2,4,-2)).to_tetrahedra()
        volume['scalar'] = volume.points[:,1].copy()
        volume.save(source/'field.vtu')
        model = volume.extract_surface(algorithm='dataset_surface').triangulate().clean()
        model.save(source/'model.obj')
        graph = pv.PolyData(np.array([[0.,3.7,0],[0,2,0],[0,0,0]]),lines=np.array([2,0,1,2,1,2]))
        graph.point_data['is_root'] = [0,0,1]
        graph.save(source/'support_centerlines.vtp')
        (source/'module_report.json').write_text(json.dumps({'unrooted_contacts':0,'seed_count':1,'clearance_mm':.3}))
        (source/'summary.json').write_text(json.dumps({'mesh':str(source/'model.obj')}))
        np.savetxt(source/'schedule.txt',np.arange(0,6.01,.5))
        job = source/'job.json'
        job.write_text(json.dumps({'output':'unused','pipeline':{
            'input':{'field_mode':'tetrahedral','mesh':'model.obj','tetrahedral_volume':'field.vtu',
                     'tetrahedral_scalar':'scalar','model_volume':'field.vtu','layer_values':'schedule.txt','skeleton_source':'.'},
            'settings':{'envelope_mode':'convex','spacing':1,'padding':2,'sample_count':100,'plate':0,
                        'export_compatible_layers':True,'export_envelope_layers':False,'all_layers':True,
                        'side_clearance':.3,'contact_gap':.3,'terminal_cap':'rounded','tip_radius':.2,
                        'branch_diameter':1.2,'maximum_trunk_diameter':5,'tree_spacing':.15,'geometry_threads':1,'layer_workers':1,
                        'platform_base_radius_factor':1.8,'platform_base_height':.6,
                        'branch_sizing':'bambu','branch_diameter_angle':5,
                        'planar_platform_bases':True,'platform_base_layer_height':getattr(self,'base_step',.2)}}}))
        result = RunCurvedSupportJob().run(RunCurvedSupportJob.Parameters(config_file=job,output_folder=self.folder,display_build_axis='y'))
        solid = result['Support solid']
        self.assertAlmostEqual(float(solid.points[:,1].min()),0,places=7)
        plane = solid.points[np.abs(solid.points[:,1])<1e-7]
        self.assertGreater(len(plane), 3)
        # The flat patch's rim is grid-sampled, so it is smaller than the
        # analytic 2.16mm footprint. It must still exceed the old tip-based
        # footprint (0.72mm); exact implicit bounds are checked separately.
        self.assertGreater(np.ptp(plane[:,0]),1.)
        self.assertGreater(len(result['Support layers']),0)
        out = read_export_path(solid,'curved_support_output')
        report = json.loads((out/'tree_geometry_report.json').read_text())
        self.assertEqual(report['sweep_sizing']['platform_base_count'],1)
        self.assertEqual(report['sweep_sizing']['platform_root_count'],1)
        self.assertEqual(report['sweep_sizing']['branch_sizing'],'bambu')
        self.assertEqual(report['sweep_sizing']['branch_diameter_angle_degrees'],5)
        support=json.loads((out/'support_layer_manifest.json').read_text())
        self.assertTrue(any(r['is_platform_layer'] for r in support))
        self.assertTrue(any(r['is_contact_layer'] for r in support))
        self.assertTrue(all(r['role_classification']=='connected_patch_endpoint_proximity_v1' for r in support))
        bases=[r for r in support if r.get('is_planar_base_layer')]
        expected=[.3,.6] if getattr(self,'base_step',.2)==.3 else [.2,.4,.6]
        self.assertEqual(len(bases),len(expected))
        np.testing.assert_allclose([r['physical_height'] for r in bases],expected)
        for record in bases:
            plane=pv.read(record['file'])
            self.assertLess(np.ptp(plane.points[:,1]),1e-7)
            self.assertAlmostEqual(float(plane.points[:,1].mean()),record['physical_height'],places=6)
            self.assertEqual(record['main_index'],0)
        for record in support:
            if not record.get('is_planar_base_layer'):
                self.assertGreaterEqual(pv.read(record['file']).points[:,1].min(),.6-1e-6)
        self.platform_output=out

    def test_upward_regularization_turns_far_vectors_and_preserves_model_anchors(self):
        from utils.curvedSupport import BUNDLE
        sys.path.insert(0,str(BUNDLE/'runtime'))
        try:
            from SupportGenerationCurved.transfer import reconstruct
        finally:
            sys.path.pop(0)
        domain=pv.ImageData(dimensions=(9,6,3),spacing=(.75,1,.5)).to_tetrahedra()
        anchors=domain.points[:,0]<1e-8
        domain['model_anchor']=anchors.astype(np.uint8)
        domain['plate_distance']=domain.points[:,1]
        baseline=domain.points[:,0]+domain.points[:,1]
        gradients=np.tile([1.,1.,0.],(int(anchors.sum()),1))
        values,vector,_,report=reconstruct(domain,baseline[anchors],gradients,baseline,
            upward_length=.8,upward_ramp=2.,platform_upward=True)
        np.testing.assert_allclose(vector[anchors],gradients,atol=1e-9)
        np.testing.assert_allclose(values[anchors],baseline[anchors],atol=1e-9)
        far=domain.points[:,0]>4
        alignment=vector[far,1]/np.linalg.norm(vector[far],axis=1)
        self.assertGreater(float(np.mean(alignment)),.95)
        self.assertTrue(report['upward_regularization']['platform_upward'])
        self.assertGreater(report['upward_regularization']['platform_fixed_nodes'],0)

    def test_physical_base_thickness_is_not_clamped_by_platform_fallback_cap(self):
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
        self.base_step=.3
        self.test_platform_base_solid_is_flat_on_plate_and_layers_export()
        paths=ProjectedModelSupportToolpaths().run(ProjectedModelSupportToolpaths.Parameters(
            compatible_folder=self.platform_output,output_folder=self.folder,build_axis='y',pattern='contours',
            layer_workers=1,support_width=.2,filled_support_wall_width=0,support_contours=1,platform_contours=1,contact_contours=1,max_height=.2))
        heights=Path(str(paths.field_data['pipeline_heights'][0]))
        metadata=json.loads((heights/'batch_3axis.meta.json').read_text())
        bases=[r for r in metadata['layers'] if r.get('is_planar_base_layer')]
        self.assertEqual(len(bases),2)
        for record in bases:
            rows=np.loadtxt(heights/record['output_path_file'],ndmin=2)
            np.testing.assert_allclose(rows[:,6],.3,atol=1e-6)
            self.assertEqual(record['height_measurement'],'physical_planar_base_thickness')

    def test_combined_interface_uses_threshold_warning_for_ambiguous_roof(self):
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
        from algorithms.toolpathExport.bambuA1 import BambuA1Export
        self.test_platform_base_solid_is_flat_on_plate_and_layers_export()
        params=ProjectedModelSupportToolpaths.Parameters(compatible_folder=self.platform_output,
            # This affine-Y fixture uses a physical 0.5 mm layer schedule.
            nominal_layer_height=.5,
            build_axis='y',pattern='contours',spacing=.4,resample_spacing=.3,boundary_count=1,
            layer_workers=1,support_width=.2,filled_support_wall_width=0,support_contours=1,platform_contours=1,contact_contours=1,
            contact_min_fill_area=0,contact_flow=.5,output_folder=self.folder)
        paths=ProjectedModelSupportToolpaths().run(params)
        processed=Path(str(paths.field_data['pipeline_heights'][0]))
        metadata=json.loads((processed/'batch_3axis.meta.json').read_text())
        self.assertTrue(metadata['support_model']['same_material'])
        layers=metadata['layers']
        self.assertEqual({e['part'] for e in layers},{'model','support'})
        self.assertTrue(any(e['is_platform_layer'] for e in layers if e['part']=='support'))
        self.assertTrue(any(e['is_contact_layer'] for e in layers if e['part']=='support'))
        base_layers=[e for e in layers if e.get('is_planar_base_layer')]
        self.assertEqual(len(base_layers),3)
        for entry in base_layers:
            rows=np.loadtxt(processed/entry['output_path_file'],ndmin=2)
            np.testing.assert_allclose(rows[:,1],entry['physical_height'],atol=1e-7)
            np.testing.assert_allclose(rows[:,6],.2,atol=1e-6)
            self.assertTrue(np.all(rows[:,4]>.99))
        for main in {e['layer_main'] for e in layers}:
            parts=[e['part'] for e in layers if e['layer_main']==main]
            if 'model' in parts:self.assertNotIn('support',parts[parts.index('model'):])
        archive=self.folder/'combined.gcode.3mf'
        # Ambiguous support now receives the explicit threshold fallback. Keep
        # its missing geometry proof visible, while allowing machine export.
        self.assertEqual(metadata['support_validation']['unresolved_points'],0)
        self.assertGreater(metadata['support_validation']['threshold_fallback_points'],0)
        self.assertGreater(metadata['support_validation']['unverified_support_points'],0)
        sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'external_projected_pipeline/runtime'))
        try:from machine_gcode_export import assert_resolved_support_heights
        finally:sys.path.pop(0)
        assert_resolved_support_heights(metadata,start_main=0,end_main=max(e['layer_main'] for e in layers))

    def test_actual_menu_and_parameter_dialogs(self):
        from PyQt5.QtWidgets import QApplication, QMenu
        from algorithms.algorithmManager import AlgorithmManager
        from algorithms.algorithmWidget import AlgorithmWidget
        from components.meshView.meshTreeModel import MeshTreeModel
        from utils.meshType import meshType
        self.__class__.qt_app = QApplication.instance() or QApplication([])
        model = MeshTreeModel()
        model.add_mesh(self.tetra(), 'Field volume', meshType.TETRA)
        manager = AlgorithmManager(model=model)
        menu = QMenu()
        manager.set_actions_for_menu(menu)
        classes = (ExtendSupportField, GenerateCurvedSupportLayers, RunCurvedSupportJob, PreviewCurvedSupportTree, CreateCurvedSupportTree,OptimizeConservativeSupportField,LoadConservativeSupportField,LoadPairedSupportLayers)
        def branch(*path):
            result = menu
            for label in path:
                result = next(action.menu() for action in result.actions() if action.text() == label)
            return {action.text() for action in result.actions() if action.menu() is None}
        self.assertEqual(branch('Slicing','Field generation','Support','Grid-based'),
            {OptimizeConservativeSupportField.displayName()})
        self.assertEqual(branch('Slicing','Field generation','Support','Mesh-based'),{ExtendSupportField.displayName()})
        self.assertEqual(branch('Slicing','Support geometry','Field-guided trees'),{CreateCurvedSupportTree.displayName()})
        self.assertEqual(branch('Inspection','Support geometry'),{PreviewCurvedSupportTree.displayName()})
        self.assertIn(RunCurvedSupportJob.displayName(),branch('Jobs','Run saved configuration'))
        self.assertTrue({LoadConservativeSupportField.displayName(),LoadPairedSupportLayers.displayName()}.issubset(branch('Jobs','Open saved result')))
        self.assertEqual(branch('Slicing','Layer extraction','Model + support'),{GenerateCurvedSupportLayers.displayName()})
        for cls in classes:
            widget = AlgorithmWidget(cls, model=model)
            if cls not in (PreviewCurvedSupportTree,LoadConservativeSupportField,LoadPairedSupportLayers):
                self.assertIsNotNone(widget.param_root.child('output_folder'))
            self.assertNotIn('pipeline_folder', cls.Parameters.model_fields)
            if cls in (ExtendSupportField, CreateCurvedSupportTree,OptimizeConservativeSupportField):
                self.assertEqual(widget.field_selector.currentText(), 'height')
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
        widget=AlgorithmWidget(ProjectedModelSupportToolpaths,model=model)
        for field in ('support_width','contact_density','contact_flow','platform_contours','compatible_folder'):
            self.assertIsNotNone(widget.param_root.child(field))
            widget.close()

    def test_create_tree_from_model_then_generate_layers_without_legacy_inputs(self):
        volume = pv.merge([pv.ImageData(dimensions=(9,9,2), origin=(-4,-4,0)).to_tetrahedra(),
                           pv.ImageData(dimensions=(5,5,3), origin=(-2,-2,4)).to_tetrahedra()])
        volume['curved'] = volume.points[:,2] + .02*volume.points[:,0]**2
        source_points = volume.points.copy()
        tree = CreateCurvedSupportTree().run(CreateCurvedSupportTree.Parameters(
            output_folder=self.folder, clearance=.2, step=.5, max_steps=50, contact_spacing=2, merge_distance=2),
            mesh=SimpleNamespace(pv_mesh=volume), field_name='curved')
        np.testing.assert_array_equal(volume.points, source_points)
        self.assertGreater(tree.n_lines, 0)
        folder = read_export_path(tree, 'curved_support_skeleton_source')
        report = json.loads((folder/'module_report.json').read_text())
        self.assertGreater(report['seed_count'], 0)
        self.assertEqual(report['unrooted_contacts'], 0)
        self.assertEqual(report['field_mode'], 'tetrahedral')
        self.assertFalse((folder/'envelope_field.vtu').exists())
        self.assertFalse((folder/'support_layers').exists())
        self.assertFalse((folder/'tree.vtp').exists())
        params = GenerateCurvedSupportLayers.Parameters(output_folder=self.folder, envelope_mode='convex',
            spacing=1, padding=2, tree_spacing=.5, layer_spacing=.5, branch_diameter=1.2,
            gradual_widening=True, branch_diameter_angle=7)
        params.tree_preview = SimpleNamespace(pv_mesh=tree)
        result = GenerateCurvedSupportLayers().run(params)
        self.assertGreater(result['Support solid'].n_cells, 0)
        self.assertGreater(len(result['Support layers']), 0)
        self.assertGreater(len(result['Model layers']), 0)
        out = read_export_path(result['Support solid'],'curved_support_output')
        sizing = json.loads((out/'tree_geometry_report.json').read_text())['sweep_sizing']
        self.assertEqual(sizing['branch_sizing'],'bambu')
        self.assertEqual(sizing['branch_diameter_angle_degrees'],7)
        self.assertEqual(sizing['maximum_platform_body_radius_mm'],4)

    def test_saved_adaptive_tip_metadata_reaches_solid_and_layer_export(self):
        volume=pv.merge([pv.ImageData(dimensions=(9,9,2),origin=(-4,-4,0)).to_tetrahedra(),
                         pv.ImageData(dimensions=(5,5,3),origin=(-2,-2,4)).to_tetrahedra()])
        volume['curved']=volume.points[:,2]+.02*volume.points[:,0]**2
        tree=CreateCurvedSupportTree().run(CreateCurvedSupportTree.Parameters(
            output_folder=self.folder,clearance=.2,step=.5,max_steps=50,contact_spacing=2,merge_distance=2),
            mesh=SimpleNamespace(pv_mesh=volume),field_name='curved')
        source=read_export_path(tree,'curved_support_skeleton_source')
        report=json.loads((source/'module_report.json').read_text())
        graph=pv.read(source/'support_centerlines.vtp');before=graph.points.copy()
        radius=np.zeros(graph.n_points);radius[:report['seed_count']]=1.
        transition=np.zeros(graph.n_points);transition[:report['seed_count']]=3.
        graph['adaptive_tip_radius']=radius;graph['adaptive_tip_transition_mm']=transition
        graph.save(source/'support_centerlines.vtp')
        params=GenerateCurvedSupportLayers.Parameters(output_folder=self.folder,envelope_mode='convex',
            spacing=1,padding=2,tree_spacing=.5,layer_spacing=.5,branch_diameter=1.2,
            gradual_widening=True,branch_diameter_angle=5)
        params.tree_preview=SimpleNamespace(pv_mesh=tree)
        result=GenerateCurvedSupportLayers().run(params)
        out=read_export_path(result['Support solid'],'curved_support_output')
        sizing=json.loads((out/'tree_geometry_report.json').read_text())['sweep_sizing']
        self.assertEqual(sizing['adaptive_tip_profile']['seed_radius_max_mm'],1.)
        self.assertGreater(sizing['adaptive_tip_profile']['changed_nodes'],0)
        self.assertGreater(result['Support solid'].n_cells,0)
        self.assertGreater(len(result['Support layers']),0)
        np.testing.assert_array_equal(pv.read(source/'support_centerlines.vtp').points,before)

    def test_stalled_creation_is_visible_and_blocks_normal_layers(self):
        volume = pv.merge([pv.ImageData(dimensions=(9,9,2), origin=(-4,-4,0)).to_tetrahedra(),
                           pv.ImageData(dimensions=(5,5,3), origin=(-2,-2,4)).to_tetrahedra()])
        volume['height'] = volume.points[:,2].copy()
        tree = CreateCurvedSupportTree().run(CreateCurvedSupportTree.Parameters(
            output_folder=self.folder, routing_strategy='progressive', max_steps=1, reroute_stalled=False), mesh=SimpleNamespace(pv_mesh=volume), field_name='height')
        self.assertGreater(int(tree.field_data['unrooted_contacts'][0]), 0)
        self.assertTrue(np.any(tree.point_data['is_stalled']))
        # This case tests explicit strict routing. New dialogs default to
        # skipping unrooted contacts, which is covered by the next test.
        params = GenerateCurvedSupportLayers.Parameters(output_folder=self.folder,skip_unrooted_contacts=False)
        params.tree_preview = SimpleNamespace(pv_mesh=tree)
        with self.assertRaisesRegex(ValueError, 'unrooted contacts'):
            GenerateCurvedSupportLayers().run(params)
        from utils.curvedSupport import execute_skeleton, new_job
        folder = read_export_path(tree, 'curved_support_skeleton_source')
        original = (folder/'support_centerlines.vtp').read_bytes()
        pipeline = load_job(folder.parent/'job.json')
        recovered = execute_skeleton(pipeline, new_job(self.folder), 'z',
            ['--reroute-source',folder,'--reroute-time-budget',.5])
        recovery_folder = read_export_path(recovered, 'curved_support_skeleton_source')
        report = json.loads((recovery_folder/'module_report.json').read_text())
        self.assertTrue(report['recovery_enabled'])
        self.assertIn('stalled_recovery', report)
        self.assertLessEqual(report['unrooted_contacts'], int(tree.field_data['unrooted_contacts'][0]))
        self.assertEqual(report['model_lift_review_recommended'], bool(report['unrooted_contacts']))
        self.assertEqual((folder/'support_centerlines.vtp').read_bytes(), original)

    def test_skip_unrooted_omits_failed_components_without_mutating_saved_tree(self):
        from utils.curvedSupport import BUNDLE
        sys.path.insert(0,str(BUNDLE/'runtime'))
        try:
            from SupportGenerationCurved.skeleton_geometry import load_skeleton,omit_unrooted,sweep_rows
        finally:
            sys.path.pop(0)
        folder=self.folder/'mixed_rooted_stalled';folder.mkdir()
        graph=pv.PolyData(np.array([[0.,4,0],[4,4,0],[4.5,4,0],[8,4,0],
            [0,0,0],[4.2,3,0],[4.2,2,0]]),lines=np.array([2,0,4,2,1,5,2,2,5,2,5,6]))
        graph.point_data['is_root']=[0,0,0,0,1,0,0]
        graph.point_data['is_stalled']=[0,0,0,1,0,0,1]
        graph.save(folder/'support_centerlines.vtp')
        report=dict(seed_count=4,unrooted_contacts=3,rooted_contacts=1,clearance_mm=.3)
        (folder/'module_report.json').write_text(json.dumps(report))
        original=(folder/'support_centerlines.vtp').read_bytes()
        with self.assertRaisesRegex(ValueError,'stalled contacts'):load_skeleton(folder)
        kept,details=load_skeleton(folder,skip_unrooted=True)
        np.testing.assert_array_equal(kept.point_data['source_node_id'],[0,4])
        self.assertEqual(details['seed_count'],1)
        self.assertEqual(details['excluded_contact_ids'],[1,2,3])
        self.assertEqual(details['excluded_segments'],3)
        rows,_,_,_=sweep_rows(kept,details['seed_count'],base_radius=1.2,tip_radius=.6,maximum_radius=2.5)
        self.assertEqual(len(rows),1)
        self.assertEqual((folder/'support_centerlines.vtp').read_bytes(),original)
        broken=graph.copy();broken.point_data['is_root']=np.zeros(graph.n_points,dtype=np.uint8)
        with self.assertRaisesRegex(ValueError,'No rooted contacts'):omit_unrooted(broken,report)
        self.assertTrue(GenerateCurvedSupportLayers.Parameters().skip_unrooted_contacts)

    def test_creation_rejects_invalid_bands_and_no_overhang(self):
        with self.assertRaisesRegex(ValueError, 'must exceed'):
            CreateCurvedSupportTree().run(CreateCurvedSupportTree.Parameters(near_band=3, vertical_distance=1))
        with self.assertRaisesRegex(RuntimeError, 'No usable overhang contacts'):
            CreateCurvedSupportTree().run(CreateCurvedSupportTree.Parameters(output_folder=self.folder),
                mesh=SimpleNamespace(pv_mesh=self.tetra()), field_name='height')

    def test_tree_preview_needs_no_field_or_slicing_and_preserves_file(self):
        source = self.folder / 'preview_only'
        source.mkdir()
        original = pv.PolyData(np.array([[1.,4.,2.], [1.,0.,2.]]), lines=np.array([2,0,1]))
        original.point_data['is_stalled'] = [1,0]
        path = source/'support_centerlines.vtp'
        original.save(path)
        before = path.read_bytes()
        result = PreviewCurvedSupportTree().run(PreviewCurvedSupportTree.Parameters(skeleton_folder=source))
        np.testing.assert_allclose(result.points, [[1,-2,4],[1,-2,0]])
        np.testing.assert_array_equal(result['is_stalled'], [1,0])
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(read_export_path(result, 'curved_support_skeleton_source'), source)
        self.assertEqual(sorted(p.name for p in source.iterdir()), ['support_centerlines.vtp'])

    def test_adapter_rejects_invalid_fields_and_preserves_source(self):
        volume = self.tetra()
        source = volume.points.copy()
        folder = self.folder / 'adapter'
        folder.mkdir()
        export_tetra(volume, 'height', 'z', folder)
        np.testing.assert_array_equal(volume.points, source)
        result = pv.read(folder / 'model_field.vtu')
        np.testing.assert_allclose(result['scalar'], result.points[:, 1])
        with self.assertRaisesRegex(ValueError, 'point scalar'):
            export_tetra(volume, 'missing', 'z', folder)
        volume['height'][:] = 0
        with self.assertRaisesRegex(ValueError, 'must vary'):
            export_tetra(volume, 'height', 'z', folder)

    def test_tetra_field_cli_and_saved_job_replay(self):
        params = ExtendSupportField.Parameters(output_folder=self.folder, envelope_mode='convex',
            spacing=1.5, padding=2, sample_count=100, layer_spacing=1, preview_layers=3)
        result = ExtendSupportField().run(params, mesh=SimpleNamespace(pv_mesh=self.tetra()), field_name='height')
        envelope = result['Envelope field (diagnostic)']
        self.assertEqual(envelope.active_scalars_name, 'scalar')
        self.assertTrue(np.isfinite(envelope['scalar']).all())
        self.assertIn('Model layers', result)
        self.assertNotIn('Support solid', result)
        for layer in result['Model layers']:
            self.assertEqual(layer.n_lines, 0)
            self.assertLess(np.ptp(layer.points[:, 2]), 1e-5)
            self.assertEqual(str(layer.field_data['part'][0]), 'model')
        output = read_export_path(envelope, 'curved_support_output')
        summary = json.loads((output / 'summary.json').read_text())
        self.assertEqual(summary['field_mode'], 'tetrahedral')
        self.assertTrue(summary['validation']['finite'])
        replay = RunCurvedSupportJob().run(RunCurvedSupportJob.Parameters(
            config_file=output.parent / 'job.json', output_folder=self.folder))
        self.assertEqual(len(replay['Model layers']), len(result['Model layers']))

    def test_gradient_envelope_and_strict_model_domain(self):
        params = ExtendSupportField.Parameters(output_folder=self.folder, envelope_mode='gradient',
            trajectory_region='all', spacing=1.5, padding=2, sample_count=100, layer_spacing=1, preview_layers=3)
        result = ExtendSupportField().run(params, mesh=SimpleNamespace(pv_mesh=self.tetra()), field_name='height')
        self.assertGreater(result['Envelope field (diagnostic)'].n_cells, 0)
        # Boundary roundoff fallback must not turn into an exterior-field extension.
        import importlib.util
        from utils.curvedSupport import BUNDLE
        path = BUNDLE / 'runtime/SupportGenerationVoxel/model_field.py'
        spec = importlib.util.spec_from_file_location('curved_model_domain_test', path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        output = read_export_path(result['Envelope field (diagnostic)'], 'curved_support_output')
        field = module.TetrahedralVertexField(output.parent/'model_field.vtu', 'scalar')
        scalar, _ = field.evaluate_scalars_and_gradients([[1.5+1e-12, 2, 0]])
        self.assertAlmostEqual(scalar[0], 2)
        with self.assertRaisesRegex(ValueError, 'outside tetrahedral'):
            field.evaluate_scalars_and_gradients([[100.,100.,100.]])

    def test_full_saved_skeleton_solid_and_compatible_layers(self):
        source = self.folder / 'saved_skeleton'
        source.mkdir()
        # Two closed model components with an empty gap: one known rooted strut.
        mesh = pv.merge([pv.Cube(bounds=(-2,2,0,1,-2,2)).triangulate(),
                         pv.Cube(bounds=(-2,2,4,6,-2,2)).triangulate()])
        model = source / 'model.obj'
        mesh.save(model)
        centerlines = pv.PolyData(np.array([[0.,4.,0.], [0.,1.,0.]]), lines=np.array([2,0,1]))
        centerlines.save(source / 'support_centerlines.vtp')
        (source / 'module_report.json').write_text(json.dumps({'unrooted_contacts':0, 'seed_count':1, 'clearance_mm':.2}))
        (source / 'summary.json').write_text(json.dumps({'mesh':str(model)}))
        np.savetxt(source / 'schedule.txt', np.arange(0,6.01,.5))
        job = source / 'job.json'
        job.write_text(json.dumps({'output':'unused', 'pipeline':{
            'input':{'field_mode':'analytic_y','mesh':'model.obj','skeleton_source':'.','layer_values':'schedule.txt'},
            'settings':{'envelope_mode':'convex','spacing':1,'padding':2,'sample_count':100,
                        'export_compatible_layers':True,'export_envelope_layers':False,'all_layers':True,
                        'side_clearance':.2,'contact_gap':.2,'terminal_cap':'rounded','tip_radius':.6,
                        'branch_diameter':1.2,'tree_spacing':.5,'geometry_threads':1,'layer_workers':1}}}))
        pipeline = load_job(job)
        self.assertEqual(Path(pipeline['input']['mesh']), model)
        validate_inputs(pipeline)
        result = RunCurvedSupportJob().run(RunCurvedSupportJob.Parameters(config_file=job, output_folder=self.folder))
        self.assertGreater(result['Support solid'].n_cells, 0)
        self.assertGreater(len(result['Support layers']), 0)
        self.assertGreater(len(result['Model layers']), 0)
        for layer in result['Support layers']:
            self.assertEqual(layer.field_data['part'][0], 'support')
            self.assertIn('layer_role_flags', layer.field_data)
        output = read_export_path(result['Support solid'], 'curved_support_output')
        summary = json.loads((output/'summary.json').read_text())
        self.assertTrue(summary['validation']['affine_regression_passed'])
        self.assertFalse(summary['tree_geometry']['new_tree_planning'])
        self.assertTrue((source / 'support_centerlines.vtp').is_file())
        # No legacy tree.vtp, routing_paths, contacts or neural files were needed.
        self.assertFalse((source / 'tree.vtp').exists())
        # Exercise the actual FEM transfer/slicing branch as well as analytic-Y.
        volume = pv.merge([pv.ImageData(dimensions=(5,2,5), origin=(-2,0,-2)).to_tetrahedra(),
                           pv.ImageData(dimensions=(5,3,5), origin=(-2,4,-2)).to_tetrahedra()])
        volume['scalar'] = volume.points[:,1] + .02 * volume.points[:,0] ** 2
        volume.save(source/'field.vtu')
        config = json.loads(job.read_text())
        config['pipeline']['input'].update(field_mode='tetrahedral', tetrahedral_volume='field.vtu',
            tetrahedral_scalar='scalar', model_volume='field.vtu')
        config['pipeline']['settings']['support_field_mode'] = 'relaxed'
        job.write_text(json.dumps(config))
        preview = PreviewCurvedSupportTree().run(PreviewCurvedSupportTree.Parameters(skeleton_folder=source))
        params = GenerateCurvedSupportLayers.Parameters(
            tetrahedral_volume=source/'field.vtu', layer_values=source/'schedule.txt',
            output_folder=self.folder, envelope_mode='convex', spacing=1, padding=2, clearance=.2,
            branch_diameter=1.2, tree_spacing=.5, display_build_axis='y')
        params.tree_preview = SimpleNamespace(pv_mesh=preview)
        curved = GenerateCurvedSupportLayers().run(params)
        self.assertGreater(len(curved['Support layers']), 0)
        self.assertGreater(curved['Support solid'].n_cells, 0)
        self.assertTrue(any(np.ptp(layer.points[:,2]) > .005 for layer in curved['Model layers']))
        out = read_export_path(curved['Support solid'], 'curved_support_output')
        parallel = json.loads((out/'tree_geometry_report.json').read_text())
        self.assertEqual(parallel['vtk_threads_per_worker'], 1)
        self.assertEqual(parallel['sweep_sizing']['maximum_body_radius_mm'], 2.5)
        self.assertLessEqual(parallel['layer_workers'], 8)
        # An explicit count stays per-worker when only one layer is selected.
        one = GenerateCurvedSupportLayers.Parameters(tetrahedral_volume=source/'field.vtu',
            layer_values=source/'schedule.txt', skeleton_folder=source, output_folder=self.folder,
            envelope_mode='convex', spacing=1, padding=2, clearance=.2, branch_diameter=1.2,
            tree_spacing=.5, all_layers=False, preview_layers=1, layer_workers=4, vtk_threads_per_worker=2)
        capped = GenerateCurvedSupportLayers().run(one)
        out = read_export_path(capped['Support solid'], 'curved_support_output')
        parallel = json.loads((out/'tree_geometry_report.json').read_text())
        self.assertEqual(parallel['layer_workers'], 1)
        self.assertEqual(parallel['vtk_threads_per_worker'], 1 if sys.platform == 'win32' else 2)
        self.assertEqual(parallel['requested_vtk_threads_per_worker'], 2)


if __name__ == '__main__':
    unittest.main()
