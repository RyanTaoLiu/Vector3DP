"""Mesh-only support-hole reconstruction and optional layer scalar correction."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import hashlib,json,sys,time
import numpy as np
import pyvista as pv
import shapely

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'external_projected_pipeline/runtime'),str(ROOT/'CurvedSupportGenerator/runtime')]
import support_hole_repair as repair
from mesh_hole_repair import boundary_patch
from batch_generate_projected_hybrid_paths import ProjectedSurfaceLifter
from mesh_distance_workflow import load_obj_mesh
from connected_patch_planner import _write_obj


def annulus(path,*,size=.4):
    polygon=shapely.Polygon([[-2,-2],[2,-2],[2,2],[-2,2]],
        holes=[[[-size,-size],[size,-size],[size,size],[-size,size]]])
    triangles=shapely.get_parts(shapely.constrained_delaunay_triangles(polygon))
    xz=np.asarray([np.asarray(t.exterior.coords)[:3] for t in triangles]).reshape(-1,2)
    vertices=np.c_[xz[:,0],.2+.03*xz[:,0]*xz[:,1],xz[:,1]]
    vertices,inverse=np.unique(vertices,axis=0,return_inverse=True)
    faces=inverse.reshape(-1,3)
    _write_obj(path,vertices,faces)
    return vertices,faces


def prepare(folder,*,size=.4,model_near=False,method='mesh',workers=1):
    mesh=folder/'meshes';mesh.mkdir();source=mesh/'0_0.obj';v,f=annulus(source,size=size)
    model=folder/'model.vtp'
    pv.Cube(center=(0,.2,0) if model_near else (20,20,20),x_length=.5,y_length=.5,z_length=.5).triangulate().save(model)
    output=folder/'out';output.mkdir()
    # A deliberately unrelated scalar label tests that mesh mode never assumes
    # source vertices agree with a field; no field files exist in this fixture.
    entry=dict(part='support',combined_mesh='0_0.obj',scalar=123.,is_platform_layer=False)
    contexts,report=repair.prepare_repair([entry],mesh,output,
        dict(width=.5,hole_repair=dict(enabled=True,method=method,cache_enabled=False)),
        dict(model_volume_source=str(model),contact_gap=.4,side_clearance=.4),
        dict(nominal_layer_height=.2),base_dir=folder,workers=workers)
    return source,v,f,contexts,report,output


class MeshHoleRepairTests(TestCase):
    def test_numerical_holes_are_not_catalogued_for_an_unrepresentable_patch(self):
        with TemporaryDirectory() as tmp:
            source,v,f,contexts,report,_=prepare(Path(tmp),size=1e-6)
            self.assertEqual(report['approved_hole_occurrences'],0)
            self.assertEqual(report['numerical_holes_ignored'],1)
            wrapped,_=repair.bind_repair(ProjectedSurfaceLifter.build(v,f),contexts['0_0.obj'])
            self.assertEqual(wrapped.mask_count,0)

    def test_saved_nanometre_ring_does_not_abort_a_mesh_run(self):
        with TemporaryDirectory() as tmp:
            angle=np.arange(6)*np.pi/3
            xy=np.c_[.8e-6*np.cos(angle),.8e-6*np.sin(angle)]
            polygon=shapely.Polygon([[-2,-2],[2,-2],[2,2],[-2,2]],holes=[xy])
            triangles=shapely.get_parts(shapely.constrained_delaunay_triangles(polygon))
            vertices2=np.asarray([np.asarray(t.exterior.coords)[:3] for t in triangles]).reshape(-1,2)
            vertices=np.c_[vertices2[:,0],np.full(len(vertices2),.2),vertices2[:,1]]
            base=ProjectedSurfaceLifter.build(vertices,np.arange(len(vertices)).reshape(-1,3))
            ring=np.c_[xy[:,0],np.full(6,.2),xy[:,1]];ring=np.vstack((ring,ring[:1]))
            context=dict(settings=dict(method='mesh'),regions={repair.patch_identity(base):polygon.wkb_hex},
                holes=[dict(xy=ring[:,[0,2]].tolist(),ring=ring.tolist())])
            file=Path(tmp)/'context.json';file.write_text(json.dumps(context))
            wrapped,region=repair.bind_repair(base,file)
            self.assertEqual(wrapped.mask_count,0);self.assertTrue(region.equals(polygon))

    def test_touching_one_vertex_does_not_transfer_another_components_hole(self):
        with TemporaryDirectory() as tmp:
            source,v,f,contexts,report,_=prepare(Path(tmp));base=ProjectedSurfaceLifter.build(v,f)
            context=json.loads(Path(contexts['0_0.obj']).read_text());hole=context['holes'][0]
            first=np.asarray(hole['ring'])[0];vertices=np.array([first,first+[1,0,0],first+[0,0,1]])
            other=ProjectedSurfaceLifter.build(vertices,np.array([[0,1,2]]))
            polygon=shapely.Polygon(vertices[:,[0,2]])
            context['regions'][repair.patch_identity(other)]=polygon.wkb_hex
            file=Path(tmp)/'other.json';file.write_text(json.dumps(context))
            wrapped,region=repair.bind_repair(other,file)
            self.assertEqual(wrapped.mask_count,0);self.assertTrue(region.equals(polygon))

    def test_unavailable_patch_leaves_the_original_hole_unfilled(self):
        with TemporaryDirectory() as tmp:
            with patch('mesh_hole_repair.boundary_patch',side_effect=ValueError('Singular patch')):
                source,v,f,contexts,report,_=prepare(Path(tmp))
            self.assertEqual(report['unavailable_hole_repairs'],1)
            self.assertEqual(report['approved_hole_occurrences'],0)
            wrapped,region=repair.bind_repair(ProjectedSurfaceLifter.build(v,f),contexts['0_0.obj'])
            self.assertFalse(shapely.covers(region,shapely.Point(0,0)))
            self.assertEqual(wrapped.mask_count,0)

    def test_unavailable_patch_stays_protected_on_catalogue_cache_hits(self):
        with TemporaryDirectory() as tmp:
            source,v,f,contexts,report,_=prepare(Path(tmp));settings=dict(report['settings'],
                catalogue_cache_enabled=True,catalogue_cache_directory=str(Path(tmp)/'cache'),catalogue_cache_revision='unavailable-test')
            entry=dict(part='support',combined_mesh='0_0.obj',scalar=123.,is_platform_layer=False)
            with patch('mesh_hole_repair.boundary_patch',side_effect=ValueError('Singular patch')):
                first=repair._catalog((str(source),entry,settings))
            with patch('mesh_hole_repair.boundary_patch',side_effect=AssertionError('Expected cache hit')):
                cached=repair._catalog((str(source),entry,settings))
            self.assertTrue(cached['catalogue_cache']['hit'])
            self.assertTrue(cached['holes'][0]['protected'])
            self.assertEqual(cached['holes'][0]['repair_unavailable_reason'],'Singular patch')

    def test_boundary_triangulation_retains_exact_vertices_and_heights(self):
        ring=np.array([[-.4,.3,-.4],[.4,.4,-.4],[.4,.6,.4],[-.4,.5,.4],[-.4,.3,-.4]])
        vertices,faces=boundary_patch([dict(ring=ring.tolist())])
        self.assertTrue(all(any(np.array_equal(p,q) for q in ring) for p in vertices))
        self.assertEqual(len(faces),2)
        base=ProjectedSurfaceLifter.build(vertices,faces)
        lifted,ambiguous,_=base.lift(ring[:,:][:,[0,2]])
        np.testing.assert_allclose(lifted,ring,atol=1e-12);self.assertEqual(ambiguous,0)

    def test_mesh_mode_does_not_load_a_field_and_reference_matches_path_lifting(self):
        with TemporaryDirectory() as tmp,patch.object(repair,'_geometry_context',side_effect=AssertionError('No field allowed')):
            source,v,f,contexts,report,output=prepare(Path(tmp))
            self.assertEqual(report['status'],'prepared');self.assertEqual(report['approved_hole_occurrences'],1)
            self.assertIsNone(report['settings']['field_source'])
            original=source.read_bytes();base=ProjectedSurfaceLifter.build(v,f)
            wrapped,region=repair.bind_repair(base,contexts['0_0.obj'])
            points=np.array([[0,0],[.1,-.2],[-1.,1.]])
            xyz,ambiguous,_=wrapped.lift(points);self.assertEqual(ambiguous,0)
            path=repair.save_reference_addition(wrapped,output,'0_0')
            rv,rf=load_obj_mesh(path);reference=ProjectedSurfaceLifter.build(rv,rf)
            np.testing.assert_allclose(reference.lift(points[:2])[0],xyz[:2],atol=1e-12)
            self.assertEqual(wrapped.report()['field_lift_points'],0)
            self.assertEqual(source.read_bytes(),original)

    def test_large_and_model_near_holes_are_preserved(self):
        for args in [dict(size=1.1),dict(model_near=True)]:
            with self.subTest(args=args),TemporaryDirectory() as tmp:
                _,_,_,_,report,_=prepare(Path(tmp),**args)
                self.assertEqual(report['approved_hole_occurrences'],0)

    def test_new_patch_cannot_cross_model_even_when_boundary_is_distant(self):
        with TemporaryDirectory() as tmp:
            source,v,f,contexts,_,output=prepare(Path(tmp))
            wrapped,_=repair.bind_repair(ProjectedSurfaceLifter.build(v,f),contexts['0_0.obj'])
            with patch.object(repair,'_distances',return_value=np.array([0.])):
                with self.assertRaisesRegex(ValueError,'model keepout'):wrapped.lift([[0,0]])

    def test_field_method_still_requires_its_saved_field(self):
        with TemporaryDirectory() as tmp:
            _,_,_,contexts,report,_=prepare(Path(tmp),method='field')
            self.assertEqual(report['status'],'unavailable');self.assertEqual(contexts,{})

    def test_mesh_catalogue_cache_is_method_specific_and_reusable(self):
        from support_preflight_cache import Probe
        with TemporaryDirectory() as tmp:
            source,_,_,_,report,_=prepare(Path(tmp))
            settings=dict(report['settings'],catalogue_cache_enabled=True,
                catalogue_cache_directory=str(Path(tmp)/'cache'),catalogue_cache_revision='test')
            entry=dict(combined_mesh='0_0.obj',scalar=123.)
            first=repair._catalog((str(source),entry,settings))
            with patch.object(repair,'_context',side_effect=AssertionError('Cache should avoid model queries')):
                second=repair._catalog((str(source),entry,settings))
            self.assertTrue(second['catalogue_cache']['hit'])
            self.assertEqual(first['holes'],second['holes'])
            self.assertNotEqual(Probe(source,entry,settings).key,Probe(source,entry,dict(settings,method='field')).key)

    def test_spawned_mesh_preflight_does_not_require_a_field(self):
        with TemporaryDirectory() as tmp:
            _,_,_,contexts,report,_=prepare(Path(tmp),workers=2)
            self.assertEqual(report['approved_hole_occurrences'],1)
            self.assertIn('0_0.obj',contexts)

    def test_model_mutation_invalidates_mesh_repair(self):
        with TemporaryDirectory() as tmp:
            _,_,_,_,report,_=prepare(Path(tmp))
            Path(report['settings']['model_source']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'source changed'):repair.verify_repair_sources(report)

    def test_actual_support_planner_uses_mesh_patch_and_exports_reference(self):
        from batch_generate_projected_manifest_support_paths import process_manifest_support_layer
        with TemporaryDirectory() as tmp:
            source,v,f,contexts,_,output=prepare(Path(tmp))
            settings=dict(spacing=.5,resample_spacing=.5,boundary_count=1,axis_mode='fixed',axis='x',
                hatch_angle_degrees=0.,model_lift=0.,planar_infill=dict(enabled=False))
            _,meta=process_manifest_support_layer(source,output,
                entry=dict(layer_main=0,is_contact_layer=True,is_platform_layer=False),
                support_config=dict(width=.5,contact=dict(contour_count=1,density=.25,min_fill_area=0)),hybrid_config=settings,
                repair_context=contexts['0_0.obj'])
            self.assertGreater(meta['path_point_count'],0)
            self.assertEqual(meta['support_hole_repair']['method'],'mesh_interpolation')
            self.assertEqual(meta['support_hole_repair']['field_lift_points'],0)
            self.assertEqual(len(meta['support_reference_additions']),1)


class MeshLayerPolicyTests(TestCase):
    def test_dialog_enables_saved_field_only_for_advanced_method(self):
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
        from algorithms.algorithmWidget import AlgorithmWidget
        from test_toolpath_job_defaults import Model
        widget=AlgorithmWidget(ProjectedModelSupportToolpaths,model=Model());self.addCleanup(widget.close)
        root=widget.param_root
        root.child('planning_approach').setValue('Projected')
        root.child('repair_small_support_holes').setValue(True)
        root.child('support_hole_repair_method').setValue('Mesh interpolation')
        self.assertTrue(root.child('support_hole_repair_method').opts['enabled'])
        self.assertFalse(root.child('support_repair_field_source').opts['enabled'])
        root.child('support_hole_repair_method').setValue('Saved field (advanced)')
        self.assertTrue(root.child('support_repair_field_source').opts['enabled'])
        root.child('repair_small_support_holes').setValue(False)
        self.assertFalse(root.child('support_repair_field_source').opts['enabled'])
        root.child('planning_approach').setValue('Surface-field (experimental)')
        self.assertFalse(root.child('support_hole_repair_method').opts['enabled'])

    def test_new_interface_defaults_and_explicit_advanced_choices(self):
        from algorithms.curvedSupport.curvedSupport import GenerateCurvedSupportLayers
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
        self.assertFalse(GenerateCurvedSupportLayers.Parameters().correct_layer_scalar)
        params=ProjectedModelSupportToolpaths.Parameters()
        self.assertTrue(params.repair_small_support_holes)
        self.assertEqual(params.support_hole_repair_method,'Mesh interpolation')
        self.assertEqual(ProjectedModelSupportToolpaths.Parameters(support_hole_repair_method='Saved field (advanced)').support_hole_repair_method,'Saved field (advanced)')

    def test_mesh_layer_mode_reports_error_without_invoking_projection(self):
        from SupportGenerationCurved import saved_field_layers as layers
        surface=pv.Plane(center=(0,.2,0),direction=(0,1,0),i_resolution=1,j_resolution=1).triangulate()
        class Field:
            def evaluate_scalars(self,p):return np.full(len(p),.25)
            def evaluate_scalars_and_gradients(self,p):raise AssertionError('No correction gradients needed')
        with TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'layer_metadata').mkdir()
            state=dict(settings=dict(correct_layer_scalar=False),output=root,schedule=np.array([0,.1,.2]),
                shape=None,active=None,bases=None,regions=[],roles={},field=Field())
            generated=dict(surface=surface,manifest=dict(layer=1,scalar=.1,file='original.vtp'),
                vertex_bad=0,centroid_bad=0,timing={})
            with patch.object(layers,'_STATE',state),patch.object(layers.tg,'extract_one_layer',return_value=generated), \
                 patch('SupportGenerationCurved.layer_projection.project_layer',side_effect=AssertionError('Projection disabled')):
                result=layers.extract(1)
            self.assertEqual(result['record']['file'],'original.vtp')
            self.assertFalse(result['record']['layer_scalar_correction_enabled'])
            self.assertTrue(result['record']['layer_scalar_error_exceeds_budget'])
            self.assertFalse(result['record']['layer_field_geometry_validated'])
