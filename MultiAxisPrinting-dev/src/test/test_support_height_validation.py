"""Physical height gates, fork rejection and bounded older-contact recovery."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import igl
import numpy as np
import pyvista as pv

PACKAGES = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(PACKAGES), str(PACKAGES / 'external_projected_pipeline/runtime')]
from support_height_validation import HeightValidator, MaterialSolid, resolve_height_settings, build_reference_catalog
from extrusion_height import LayerKey
from connected_patch_planner import _write_obj
from batch_compute_manifest_support_heights import run_manifest_height_stage, _compute_manifest_height_group
from external_projected_pipeline import api
import run_surface_pipeline as pipeline
from machine_gcode_export import assert_resolved_support_heights
from mesh_distance_workflow import load_obj_mesh


class SupportHeightValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup); self.root = Path(self.temp.name)

    def config(self, nominal=.2, **overrides):
        validation = dict(enabled=True,ambiguous_height_policy='error')
        validation.update(overrides)
        return resolve_height_settings(dict(nominal_layer_height=nominal, max_height=None,
            nearest_direct_height=None, support_validation=validation))

    def plane(self, y, x=0., half=2.):
        return np.array([[x-half,y,-half],[x+half,y,-half],[x+half,y,half],[x-half,y,half]]), np.array([[0,2,1],[0,3,2]],np.int64)

    def catalog(self, records):
        result=[]
        for main, sub, y, metadata, x, half in records:
            v,f=self.plane(y,x,half);path=self.root/f'{main}_{sub}.obj';_write_obj(path,v,f)
            result.append(dict(main=main,sub=sub,path=str(path),metadata=metadata,lower=v.min(0).tolist(),upper=v.max(0).tolist()))
        return result

    def validate(self, records, *, point=(0.,1.,0.), height=.5, source=None, normal=(0.,1.,0.), nominal=.2, platform=False, recent=False, **overrides):
        settings=self.config(nominal,**overrides)
        catalog=self.catalog(records)
        validator=HeightValidator(settings['support_validation'],catalog,
            contact_config=dict(enabled=True,gap=.3,max_query_distance=2.),max_platform_height=settings['max_height'])
        recent_refs={}
        if recent:
            for r in catalog:
                v,f=load_obj_mesh(r['path']);tree=igl.AABB();tree.init(v,f)
                recent_refs[(r['main'],r['sub'])]=(v,f,r['metadata'],tree)
        rows=np.array([[*point,*normal,height]],float)
        report=validator.validate(rows,source=source or dict(part='model',scalar=10.),key=LayerKey(10,0),
            recent=recent_refs,platform_mask=np.array([platform]),output_path=self.root/'10_0_3axis.txt')
        return rows,report

    def test_thresholds_scale_with_physical_thickness(self):
        for nominal in (.1,.2,.3):
            c=self.config(nominal)
            self.assertAlmostEqual(c['max_height'],1.5*nominal)
            self.assertAlmostEqual(c['nearest_direct_height'],1.5*nominal)
            self.assertAlmostEqual(c['support_validation']['check_height'],1.75*nominal)
            self.assertAlmostEqual(c['support_validation']['max_bead_height'],1.5*nominal)
            self.assertNotIn('max_support_angle_degrees',c['support_validation'])

    def test_absolute_override_and_legacy_config_remain_explicit(self):
        c=resolve_height_settings(dict(nominal_layer_height=.1,max_height=.25,nearest_direct_height=.22))
        self.assertEqual(c['max_height'],.25);self.assertEqual(c['nearest_direct_height'],.22)
        self.assertEqual(resolve_height_settings(dict(max_height=.3))['max_height'],.3)
        self.assertEqual(resolve_height_settings(dict(nearest_direct_height=0))['nearest_direct_height'],0)

    def test_invalid_settings_rejected(self):
        for nominal in (0.,-1.,float('nan'),float('inf')):
            with self.assertRaises(ValueError):self.config(nominal)
        for field,value in (('check_height_factor',0),('max_bead_height_factor',float('nan')),
                            ('normal_miss_tolerance_degrees',-1),
                            ('normal_miss_tolerance_degrees',91),('normal_miss_tolerance_degrees',float('nan'))):
            with self.assertRaises(ValueError):self.config(**{field:value})
        with self.assertRaises(ValueError):resolve_height_settings(dict(support_validation=dict(enabled=True)))

    def test_low_corrected_heights_do_not_query_geometry_or_load_solid(self):
        with patch('support_height_validation.load_obj_mesh',side_effect=AssertionError('expensive path')):
            rows,r=self.validate([],height=.198,model_solid=str(self.root/'missing.obj'))
        self.assertEqual(r['checked_points'],0);self.assertEqual(rows[0,6],.198)

    def test_gate_is_strict_and_scales(self):
        for nominal,height in ((.2,.3),(.3,.45)):
            _,r=self.validate([],nominal=nominal,height=height)
            self.assertEqual(r['checked_points'],0)

    def test_default_policy_assigns_threshold_without_claiming_support_proof(self):
        settings=resolve_height_settings(dict(nominal_layer_height=.2,support_validation=dict(enabled=True)))
        self.assertEqual(settings['support_validation']['ambiguous_height_policy'],'threshold')
        rows,r=self.validate([],height=.1,platform=True,ambiguous_height_policy='threshold')
        self.assertAlmostEqual(rows[0,6],.3)
        self.assertEqual(r['unresolved_points'],0)
        self.assertEqual(r['threshold_fallback_points'],1)
        self.assertEqual(r['unverified_support_points'],1)
        with np.load(self.root/r['diagnostic_file']) as d:
            self.assertTrue(d['resolved'][0]);self.assertTrue(d['threshold_fallback'][0])
            self.assertFalse(d['support_verified'][0])

    def test_ambiguous_threshold_scales_and_does_not_keep_a_lower_estimate(self):
        for nominal in (.1,.2,.3):
            rows,r=self.validate([],height=.05,platform=True,nominal=nominal,ambiguous_height_policy='threshold')
            self.assertAlmostEqual(rows[0,6],1.5*nominal)
            self.assertEqual(r['threshold_fallback_points'],1)

    def test_missing_or_nonpositive_height_estimate_uses_threshold(self):
        for height in (0.,-1.,float('nan'),float('inf')):
            rows,r=self.validate([],height=height,ambiguous_height_policy='threshold')
            self.assertEqual(r['unresolved_points'],0)
            self.assertEqual(r['invalid_height_points'],0)
            self.assertEqual(r['threshold_fallback_points'],1)
            self.assertAlmostEqual(rows[0,6],.3)

    def test_malformed_normal_is_not_repaired_by_a_height_fallback(self):
        rows,r=self.validate([],height=.2,normal=(0.,0.,0.),ambiguous_height_policy='threshold')
        self.assertEqual(r['unresolved_points'],1)
        self.assertEqual(r['threshold_fallback_points'],0)

    def test_threshold_policy_keeps_valid_model_normal_actual_height(self):
        rows,r=self.validate([(9,0,.4,dict(part='model'),0.,2.)],height=.6,recent=True,
            ambiguous_height_policy='threshold')
        self.assertAlmostEqual(rows[0,6],.6)
        self.assertEqual(r['threshold_fallback_points'],0)
        self.assertEqual(r['uncapped_model_normal_points'],1)

    def test_cache_counters_distinguish_reuse_load_and_eviction(self):
        records=[(i,0,.1*i,dict(part='model'),0.,2.) for i in range(33)]
        catalog=self.catalog(records);settings=self.config()
        # Exercise a deliberate 32-entry budget; production now also has a
        # byte budget and a larger default to avoid this exact working-set churn.
        settings['support_validation']['reference_cache_max_entries']=32
        validator=HeightValidator(settings['support_validation'],catalog)
        first=validator._reference(0,{})
        self.assertIs(validator._reference(0,{}),first)
        for i in range(1,33):validator._reference(i,{})
        self.assertEqual(validator.cache_stats['older_reference_mesh_loads'],33)
        self.assertEqual(validator.cache_stats['older_reference_cache_hits'],1)
        self.assertEqual(validator.cache_stats['older_reference_cache_evictions'],1)
        self.assertEqual(len(validator.cache),32)
        self.assertIs(validator._reference(0,{(0,0):first}),first)
        self.assertEqual(validator.cache_stats['recent_reference_reuses'],1)
        self.assertGreaterEqual(validator.cache_stats['older_reference_tree_build_seconds'],0.)

    def contact_fallback_worker(self, distance=.6, half=.05):
        # A tilted normal hits this small roof, but a vertical ray misses it.
        # Thus the first pass has a capped bed fallback, superseded by contact.
        normal=np.array([-.6,.8,0.]);point=np.array([0.,1.,0.])
        roof=point-distance*normal
        vertices,faces=self.plane(roof[1],roof[0],half)
        mesh=self.root/'1_0.obj';_write_obj(mesh,vertices,faces)
        path=self.root/'2_0.txt';np.savetxt(path,[[*point,*normal]])
        metadata=dict(part='support',is_contact_layer=True,scalar=1.)
        catalog=[dict(main=1,sub=0,path=str(mesh),metadata=metadata,
            lower=vertices.min(0).tolist(),upper=vertices.max(0).tolist())]
        job=dict(key=LayerKey(2,0),path_path=path,source_layer=dict(part='model',scalar=2.),
            reference_items=[(LayerKey(1,0),mesh)],reference_metadata=[metadata])
        settings=self.config()
        return _compute_manifest_height_group([job],
            contact_config=dict(enabled=True,direction_mode='model_normal',gap=.4,max_query_distance=2.),
            validation_config=settings['support_validation'],validation_catalog=catalog,
            output_dir=self.root,platform_value=0.,max_platform_height=.3,
            nearest_direct_height=.3,model_lift=0.,model_lift_axis='y',progress_interval=0.)[0]

    def test_resolved_normal_contact_does_not_repeat_recovery_for_stale_bed_flag(self):
        with patch.object(HeightValidator,'_reference',side_effect=AssertionError('redundant recovery')):
            result=self.contact_fallback_worker()
        self.assertAlmostEqual(np.loadtxt(result['output_path'])[6],.2)
        self.assertEqual(result['platform_support_count'],1)  # Original pass did fall back.
        self.assertEqual(result['contact_support_height']['selected_contact_points'],1)
        self.assertEqual(result['support_validation']['contact_platform_flags_cleared'],1)
        self.assertEqual(result['support_validation']['checked_points'],0)

    def test_contact_beyond_interface_reach_reuses_recent_bounds(self):
        result=self.contact_fallback_worker(distance=.8)
        self.assertEqual(result['support_validation']['checked_points'],1)
        # Gap .4 + nominal cap .3 cannot back a .8 mm normal separation.
        self.assertEqual(result['support_validation']['reference_mesh_queries'],0)
        self.assertEqual(result['support_validation']['unresolved_points'],1)
        self.assertAlmostEqual(np.loadtxt(result['output_path'])[6],.3)

    def test_failed_contact_does_not_clear_a_real_floating_platform_fallback(self):
        # Simulate a contact pass with no accepted hit: keep the fallback flag.
        with patch('batch_compute_manifest_support_heights.correct_contact_heights',
                   return_value=dict(selected_contact_points=0)):
            result=self.contact_fallback_worker()
        self.assertEqual(result['support_validation']['contact_platform_flags_cleared'],0)
        self.assertEqual(result['support_validation']['checked_points'],1)

    def test_recovers_older_contact_outside_two_main_indices(self):
        records=[(9,0,.8,dict(part='support',is_contact_layer=True),.8,.1),
                 (6,0,.5,dict(part='support',is_contact_layer=True),0.,2.)]
        rows,r=self.validate(records,height=1.564)
        self.assertAlmostEqual(rows[0,6],.2)
        self.assertEqual(r['recovered_points'],1);self.assertEqual(r['older_reference_layers'],['6_0'])

    def edge_contact(self,angle,vertical=.5):
        # x=0 normal ray misses; nearest point is on the patch's x-min edge.
        x=vertical*np.tan(np.deg2rad(angle))
        return [(6,0,1.-vertical,dict(part='support',is_contact_layer=True),x+.1,.1)]

    def test_normal_miss_within_three_degrees_uses_gap_corrected_height(self):
        for angle in (.5,1.,2.,3.):
            rows,r=self.validate(self.edge_contact(angle))
            expected=.5/np.cos(np.deg2rad(angle))-.3
            self.assertAlmostEqual(rows[0,6],expected)
            self.assertEqual(r['normal_miss_fallback_points'],1)
            self.assertEqual(r['normal_miss_actual_points'],1)
            self.assertEqual(r['normal_miss_cap_points'],0)
            self.assertEqual(r['unresolved_points'],0)

    def test_normal_miss_outside_actual_angle_uses_the_cap(self):
        for angle,tolerance in ((3.01,3.),(20.,3.),(1.01,1.)):
            rows,r=self.validate(self.edge_contact(angle),normal_miss_tolerance_degrees=tolerance)
            self.assertEqual(r['unresolved_points'],0)
            self.assertAlmostEqual(rows[0,6],.3)
            self.assertEqual(r['normal_miss_actual_points'],0)
            self.assertEqual(r['normal_miss_cap_points'],1)
            self.assertEqual(r['clamped_height_points'],1)

    def test_disabled_normal_miss_fallback_remains_flagged(self):
        rows,r=self.validate(self.edge_contact(.5),normal_miss_tolerance_degrees=0.)
        self.assertEqual(r['unresolved_points'],1)
        self.assertAlmostEqual(rows[0,6],.3)

    def test_normal_miss_beyond_old_45_degree_gate_uses_cap(self):
        for angle in (46.,60.,80.):
            vertical=.5*np.cos(np.deg2rad(angle))
            rows,r=self.validate(self.edge_contact(angle,vertical))
            self.assertEqual(r['unresolved_points'],0)
            self.assertAlmostEqual(rows[0,6],.3)
            self.assertEqual(r['normal_miss_cap_points'],1)

    def test_saved_45_degree_setting_no_longer_rejects_candidates(self):
        settings=self.config(max_support_angle_degrees=45.)
        self.assertNotIn('max_support_angle_degrees',settings['support_validation'])
        rows,r=self.validate(self.edge_contact(60.,vertical=.25),max_support_angle_degrees=45.)
        self.assertEqual(r['unresolved_points'],0)
        self.assertAlmostEqual(rows[0,6],.3)

    def test_far_angle_fallback_assigns_scaled_cap_even_for_lower_estimate(self):
        for nominal in (.1,.2,.3):
            cap=1.5*nominal
            vertical=(.3+.8*cap)*np.cos(np.deg2rad(10.))
            rows,r=self.validate(self.edge_contact(10.,vertical),nominal=nominal,height=.8)
            self.assertAlmostEqual(rows[0,6],cap)
            self.assertEqual(r['normal_miss_cap_points'],1)

    def test_normal_miss_caps_numerical_overshoot_at_scaled_height_limit(self):
        for nominal in (.1,.2,.3):
            angle=.5;cap=1.5*nominal
            distance=.3+cap+nominal*1e-4*.5
            vertical=distance*np.cos(np.deg2rad(angle))
            rows,r=self.validate(self.edge_contact(angle,vertical),nominal=nominal,height=.8)
            self.assertAlmostEqual(rows[0,6],cap)
            self.assertEqual(r['clamped_height_points'],1)

    def test_normal_miss_does_not_clamp_a_distant_surface_into_support(self):
        rows,r=self.validate(self.edge_contact(.5,3.))
        self.assertEqual(r['unresolved_points'],1)
        self.assertAlmostEqual(rows[0,6],.3)

    def test_contact_beyond_reach_uses_explicit_ambiguous_threshold_policy(self):
        rows,r=self.validate(self.edge_contact(.5,.9),ambiguous_height_policy='threshold')
        self.assertEqual(r['unresolved_points'],0)
        self.assertAlmostEqual(rows[0,6],.3)
        self.assertEqual(r['clamped_height_points'],1)


    def test_successful_exact_normal_query_precedes_near_normal_fallback(self):
        records=self.edge_contact(.5)+[(7,0,.45,dict(part='support',is_contact_layer=True),0.,2.)]
        rows,r=self.validate(records)
        self.assertAlmostEqual(rows[0,6],.25)
        self.assertEqual(r['normal_miss_fallback_points'],0)

    def test_missed_normal_uses_nearest_qualifying_candidate_for_angle_policy(self):
        farther=self.edge_contact(10.,vertical=.54)[0]
        farther=(7,*farther[1:])
        rows,r=self.validate(self.edge_contact(2.)+[farther])
        self.assertAlmostEqual(rows[0,6],.5/np.cos(np.deg2rad(2.))-.3)
        self.assertEqual(r['normal_miss_actual_points'],1)
        self.assertEqual(r['normal_miss_cap_points'],0)

    def test_surface_on_the_non_supporting_side_is_rejected(self):
        rows,r=self.validate([(9,0,1.1,dict(part='model'),.24,.02)])
        self.assertEqual(r['unresolved_points'],1);self.assertAlmostEqual(rows[0,6],.3)

    def test_model_normal_uses_actual_height_above_cap_inside_material(self):
        solid=self.root/'body.vtp';pv.Box(bounds=(-3,3,0,2,-3,3)).triangulate().save(solid)
        rows,r=self.validate([(9,0,.4,dict(part='model'),0.,2.)],height=.6,model_solid=str(solid))
        self.assertEqual(r['unresolved_points'],0);self.assertAlmostEqual(rows[0,6],.6)
        self.assertEqual(r['above_cap_model_normal_points'],1)
        self.assertEqual(r['clamped_height_points'],0)

    def test_recent_model_normal_can_exceed_fallback_search_radius(self):
        solid=self.root/'tall_body.vtp';pv.Box(bounds=(-3,3,.5,5,-3,3)).triangulate().save(solid)
        rows,r=self.validate([(9,0,1.,dict(part='model'),0.,2.)],point=(0.,4.,0.),height=3.,
            model_solid=str(solid),recent=True)
        self.assertEqual(r['unresolved_points'],0);self.assertAlmostEqual(rows[0,6],3.)
        self.assertEqual(r['above_cap_model_normal_points'],1)

    def test_contact_normal_beyond_interface_reach_is_unresolved_under_error_policy(self):
        rows,r=self.validate([(9,0,.1,dict(part='support',is_contact_layer=True),0.,2.)],height=.6)
        self.assertEqual(r['unresolved_points'],1);self.assertAlmostEqual(rows[0,6],.3)
        self.assertEqual(r['uncapped_model_normal_points'],0)

    def test_nearest_model_without_normal_hit_is_capped(self):
        x=.4*np.tan(np.deg2rad(10.))
        rows,r=self.validate([(9,0,.6,dict(part='model'),x+.1,.1)])
        self.assertEqual(r['unresolved_points'],0);self.assertAlmostEqual(rows[0,6],.3)
        self.assertEqual(r['uncapped_model_normal_points'],0)

    def test_estimate_between_cap_and_old_trigger_gets_normal_model_check(self):
        rows,r=self.validate([(9,0,.68,dict(part='model'),0.,2.)],height=.32)
        self.assertEqual(r['checked_points'],1);self.assertAlmostEqual(rows[0,6],.32)
        self.assertEqual(r['uncapped_model_normal_points'],1)

    def test_future_geometry_cannot_support_current_path(self):
        _,r=self.validate([(11,0,.8,dict(part='model'),0.,2.)])
        self.assertEqual(r['unresolved_points'],1)

    def test_ordinary_older_material_is_recovered(self):
        rows,r=self.validate([(6,0,.8,dict(part='model'),0.,2.)])
        self.assertAlmostEqual(rows[0,6],.2);self.assertEqual(r['unresolved_points'],0)

    def test_air_gap_not_subtracted_from_ordinary_support(self):
        rows,r=self.validate([(6,0,.5,dict(part='support'),0.,2.)])
        self.assertEqual(r['unresolved_points'],0)
        self.assertAlmostEqual(rows[0,6],.3)
        diagnostic=np.load(self.root/'10_0_3axis.height_validation.npz')
        self.assertAlmostEqual(diagnostic['candidate_bead_height'][0],.5)

    def test_support_footing_gets_gap_correction(self):
        rows,r=self.validate([(6,0,.5,dict(part='model'),0.,2.)],source=dict(part='support',is_model_base_layer=True,scalar=10.))
        self.assertAlmostEqual(rows[0,6],.2);self.assertEqual(r['unresolved_points'],0)

    def test_model_footing_beyond_interface_reach_is_not_uncapped_model_material(self):
        rows,r=self.validate([(6,0,.1,dict(part='model'),0.,2.)],height=.6,
            source=dict(part='support',is_model_base_layer=True,scalar=10.))
        self.assertAlmostEqual(rows[0,6],.3);self.assertEqual(r['unresolved_points'],1)
        self.assertEqual(r['above_cap_model_normal_points'],0)

    def test_same_material_obstruction_prevents_contact_gap_subtraction(self):
        rows,r=self.validate([(8,0,.5,dict(part='model'),0.,2.),
                           (9,0,.5,dict(part='support',is_contact_layer=True),0.,2.)])
        self.assertEqual(r['unresolved_points'],0)
        self.assertAlmostEqual(rows[0,6],.5)
        self.assertEqual(r['uncapped_model_normal_points'],1)

    def test_platform_cap_does_not_hide_floating_path(self):
        rows,r=self.validate([],height=.3,platform=True)
        self.assertEqual(r['checked_points'],1);self.assertEqual(r['unresolved_points'],1)
        # Preserve flagged input, rather than silently rewriting extrusion.
        self.assertEqual(rows[0,6],.3)

    def test_platform_cap_scales_at_smaller_layer_height(self):
        _,r=self.validate([],point=(0.,.2,0.),height=.15,platform=True,nominal=.1)
        self.assertEqual(r['unresolved_points'],1)
        _,r=self.validate([],point=(0.,.1,0.),height=.1,platform=True,nominal=.1)
        self.assertEqual(r['checked_points'],0)

    def test_fork_gap_requires_material_continuity_even_when_globally_connected(self):
        # Extrude a concave C-shaped polygon: two arms joined by a remote web.
        xy=np.array([[-2,.6],[2,.6],[2,1.1],[-2,1.1],[-2,.94],[1.5,.94],[1.5,.86],[-2,.86]])
        points=np.column_stack((xy,np.full(len(xy),-2.)))
        face=pv.PolyData(points,np.r_[len(points),np.arange(len(points))]).triangulate()
        solid=face.extrude((0,0,4),capping=True).triangulate().clean()
        self.assertEqual(solid.n_open_edges,0)
        self.assertEqual(solid.connectivity().cell_data['RegionId'].max(),0)
        path=self.root/'fork.vtp';solid.save(path)
        for lower in (.8,.65):
            rows,r=self.validate([(6,0,lower,dict(part='model'),0.,1.)],model_solid=str(path))
            self.assertEqual(r['unresolved_points'],1)
            self.assertAlmostEqual(rows[0,6],.3)
            self.assertEqual(r['uncapped_model_normal_points'],0)

    def test_material_solid_keeps_continuous_segment_and_rejects_crossing_air(self):
        solid=pv.Box(bounds=(-2,2,0,2,-2,2)).triangulate();path=self.root/'solid.vtp';solid.save(path)
        classifier=MaterialSolid(path)
        np.testing.assert_array_equal(classifier.continuous(np.array([[0,1.,0.],[0,1.,0.]]),
            np.array([[0,.8,0.],[0,-.2,0.]]),1e-5),[True,False])
        rows,r=self.validate([(6,0,.8,dict(part='model'),0.,1.)],model_solid=str(path))
        self.assertAlmostEqual(rows[0,6],.2);self.assertEqual(r['unresolved_points'],0)

    def test_material_boundary_segment_does_not_depend_on_inside_ray_ambiguity(self):
        solid=pv.Box(bounds=(-2,2,0,2,-2,2)).triangulate();path=self.root/'box.vtp';solid.save(path)
        classifier=MaterialSolid(path)
        starts=np.array([[0.,1.,2.],[0.,1.,2.001]])
        ends=np.array([[0.,.8,2.],[0.,.8,2.001]])
        with patch.object(classifier,'_contains',side_effect=lambda p:np.zeros(len(p),bool)):
            for _ in range(5):
                np.testing.assert_array_equal(classifier.continuous(starts,ends,2e-5),[True,False])

    def test_containment_is_repeatable_across_density_order_and_reversed_winding(self):
        surface=pv.Box(bounds=(-2,2,0,2,-2,2)).triangulate()
        points=np.array([[0.,1.,0.],[0.,1.,2.001],[1.99,.01,1.99],[-2.001,1.,0.]])
        expected=np.array([True,False,True,False])
        for reverse in (False,True):
            mesh=surface.flip_faces() if reverse else surface
            path=self.root/f'containment_{reverse}.vtp';mesh.save(path);classifier=MaterialSolid(path)
            for _ in range(5):
                np.testing.assert_array_equal(classifier._contains(points),expected)
                np.testing.assert_array_equal(classifier._contains(points[::-1]),expected[::-1])
                np.testing.assert_array_equal([classifier._contains(p[None,:])[0] for p in points],expected)

    def test_surface_proof_cannot_connect_across_a_coplanar_fork_gap(self):
        xy=np.array([[-2,.6],[2,.6],[2,1.1],[-2,1.1],[-2,.94],[1.5,.94],[1.5,.86],[-2,.86]])
        face=pv.PolyData(np.column_stack((xy,np.full(len(xy),-2.))),np.r_[len(xy),np.arange(len(xy))]).triangulate()
        solid=face.extrude((0,0,4),capping=True).triangulate().clean();path=self.root/'boundary_fork.vtp';solid.save(path)
        classifier=MaterialSolid(path)
        start=np.array([[-1.,1.,2.]]);end=np.array([[-1.,.7,2.]])
        # Midpoint is on a surface, but the segment crosses an 0.08 mm air gap.
        self.assertFalse(classifier._same_surface_triangle(start,end,2e-5)[0])
        with patch.object(classifier,'_contains',side_effect=lambda p:np.zeros(len(p),bool)):
            self.assertFalse(classifier.continuous(start,end,2e-5)[0])

    def test_declared_contact_gap_does_not_require_model_material_in_air(self):
        solid=pv.Box(bounds=(-2,2,.95,1.2,-2,2)).triangulate();path=self.root/'part.vtp';solid.save(path)
        rows,r=self.validate([(6,0,.5,dict(part='support',is_contact_layer=True),0.,1.)],model_solid=str(path))
        self.assertAlmostEqual(rows[0,6],.2);self.assertEqual(r['unresolved_points'],0)

    def test_unresolved_batch_blocks_machine_export_before_starting_process(self):
        source=self.root/'heights';source.mkdir()
        (source/'batch_3axis.meta.json').write_text(json.dumps(dict(support_validation=dict(unresolved_points=2))))
        with patch.object(api,'_execute',side_effect=AssertionError('export launched')):
            with self.assertRaisesRegex(ValueError,'2 unresolved'):
                api.export_bare(source,self.root/'bare')

    def test_direct_export_guard_checks_selected_range(self):
        metadata=dict(layers=[dict(layer_main=4,support_validation=dict(unresolved_points=2)),dict(layer_main=5)])
        with self.assertRaisesRegex(ValueError,'2 unresolved'):
            assert_resolved_support_heights(metadata,start_main=4,end_main=5)
        assert_resolved_support_heights(metadata,start_main=5,end_main=5)

    def test_cached_bounds_avoid_mesh_reads_and_apply_lift(self):
        key=LayerKey(1,0);path=self.root/'1_0.txt';path.write_text('0 .1 0 0 1 0\n')
        meshes={key:self.root/'1_0.obj'}
        layers=[dict(layer_main=1,layer_sub=0,part='model',path_point_count=1,
            source_mesh_bounds=[[-2,0,-2],[2,0,2]])]
        with patch.object(Path,'read_bytes',side_effect=AssertionError('unnecessary mesh read')):
            catalog=build_reference_catalog(meshes,{key:path},layers,lift=.4,bounds_mesh_dir=self.root)
        np.testing.assert_allclose(catalog[0]['lower'],[-2,.4,-2])
        self.assertNotIn('source_mesh_bounds',catalog[0]['metadata'])

    def test_model_only_stage_uses_scaled_cap_in_spawned_workers(self):
        meshes=self.root/'mesh';paths=self.root/'paths';meshes.mkdir();paths.mkdir();layers=[]
        for main,y in enumerate((.1,.2,.3)):
            v,f=self.plane(y);_write_obj(meshes/f'{main}_0.obj',v,f)
            np.savetxt(paths/f'{main}_0.txt',[[0,y,0,0,1,0]])
            layers.append(dict(layer_main=main,layer_sub=0,path_point_count=1,
                source_mesh_bounds=[v.min(0).tolist(),v.max(0).tolist()]))
        (paths/'batch_paths.meta.json').write_text(json.dumps(dict(width=.5,layers=layers,input_dir=str(meshes))))
        output=pipeline.run_height_stage(mesh_dir=meshes,path_dir=paths,output_dir=self.root/'heights',
            heights_cfg=dict(nominal_layer_height=.1,max_height=None,nearest_direct_height=None,layer_workers=2,
                support_validation=dict(enabled=True)),clean_output=False)
        for main in range(3):self.assertAlmostEqual(np.loadtxt(output/f'{main}_0_3axis.txt')[6],.1)
        metadata=json.loads((output/'batch_3axis.meta.json').read_text())
        self.assertEqual(metadata['support_validation']['unresolved_points'],0)
        self.assertAlmostEqual(metadata['max_platform_height'],.15)

    def test_manifest_integration_recovers_older_contact_and_writes_diagnostics(self):
        meshes=self.root/'mesh';paths=self.root/'paths';meshes.mkdir();paths.mkdir();layers=[]
        for main,sub,y,part,x in ((6,0,.5,'support',0.),(9,0,.8,'support',1.),(10,0,1.,'model',0.)):
            v,f=self.plane(y,x,.1 if main==9 else 2.);_write_obj(meshes/f'{main}_{sub}.obj',v,f)
            np.savetxt(paths/f'{main}_{sub}.txt',[[x,y,0.,0.,1.,0.]])
            layers.append(dict(layer_main=main,layer_sub=sub,scalar=float(main),part=part,
                is_contact_layer=part=='support',path_point_count=1))
        (paths/'batch_paths.meta.json').write_text(json.dumps(dict(layers=layers,width=.5,support_model=dict(same_material=True))))
        config=dict(nominal_layer_height=.2,max_height=None,nearest_direct_height=None,layer_workers=1,
            progress_interval_seconds=0,support_validation=dict(enabled=True),
            contact_support_height=dict(enabled=True,gap=.3,max_query_distance=2.))
        output=run_manifest_height_stage(mesh_dir=meshes,path_dir=paths,output_dir=self.root/'heights',config=config,clean=False)
        self.assertAlmostEqual(np.loadtxt(output/'10_0_3axis.txt')[6],.2)
        metadata=json.loads((output/'batch_3axis.meta.json').read_text())
        target=next(r for r in metadata['layers'] if r['layer_main']==10)
        self.assertEqual(target['support_validation']['recovered_points'],1)
        self.assertTrue((output/target['support_validation']['diagnostic_file']).is_file())
        self.assertAlmostEqual(metadata['max_platform_height'],.3)


if __name__=='__main__':unittest.main()
