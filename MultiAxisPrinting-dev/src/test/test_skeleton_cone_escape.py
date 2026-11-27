"""Fallback must find a side corridor without bypassing edge/contact rules."""
from pathlib import Path
import sys
import unittest
import time
from types import SimpleNamespace
import numpy as np
import pyvista as pv

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.curvedSupport import BUNDLE
sys.path.insert(0,str(BUNDLE/'runtime'))
from SupportGenerationCurved.progressive_skeleton import grow
from SupportGenerationCurved.stalled_recovery import platform_connection, recover_stalled


def field(points):
    return points[:,1],np.tile([0.,1.,0.],(len(points),1))


def corridor(points):
    drop=2.-points[:,1]
    free=(drop<=.005)|((points[:,2]>=.6*drop)&(np.abs(points[:,0])<.1))
    return np.where(free,10.,0.)


class RejectedWall:
    def outward(self,points):return np.tile([1.,0.,0.],(len(points),1))
    def __call__(self,points):return np.zeros(len(points),dtype=bool)
    def report(self):return {}


class ConeEscapeTests(unittest.TestCase):
    def test_side_corridor_found_and_every_edge_constraint_retained(self):
        tree,report=grow([[0.,2.,0.]],field,corridor,max_steps=1,landing_check=RejectedWall())
        self.assertEqual(report['cone_escape_steps'],1)
        self.assertEqual(tree.n_points,2)
        a,b=tree.points
        probes=a+np.linspace(0,1,101)[:,None]*(b-a)
        self.assertTrue(np.all(corridor(probes)>=.3))
        self.assertGreater(b[2],0)
        self.assertLess(b[1],a[1])
        self.assertGreaterEqual(-(b-a)[1]/np.linalg.norm(b-a),np.cos(np.deg2rad(44))-1e-5)
        self.assertFalse(tree['is_root'].any())

    def test_protected_contact_neck_does_not_take_side_corridor(self):
        tree,report=grow([[0.,2.,0.]],field,corridor,max_steps=1,landing_check=RejectedWall(),
                         contact_gradient_length=3.,contact_transition_length=3.)
        self.assertEqual(tree.n_points,1)
        self.assertEqual(report['cone_escape_attempts'],0)
        self.assertEqual(report['stalled_in_contact_stage'],[0])

    def test_no_legal_corridor_is_reported_stalled(self):
        distance=lambda p:np.where(p[:,1]>=1.999,10.,0.)
        tree,report=grow([[0.,2.,0.]],field,distance,max_steps=1,landing_check=RejectedWall())
        self.assertEqual(tree.n_points,1)
        self.assertEqual(report['cone_escape_steps'],0)
        self.assertEqual(report['stalled_fronts'],1)

    def test_complete_platform_route_uses_side_corridor(self):
        diagnostics={}
        result=platform_connection(np.array([0.,2.,0.]),field,corridor,.3,45.,0.,
                                   np.array([0.,1.,0.]),time.perf_counter()+2.,diagnostics=diagnostics)
        self.assertIsNotNone(result)
        path,_=result
        self.assertAlmostEqual(path[-1,1],0.)
        self.assertGreater(diagnostics['cone_escape_steps'],0)
        for a,b in zip(path[:-1],path[1:]):
            self.assertTrue(np.all(corridor(a+np.linspace(0,1,101)[:,None]*(b-a))>=.3))

    def test_platform_trial_can_rewind_an_approach_to_a_round_obstacle(self):
        distance=lambda p:np.linalg.norm(p-[0.,1.8,0.],axis=1)-.5
        diagnostics={}
        result=platform_connection(np.array([0.,3.,0.]),field,distance,.3,45.,0.,
                                   np.array([0.,1.,0.]),time.perf_counter()+2.,diagnostics=diagnostics)
        self.assertIsNotNone(result,diagnostics)
        path,_=result
        self.assertGreater(diagnostics['rewind_steps'],0)
        for a,b in zip(path[:-1],path[1:]):
            self.assertTrue(np.all(distance(a+np.linspace(0,1,101)[:,None]*(b-a))>=.3-2e-6))
        self.assertAlmostEqual(path[-1,1],0.)

    def test_recovery_commits_only_complete_path_and_preserves_existing_root(self):
        graph=pv.PolyData(np.array([[0.,4.,0.],[10.,1.,0.],[0.,3.,0.],[10.,0.,0.]]),
                          lines=[2,0,2,2,1,3])
        graph['node_kind']=[1,1,3,2]
        graph['is_root']=[0,0,0,1]
        graph['is_stalled']=[0,0,1,0]
        graph['contact_path_length']=[0.,0.,7.,1.]
        original_points=graph.points.copy();original_lines=graph.lines.copy()
        report=dict(seed_count=2,clearance_mm=.3,local_cone_angle_degrees=45.,
                    prefer_platform=True,step_mm=.6,merge_start_length_mm=6.)
        distance=lambda p:np.linalg.norm(p-[0.,1.8,0.],axis=1)-.5
        tree,result=recover_stalled(graph,report,field,distance,SimpleNamespace(report=lambda:{}),time_budget=3.)
        self.assertEqual(result['rooted_contacts'],2)
        self.assertEqual(result['stalled_fronts'],0)
        roots=tree.points[np.asarray(tree['is_root'],bool)]
        self.assertEqual(len(roots),2)
        self.assertTrue(np.any(np.all(np.isclose(roots,[10.,0.,0.]),axis=1)))
        self.assertTrue(np.allclose(roots[:,1],0.))
        np.testing.assert_array_equal(graph.points,original_points)
        np.testing.assert_array_equal(graph.lines,original_lines)

    def test_expired_platform_budget_has_no_partial_result(self):
        diagnostics={}
        result=platform_connection(np.array([0.,2.,0.]),field,corridor,.3,45.,0.,
                                   np.array([0.,1.,0.]),time.perf_counter()-1.,diagnostics=diagnostics)
        self.assertIsNone(result)
        self.assertEqual(diagnostics['reason'],'time_budget')

    def test_grazing_edge_refines_between_coarse_angle_samples(self):
        def changing(points):
            spike=np.exp(-((points[:,1]-1.98125)/.001)**2)
            tilt=np.deg2rad(45.+.05*spike)
            return points[:,1],np.column_stack((np.tan(tilt),np.ones(len(points)),np.zeros(len(points))))
        tree,_=grow([[0.,2.,0.]],changing,lambda p:np.full(len(p),10.),max_steps=1)
        self.assertEqual(tree.n_points,2)
        # The coarse-only choice would be a vertical edge with an unseen
        # 45.05-degree spike. Refined acceptance chooses a different direction.
        self.assertLess(tree.points[1,0],-.1)
        a,b=tree.points
        _,g=changing(a+np.linspace(0,1,33)[:,None]*(b-a))
        alignment=(-g@(b-a))/(np.linalg.norm(g,axis=1)*np.linalg.norm(b-a))
        self.assertTrue(np.all(alignment>=np.cos(np.deg2rad(45))-1e-5))


if __name__=='__main__':unittest.main()
