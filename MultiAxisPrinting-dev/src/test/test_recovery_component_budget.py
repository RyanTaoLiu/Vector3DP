"""Recovery must not silently skip groups after eight or a shared deadline."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
import numpy as np
import pyvista as pv

RUNTIME=Path(__file__).resolve().parents[3]/'CurvedSupportGenerator/runtime'
sys.path.insert(0,str(RUNTIME))
from SupportGenerationCurved import stalled_recovery as recovery


def fixture(count=14):
    x=np.arange(count,dtype=float)*4.
    points=np.vstack([np.column_stack((x,np.full(count,y),np.zeros(count))) for y in (10.,7.,6.6)])
    edges=np.vstack((np.column_stack((np.arange(count),count+np.arange(count))),
                     np.column_stack((count+np.arange(count),2*count+np.arange(count)))))
    graph=pv.PolyData(points,lines=np.column_stack((np.full(len(edges),2),edges)).ravel())
    graph['node_kind']=np.r_[np.ones(2*count,int),np.full(count,3)]
    graph['is_root']=np.zeros(3*count,np.uint8)
    graph['is_stalled']=np.r_[np.zeros(2*count,np.uint8),np.ones(count,np.uint8)]
    graph['contact_path_length']=np.repeat([0.,3.,3.4],count)
    graph['contact_downhill_direction']=np.tile([0.,-1.,0.],(3*count,1))
    report=dict(seed_count=count,clearance_mm=.3,local_cone_angle_degrees=45.,
                merge_start_length_mm=6.,contact_gradient_length_mm=3.,contact_transition_length_mm=3.)
    return graph,report


class RecoveryComponentBudgetTests(unittest.TestCase):
    def run_recovery(self,**options):
        graph,report=fixture()
        field=lambda p:(p[:,1],np.tile([0.,1.,0.],(len(p),1)))
        result=recovery.recover_stalled(graph,report,field,lambda p:np.full(len(p),10.),
            SimpleNamespace(report=lambda:{}),**options)
        return graph,report,result

    def test_all_fourteen_groups_attempted_with_unchanged_three_plus_three(self):
        with patch('SupportGenerationCurved.transition_recovery.transition_paths',return_value=([],{})) as search:
            graph,source,(output,report)=self.run_recovery()
        details=report['stalled_recovery']
        self.assertEqual(details['attempted_components'],14)
        self.assertEqual(details['unattempted_components'],0)
        self.assertIsNone(details['maximum_components'])
        self.assertEqual(search.call_count,14)
        self.assertEqual(report['contact_gradient_length_mm'],3.)
        self.assertEqual(report['contact_transition_length_mm'],3.)
        self.assertEqual(report['merge_start_length_mm'],6.)
        self.assertEqual(report['unrooted_contacts'],14)
        np.testing.assert_array_equal(graph.points,output.points)

    def test_one_groups_timeout_does_not_consume_later_groups_budget(self):
        clock=[0.]
        remaining=[]
        def search(*args,**kwargs):
            deadline=args[10]
            remaining.append(deadline-clock[0])
            clock[0]+=6.  # Exhaust this group's five seconds.
            return [],dict(budget_stopped=True)
        with patch.object(recovery.time,'perf_counter',side_effect=lambda:clock[0]), \
             patch('SupportGenerationCurved.transition_recovery.transition_paths',side_effect=search):
            _,_,(_,report)=self.run_recovery(time_budget=5.)
        self.assertEqual(report['stalled_recovery']['attempted_components'],14)
        np.testing.assert_array_equal(remaining,np.full(14,5.))
        self.assertEqual(report['stalled_recovery']['time_budget_scope'],'per_failed_component')

    def test_explicit_diagnostic_cap_is_only_applied_when_requested(self):
        with patch('SupportGenerationCurved.transition_recovery.transition_paths',return_value=([],{})):
            _,_,(_,report)=self.run_recovery(maximum_components=3)
        self.assertEqual(report['stalled_recovery']['attempted_components'],3)
        self.assertEqual(report['stalled_recovery']['unattempted_components'],11)
        self.assertTrue(report['stalled_recovery']['budget_stopped'])


if __name__=='__main__':unittest.main()
