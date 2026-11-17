"""Contact necks retain their contact direction before steering and merging."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.curvedSupport import BUNDLE
sys.path.insert(0,str(BUNDLE/'runtime'))
from SupportGenerationCurved.progressive_skeleton import grow
from SupportGenerationCurved.stalled_recovery import recover_stalled
from algorithms.curvedSupport.curvedSupport import CreateCurvedSupportTree


def vertical(points):
    return points[:,1],np.tile([0.,1.,0.],(len(points),1))


class ContactStageTests(unittest.TestCase):
    def run_tree(self, seeds, field=vertical, **kwargs):
        return grow(np.asarray(seeds,dtype=float),field,lambda p:np.full(len(p),100.),
            contact_gradient_length=3.,contact_transition_length=3.,platform_downward_bias=.5,**kwargs)

    def test_fixed_contact_gradient_and_exact_stage_boundaries(self):
        def changing(points):
            gradient=np.column_stack((.5+.03*(10.-points[:,1]),np.ones(len(points)),np.zeros(len(points))))
            return points[:,1],gradient
        contact=np.array([[.2,1.,0.]])
        tree,report=self.run_tree([[0,10,0]],changing,step=.7,max_steps=13,contact_gradients=contact)
        lengths=tree['contact_path_length']
        down=-contact[0]/np.linalg.norm(contact[0])
        neck=lengths<=3.+1e-9
        np.testing.assert_allclose(tree.points[neck],np.array([0,10,0])+lengths[neck,None]*down,atol=1e-8)
        self.assertTrue(np.any(np.isclose(lengths,3.)))
        self.assertTrue(np.any(np.isclose(lengths,6.)))
        self.assertGreater(lengths.max(),6.)
        # Once transition is complete, the route can deviate from the contact ray.
        late=lengths>6.
        self.assertGreater(np.linalg.norm(tree.points[late]-(np.array([0,10,0])+lengths[late,None]*down)),.05)
        self.assertEqual(report['contact_stage_measure'],'branch arc length from offset contact seed')

    def test_no_merge_until_six_mm_and_trunk_does_not_restart(self):
        tree,report=self.run_tree([[-.25,15,0],[.25,15,0]],step=.6,max_steps=15)
        edges=tree.lines.reshape(-1,3)[:,1:]
        merges=tree.cell_data['edge_kind']==2
        self.assertTrue(merges.any())
        self.assertTrue(np.all(tree['contact_path_length'][edges[merges,0]]>=6.-1e-8))
        junctions=np.flatnonzero(np.bincount(edges[:,1],minlength=tree.n_points)>1)
        self.assertTrue(len(junctions))
        for junction in junctions:
            self.assertGreaterEqual(tree['contact_path_length'][junction],6.)
            outgoing=edges[edges[:,0]==junction]
            self.assertTrue(len(outgoing))
            self.assertTrue(np.all(tree['contact_path_length'][outgoing[:,1]]>6.))
        self.assertEqual(report['merge_start_length_mm'],6.)

    def test_blocked_neck_is_not_redirected_by_recovery(self):
        # Local direction conflicts with the prescribed contact direction by
        # more than the safety cone: fail explicitly instead of bending it.
        tree,report=self.run_tree([[0,10,0]],max_steps=2,contact_gradients=np.array([[2.,1.,0.]]))
        self.assertEqual(tree.n_points,1)
        self.assertEqual(report['stalled_in_contact_stage'],[0])
        landing=SimpleNamespace(report=lambda:{})
        recovered,details=recover_stalled(tree,report,vertical,lambda p:np.full(len(p),100.),landing)
        self.assertEqual(recovered.n_points,1)
        self.assertEqual(details['unrooted_contacts'],1)
        self.assertEqual(details['stalled_recovery']['records'][0]['reason'],'protected_contact_stage')

    def test_stage_defaults(self):
        p=CreateCurvedSupportTree.Parameters()
        self.assertEqual((p.contact_gradient_length,p.contact_transition_length),(3,3))


if __name__=='__main__':unittest.main()
