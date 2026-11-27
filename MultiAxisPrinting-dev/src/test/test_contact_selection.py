"""Contact sampling must retain buckets and respect protected neck constraints."""
from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'CurvedSupportGenerator/runtime'))
from SupportGenerationCurved.contact_selection import select_contacts, fixed_neck_mask

class ContactSelectionTests(unittest.TestCase):
    def field(self,p):
        g=np.tile([0.,1.,0.],(len(p),1))
        # A narrow wrong-direction band along one candidate's neck.
        band=(p[:,0]<.3)&(p[:,1]>2.)&(p[:,1]<2.02)
        g[band]=[2.,1.,0.]
        return p[:,1],g

    def select(self,centers,triangles=None,validator=None):
        centers=np.asarray(centers,float);n=len(centers)
        return select_contacts(np.arange(n),centers,np.tile([0.,-1.,0.],(n,1)),
            np.tile([0.,1.,0.],(n,1)),np.arange(n,0,-1),self.field,
            lambda p:np.full(len(p),10.),spacing=2.,gap=.4,fixed_length=3.,
            angle=45.,triangles=triangles,protected_validator=validator,
            gradient_evaluator=lambda p:np.tile([0.,1.,0.],(len(p),1)))

    def test_complete_neck_detects_narrow_field_turn_and_selects_same_bucket_face(self):
        ids,points,g,report=self.select([[.1,4.,.1],[.8,4.,.1]])
        self.assertEqual(ids.tolist(),[1])
        self.assertEqual(report['contact_buckets'],1)
        self.assertEqual(report['changed_contacts'],1)
        self.assertEqual(report['replacements'][0]['kind'],'face_center')
        np.testing.assert_array_equal(points,[[.8,4.,.1]])
        np.testing.assert_array_equal(g,[[0.,1.,0.]])

    def test_triangle_interior_is_selected_without_changing_original_surface(self):
        tri=np.array([[[0.,4.,0.],[1.,4.,0.],[0.,4.,1.]]])
        original=tri.copy()
        ids,points,g,report=self.select([[.2,4.,.2]],tri)
        self.assertEqual(ids.tolist(),[0])
        self.assertEqual(report['replacements'][0]['kind'],'triangle_interior')
        self.assertGreaterEqual(points[0,0],.3)
        self.assertAlmostEqual(points[0,1],4.)
        self.assertLess(points[0,0]+points[0,2],1.)
        np.testing.assert_array_equal(tri,original)

    def test_unfeasible_bucket_fails_instead_of_dropping_its_contact(self):
        with self.assertRaisesRegex(ValueError,'Required contacts were not omitted'):
            self.select([[.1,4.,.1],[2.1,4.,.1]])

    def test_valid_largest_faces_preserve_order_and_positions(self):
        ids,p,g,r=self.select([[.8,4.,.1],[.9,4.,.1],[2.8,4.,.1]])
        self.assertEqual(ids.tolist(),[0,2])
        np.testing.assert_array_equal(p,[[.8,4.,.1],[2.8,4.,.1]])
        self.assertEqual(r['changed_contacts'],0)

    def test_necks_reject_model_clearance_and_non_descending_scalar(self):
        seeds=np.array([[.8,4.,.1]])
        for field,distance in (
            (self.field,lambda p:np.full(len(p),.3)),
            (lambda p:(-p[:,1],np.tile([0.,1.,0.],(len(p),1))),lambda p:np.full(len(p),10.))):
            self.assertFalse(fixed_neck_mask(seeds,np.array([[0.,1.,0.]]),field,distance,
                gap=.4,fixed_length=3.,angle=45.)[0])

    def test_failed_transition_tries_next_contact_and_cannot_omit_bucket(self):
        def validator(seeds, gradients):
            return seeds[:,0] > 1.
        ids,points,g,report=self.select([[.8,4.,.1],[1.2,4.,.1]],validator=validator)
        self.assertEqual(ids.tolist(),[1])
        self.assertEqual(report['contact_buckets'],1)
        with self.assertRaisesRegex(ValueError,'Required contacts were not omitted'):
            self.select([[.8,4.,.1]],validator=validator)
    def test_real_T_necks_reproduce_field_turn_and_validate_surface_alternatives(self):
        from SupportGenerationCurved.field_grid import GridField
        fixture=Path(__file__).with_name('data')/'t_protected_neck_field_turns.npz'
        with np.load(fixture) as data:
            for k in range(3):
                with self.subTest(contact=k):
                    values=data[f'values_{k}']
                    field=GridField(dict(origin=data[f'origin_{k}'],spacing=data['spacing'],
                                         shape=values.shape),values)
                    # Isolate the field-turn failure; geometric clearance is
                    # separately checked by the public tree integration run.
                    good=fixed_neck_mask(data[f'seeds_{k}'],data[f'gradients_{k}'],
                        field.evaluate_scalars_and_gradients,lambda p:np.ones(len(p)),
                        gap=.4,fixed_length=3.,angle=45.)
                    self.assertEqual(good.tolist(),[False,True])
                    self.assertGreaterEqual(float(data[f'minimum_clearance_{k}']),.4-2e-6)
    def test_retained_stalled_candidates_preserve_original_buckets_for_layer_skip(self):
        centers=np.array([[.1,4.,.1],[2.1,4.,.1]])
        ids,p,g,report=select_contacts(np.arange(2),centers,np.tile([0.,-1.,0.],(2,1)),
            np.tile([0.,1.,0.],(2,1)),np.array([2.,1.]),self.field,
            lambda p:np.full(len(p),10.),spacing=2.,gap=.4,fixed_length=3.,
            angle=45.,retain_stalled=True)
        self.assertEqual(ids.tolist(),[0,1])
        np.testing.assert_array_equal(p,centers)
        self.assertEqual(len(report['retained_stalled_candidates']),1)
        self.assertEqual(report['contact_buckets'],2)

if __name__=='__main__':unittest.main()

