"""Concave boundary traversal must stay inside real triangle coverage."""
from pathlib import Path
import sys
import unittest
import tempfile
import numpy as np
from shapely.geometry import LineString,Polygon

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from algorithms.toolpathGeneration.projectedToolpaths import _BUNDLE
sys.path.insert(0,str(_BUNDLE/'runtime'))
from batch_generate_projected_hybrid_paths import _ring_arc,_sample_open,ProjectedSurfaceLifter
from batch_generate_projected_manifest_support_paths import process_manifest_support_layer
import pyvista as pv
sys.path.pop(0)


class ProjectedConnectorTests(unittest.TestCase):
    def test_support_bead_centrelines_start_half_width_inside_footprint(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);mesh=pv.Plane(center=(0,1,0),direction=(0,1,0),i_size=10,j_size=10,
                i_resolution=4,j_resolution=4).triangulate();mesh.save(root/'1_0.obj')
            for role in ('regular','platform','contact'):
                output=root/role;output.mkdir()
                config=dict(width=.4,resample_spacing=.3,regular=dict(contour_count=2),
                    platform=dict(contour_count=2),contact=dict(contour_count=2,density=.5,min_fill_area=0,
                        reduce_contour_for_infill=False,infill_wall_overlap=.05))
                path,meta=process_manifest_support_layer(root/'1_0.obj',output,
                    entry=dict(layer_main=1,is_platform_layer=role=='platform',is_contact_layer=role=='contact'),
                    support_config=config,hybrid_config=dict(spacing=.4,resample_spacing=.3))
                rows=np.loadtxt(path,ndmin=2)
                # A square [-5,5]^2 eroded by half a 0.4mm bead is [-4.8,4.8]^2.
                self.assertLessEqual(float(np.abs(rows[:,[0,2]]).max()),4.8+1e-7)
                self.assertAlmostEqual(float(np.abs(rows[:,[0,2]]).max()),4.8,places=6)
                self.assertEqual(meta['support_components'][0]['outer_contour_center_offset'],.2)
                # Second wall centre is 0.6mm from the boundary. Its inner
                # bead edge is 0.8mm in; infill starts at 1.0mm minus overlap.
                if not meta['parallel_disabled']:
                    self.assertAlmostEqual(meta['support_components'][0]['infill_nominal_boundary_inset'],
                        1.-meta['support_profile']['infill_wall_overlap'],places=7)

    def test_wrapped_concave_boundary_and_resampling_remain_on_the_boundary(self):
        region=Polygon([(0,0),(4,0),(4,1),(1,1),(1,4),(0,4)])
        ring=LineString(region.exterior.coords)
        arc=_ring_arc(ring,10.,6.)
        path=LineString(arc)
        self.assertAlmostEqual(path.length,(6.-10.)%ring.length,places=9)
        self.assertTrue(ring.buffer(1e-8).covers(path))
        sampled=_sample_open(arc,.73)
        self.assertTrue(ring.buffer(1e-8).covers(LineString(sampled)))

    def test_lifter_still_rejects_points_materially_outside_the_mesh(self):
        lifter=ProjectedSurfaceLifter.build(np.array([[0.,0,0],[1,0,0],[0,0,1]]),np.array([[0,1,2]]))
        with self.assertRaisesRegex(ValueError,'Could not lift projected point'):
            lifter.lift(np.array([[.5,.506]]))


if __name__=='__main__':unittest.main()
