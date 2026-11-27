"""Regression cases for avoidable stalls and modelward support detours."""
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.curvedSupport import BUNDLE
sys.path.insert(0, str(BUNDLE / 'runtime'))
from SupportGenerationCurved.progressive_skeleton import grow
from SupportGenerationCurved.contact_direction_guide import ContactDirectionGuide
from SupportGenerationCurved.stalled_recovery import platform_connection, recover_stalled


def vertical(points):
    return points[:, 1], np.tile([0., 1., 0.], (len(points), 1))


class PlatformRoutingTests(unittest.TestCase):
    def test_short_vertical_retry_survives_failed_steering_and_field_rays(self):
        def field(points):
            return points[:, 1], np.tile([.6, 1., 0.], (len(points), 1))
        def distance(points):
            return np.where((points[:, 0] < -1e-6) | (points[:, 1] < 1.8), 0., 1.)
        class Wall:
            def outward(self, points): return np.tile([-1., 0, 0], (len(points), 1))
            def __call__(self, points): return np.zeros(len(points), dtype=bool)
            def report(self): return {}
        old, _ = grow(np.array([[0., 2., 0.]]), field, distance,
                      landing_check=Wall(), max_steps=1, prefer_platform=False)
        tree, report = grow(np.array([[0., 2., 0.]]), field, distance,
                           landing_check=Wall(), max_steps=1, prefer_platform=True)
        # Azimuth fallback now also rescues the field-preference variant;
        # explicit platform retries should still solve it without that search.
        self.assertEqual(old.n_points, 2)
        self.assertGreater(old['contact_path_length'][-1], 0)
        self.assertEqual(tree.n_points, 2)
        np.testing.assert_allclose(tree.points[-1], [0., 1.85, 0.], atol=1e-8)
        self.assertEqual(report['downward_retry_steps'], 1)
        self.assertEqual(report['cone_escape_steps'], 0)

    def test_modelward_merge_yields_to_clear_down_but_other_merges_remain(self):
        seeds = np.array([[-.25, 10., 0.], [.25, 10., 0.]])
        legacy, old = grow(seeds, vertical, lambda p: 2.+p[:, 0], max_steps=1, prefer_platform=False)
        tree, report = grow(seeds, vertical, lambda p: 2.+p[:, 0], max_steps=1, prefer_platform=True)
        self.assertEqual(old['merges'], 1)
        self.assertEqual(report['merges'], 0)
        self.assertGreater(report['modelward_moves_avoided'], 0)
        edge = tree.lines.reshape(-1, 3)[1, 1:]
        np.testing.assert_allclose(tree.points[edge[1], 0], seeds[1, 0])
        _, clear = grow(seeds, vertical, lambda p: np.full(len(p), 100.), max_steps=1, prefer_platform=True)
        self.assertEqual(clear['merges'], 1)

    def test_near_surface_taylor_jump_does_not_block_direction_only_routing(self):
        class Native:
            def evaluate_scalars_and_gradients(self, points):
                return points[:, 1]+100.*(points[:, 1]<4.99), np.tile([0., 1., 0.], (len(points), 1))
        distance = lambda p: np.full(len(p), .5)
        def run(band):
            guide = ContactDirectionGuide(Native(), distance, lambda p:p*[1,1,0],
                                          inner_band=5, outer_band=7, scalar_band=band)
            return grow(np.array([[0., 5., .5]]), guide, distance, max_steps=30,
                        contact_gradient_length=3, contact_transition_length=3)
        _, broken = run(1)
        tree, fixed = run(0)
        self.assertEqual(broken['rooted_contacts'], 0)
        self.assertEqual(fixed['rooted_contacts'], 1)
        self.assertAlmostEqual(float(tree.points[-1, 1]), 0.)

    def test_platform_recovery_precedes_model_queries_and_updates_root_labels(self):
        graph = pv.PolyData(np.array([[0., 2., 0.], [0., 1., 0.]]), lines=[2, 0, 1])
        graph['node_kind'] = [1, 3]
        graph['is_root'] = [0, 0]
        graph['is_stalled'] = [0, 1]
        graph['contact_path_length'] = [0., 1.]
        report = dict(seed_count=1, clearance_mm=.3, local_cone_angle_degrees=45,
                      prefer_platform=True, step_mm=.6)
        # Any attempt to query/attach to the model is an error in this case.
        landing = SimpleNamespace(report=lambda: {})
        tree, result = recover_stalled(graph, report, vertical, lambda p:np.full(len(p), 10.),
                                       landing, time_budget=2)
        self.assertEqual(result['rooted_contacts'], 1)
        self.assertEqual(result['stalled_fronts'], 0)
        root = np.flatnonzero(tree['is_root'])
        self.assertEqual(len(root), 1)
        self.assertAlmostEqual(float(tree.points[root[0], 1]), 0.)
        self.assertEqual(float(tree['root_contact_radius'][root[0]]), 0.)
        self.assertTrue(np.isnan(tree['landing_achieved_up_dot'][root[0]]))
        self.assertEqual(result['stalled_recovery']['records'][0]['root_kind'], 'platform')

    def test_platform_recovery_rejects_blocked_and_upward_routes(self):
        distance = lambda p: np.where(p[:, 1] < .8, 0., 10.)
        result = platform_connection(np.array([0., 1., 0.]), vertical, distance,
            .3, 45, 0, np.array([0., 1., 0.]), time.perf_counter()+2)
        self.assertIsNone(result)
        def upward(points):
            return points[:, 1], np.tile([0., -1., 0.], (len(points), 1))
        result = platform_connection(np.array([0., 1., 0.]), upward, lambda p:np.full(len(p), 10.),
            .3, 45, 0, np.array([0., 1., 0.]), time.perf_counter()+2)
        self.assertIsNone(result)


if __name__ == '__main__':
    unittest.main()
