"""Downward preference changes steering without relaxing edge acceptance."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.curvedSupport import BUNDLE
sys.path.insert(0, str(BUNDLE/'runtime'))
from SupportGenerationCurved.progressive_skeleton import grow
from algorithms.curvedSupport.curvedSupport import CreateCurvedSupportTree


def field(points):
    return points[:, 1], np.tile([0., 1., 0.], (len(points), 1))


class DownwardBiasTests(unittest.TestCase):
    def run_tree(self, bias, seeds, steps):
        return grow(np.asarray(seeds, dtype=float), field, lambda p: np.full(len(p), 100.),
                    max_steps=steps, platform_downward_bias=bias)

    def test_downward_bias_reduces_lateral_merge_attraction(self):
        seeds = [[-2, 10, 0], [2, 10, 0]]
        old, _ = self.run_tree(0, seeds, 1)
        new, report = self.run_tree(.75, seeds, 1)
        self.assertLess(abs(new.points[2, 0]-new.points[0, 0]), abs(old.points[2, 0]-old.points[0, 0]))
        self.assertLess(new.points[2, 1], old.points[2, 1])
        self.assertEqual(report['platform_downward_bias'], .75)

    def test_preference_continues_after_shared_merge_and_keeps_cone(self):
        seeds = [[-.25, 10, 0], [.25, 10, 0], [4, 10, 0]]
        old, _ = self.run_tree(0, seeds, 2)
        new, report = self.run_tree(.75, seeds, 2)
        def outgoing_from_first_merge(tree):
            edges = tree.lines.reshape(-1, 3)[:, 1:]
            # First two seeds share a newly created junction at index 3.
            self.assertTrue(any(np.array_equal(edge, [0, 3]) for edge in edges))
            self.assertTrue(any(np.array_equal(edge, [1, 3]) for edge in edges))
            edge = next(edge for edge in edges if edge[0] == 3)
            return tree.points[edge[1]]-tree.points[edge[0]]
        self.assertLess(abs(outgoing_from_first_merge(new)[0]), abs(outgoing_from_first_merge(old)[0]))
        self.assertGreaterEqual(report['shared_front_junctions'], 1)
        edges = new.lines.reshape(-1, 3)[:, 1:]
        delta = new.points[edges[:, 1]]-new.points[edges[:, 0]]
        self.assertTrue(np.all(-delta[:, 1]/np.linalg.norm(delta, axis=1) >= np.cos(np.deg2rad(45))-1e-5))

    def test_defaults_and_invalid_weights(self):
        params = CreateCurvedSupportTree.Parameters()
        self.assertEqual((params.near_band, params.vertical_distance, params.platform_downward_bias), (5, 7, .5))
        for bias in [-.1, 1.1, np.nan]:
            with self.assertRaises(ValueError):
                self.run_tree(bias, [[0, 10, 0]], 1)


if __name__ == '__main__':
    unittest.main()
