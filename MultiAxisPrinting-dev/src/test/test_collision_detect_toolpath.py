from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from algorithms.collisionDetect.collectionDetectToolpath import CollectionDetectMesh


class CollectionDetectMeshTests(unittest.TestCase):
    def test_parameters_can_be_created_for_algorithm_widget_defaults(self):
        params = CollectionDetectMesh.Parameters()

        self.assertGreaterEqual(params.num_layers, 1)


if __name__ == "__main__":
    unittest.main()
