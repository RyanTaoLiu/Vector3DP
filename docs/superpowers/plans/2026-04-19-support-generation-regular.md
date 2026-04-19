# SupportGenerationRegular Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a new `SupportGenerationRegular` algorithm that reuses the existing domain/envelope/seed-filter pipeline but generates only vertical `-Z` regular supports that stop on the first valid lower model hit or the bed plane.

**Architecture:** Create `supportGenerationRegular.py` by copying the current `SupportGeneration` structure into a separate file, then remove tree/direct branching behavior and replace `_support_skeleton_generation()` with a ray-traced vertical-support implementation. Keep the top-level `run()` output contract unchanged and cover the new behavior with focused tests in a dedicated test file.

**Tech Stack:** Python, NumPy, PyVista, Pydantic, unittest

---

### Task 1: Add red tests for the new regular-support algorithm

**Files:**
- Create: `src/test/test_support_generation_regular.py`
- Reference: `src/test/test_support_generation_branching.py`

- [ ] **Step 1: Create the new focused test file and import the new algorithm**

```python
import os
import sys
import unittest
from typing import get_args

import numpy as np
import pyvista as pv
from pydantic import ValidationError

TEST_ROOT = os.path.dirname(__file__)
SRC_ROOT = os.path.abspath(os.path.join(TEST_ROOT, ".."))
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from algorithms.supportGeneration.supportGenerationRegular import SupportGenerationRegular
```

- [ ] **Step 2: Add shared builders for the regular-support tests**

```python
def _make_algorithm(**overrides):
    params = SupportGenerationRegular.Parameters(
        cliffAngle=45.0,
        movingRatio=20,
        layerThickness=0.4,
        supportRadius=0.25,
        seedGridSize=0.0,
        **overrides,
    )
    algorithm = SupportGenerationRegular(params)
    algorithm.lazyimport()
    return algorithm


def _build_seed_grid_boundary():
    points = np.asarray(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.2, 0.2, 1.2],
            [1.2, 0.2, 1.2],
            [0.2, 1.2, 1.2],
            [1.2, 1.2, 1.2],
            [2.2, 1.2, 1.2],
            [1.2, 2.2, 1.2],
        ],
        dtype=float,
    )
    faces = np.hstack(
        [
            [3, 0, 1, 2],
            [3, 3, 4, 5],
            [3, 6, 7, 8],
        ]
    )
    mesh = pv.PolyData(points, faces)
    mesh.cell_data["unsupported"] = np.asarray([True, True, True], dtype=bool)
    return mesh


def _build_hit_boundary():
    top_points = np.asarray(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    lower_points = np.asarray(
        [
            [0.0, 0.0, 0.4],
            [1.0, 0.0, 0.4],
            [0.0, 1.0, 0.4],
        ],
        dtype=float,
    )
    points = np.vstack([top_points, lower_points])
    faces = np.hstack(
        [
            [3, 0, 1, 2],
            [3, 3, 4, 5],
        ]
    )
    mesh = pv.PolyData(points, faces)
    mesh.cell_data["unsupported"] = np.asarray([True, False], dtype=bool)
    return mesh


def _build_empty_envelope():
    envelope = pv.PolyData(np.asarray([[0.0, 0.0, 0.0]], dtype=float))
    envelope.point_data["field"] = np.asarray([[0.0, 0.0, -1.0]], dtype=float)
    return envelope
```

- [ ] **Step 3: Add a parameter-surface test that removes tree-only settings**

```python
class SupportGenerationRegularTests(unittest.TestCase):
    def test_parameters_keep_regular_surface_only(self):
        params = SupportGenerationRegular.Parameters()
        fields = SupportGenerationRegular.Parameters.model_fields

        self.assertIn("seedGridSize", fields)
        self.assertNotIn("iterationStep", fields)
        self.assertNotIn("iterationCurvatureRadius", fields)
        self.assertNotIn("branchingMode", fields)
        self.assertAlmostEqual(float(params.seedGridSize), 0.0)
```

- [ ] **Step 4: Add validation and seed-filter coverage**

```python
    def test_parameters_reject_negative_seed_grid_size(self):
        with self.assertRaises(ValidationError):
            SupportGenerationRegular.Parameters(seedGridSize=-0.1)

    def test_unsupported_seed_points_apply_xyz_grid_filter(self):
        algorithm = _make_algorithm(seedGridSize=1.0)

        seeds = algorithm._unsupported_seed_points(_build_seed_grid_boundary())

        self.assertEqual(seeds.shape, (2, 3))
```

- [ ] **Step 5: Add a ray-trace test for a lower model hit**

```python
    def test_vertical_support_stops_on_first_valid_lower_hit(self):
        algorithm = _make_algorithm()
        algorithm.boundaryMesh = _build_hit_boundary()

        result = algorithm._support_skeleton_generation(_build_empty_envelope())

        skeleton = result["skeleton"]
        points = np.asarray(skeleton.points, dtype=float)
        self.assertEqual(skeleton.n_cells, 1)
        self.assertAlmostEqual(points[0, 2], 1.0, places=6)
        self.assertAlmostEqual(points[1, 2], 0.4, places=6)
```

- [ ] **Step 6: Add a bed-fallback test that proves self-hit is ignored**

```python
    def test_vertical_support_ignores_self_hit_and_falls_back_to_bed(self):
        algorithm = _make_algorithm()
        algorithm.boundaryMesh = _build_seed_grid_boundary()

        result = algorithm._support_skeleton_generation(_build_empty_envelope())

        skeleton = result["skeleton"]
        points = np.asarray(skeleton.points, dtype=float)
        self.assertEqual(skeleton.n_cells, 3)
        self.assertTrue(np.allclose(points[1::2, 2], 0.0))
```

- [ ] **Step 7: Add a `run()` contract test**

```python
    def test_run_returns_envelope_skeleton_and_support(self):
        algorithm = _make_algorithm()
        mesh = pv.ImageData(dimensions=(2, 2, 2)).cast_to_unstructured_grid().triangulate()
        mesh.cell_data["lpd"] = np.tile(np.asarray([[0.0, 0.0, -1.0]], dtype=float), (mesh.n_cells, 1))
        algorithm.mesh = mesh

        result = algorithm.run()

        self.assertIn("envelope", result)
        self.assertIn("skeleton", result)
        self.assertIn("support", result)
```

- [ ] **Step 8: Run the new focused test file to verify it fails for the expected missing-file/missing-class reasons**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe src/test/test_support_generation_regular.py`
Expected: FAIL because `supportGenerationRegular.py` and `SupportGenerationRegular` do not exist yet

- [ ] **Step 9: Commit the red tests**

```bash
git add src/test/test_support_generation_regular.py
git commit -m "test: cover regular support generation"
```

### Task 2: Create `SupportGenerationRegular` from the current support implementation shell

**Files:**
- Create: `src/algorithms/supportGeneration/supportGenerationRegular.py`
- Reference: `src/algorithms/supportGeneration/supportGeneration.py`

- [ ] **Step 1: Copy the current support implementation file into the new regular-support file**

Run: `Copy-Item src/algorithms/supportGeneration/supportGeneration.py src/algorithms/supportGeneration/supportGenerationRegular.py`
Expected: new file exists at `src/algorithms/supportGeneration/supportGenerationRegular.py`

- [ ] **Step 2: Rename the class and shrink the parameter surface**

```python
class SupportGenerationRegular(AlgorithmBase):

    class Parameters(BaseModel):
        cliffAngle: float = Field(title="CliffAngle", default=45.0, ge=0, le=90)
        movingRatio: int = Field(title="MovingRatio", default=20, ge=0, le=100)
        layerThickness: float = Field(title="LayerThickness", default=0.8, ge=0.1, le=2)
        supportRadius: float = Field(title="SupportRadius", default=1.6, ge=0.01, le=10)
        seedGridSize: float = Field(title="SeedGridSize", default=0.0, ge=0.0)
```

- [ ] **Step 3: Remove tree/direct-only helpers that the new regular path will not use**

Delete the copied methods and references that only exist for branching behavior:

```python
    def _branching_mode(self):
        ...

    def _landing_priority_height(self):
        ...

    def _max_turn_angle_rad(self):
        ...

    def _sample_field_directions(self, field_rbf, points):
        ...

    def _compute_tree_target_directions(self, active_points, field_directions, iteration_count):
        ...

    def _find_history_merge_targets(self, active_points, history_nodes):
        ...
```

The goal is for the new file to keep shared domain/envelope/seed helpers but no longer carry the tree/direct branching machinery.

- [ ] **Step 4: Preserve the existing seed-filter helpers unchanged**

Keep these copied helpers active in the new file:

```python
    def _face_centers(self, boundary_mesh):
        ...

    def _grid_filter_seed_points(self, points):
        ...

    def _unsupported_seed_points(self, boundary_mesh):
        ...
```

- [ ] **Step 5: Run the focused tests again to verify the failure moves from import errors to behavior failures**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe src/test/test_support_generation_regular.py`
Expected: FAIL on skeleton-generation behavior because the copied file still contains the old branching implementation

- [ ] **Step 6: Commit the new file shell**

```bash
git add src/algorithms/supportGeneration/supportGenerationRegular.py
git commit -m "feat: scaffold regular support generation"
```

### Task 3: Replace the branching skeleton path with vertical ray-traced regular supports

**Files:**
- Modify: `src/algorithms/supportGeneration/supportGenerationRegular.py`
- Test: `src/test/test_support_generation_regular.py`

- [ ] **Step 1: Add a helper that finds the landing point for one seed**

```python
    def _regular_support_endpoint(self, boundary_mesh, seed):
        seed = np.asarray(seed, dtype=float).reshape(3)
        epsilon = max(float(self.params.layerThickness) * 1e-3, 1e-6)
        ray_start = seed.copy()
        ray_start[2] -= epsilon
        ray_end = seed.copy()
        ray_end[2] = min(-1.0, float(np.min(boundary_mesh.points[:, 2])) - 1.0)

        hit_points, _ = boundary_mesh.ray_trace(ray_start, ray_end, first_point=False)
        if len(hit_points) > 0:
            hit_points = np.asarray(hit_points, dtype=float).reshape(-1, 3)
            valid_hits = hit_points[hit_points[:, 2] < seed[2] - epsilon]
            if valid_hits.size > 0:
                order = np.argsort(seed[2] - valid_hits[:, 2])
                return valid_hits[int(order[0])].copy()

        bed_point = seed.copy()
        bed_point[2] = 0.0
        return bed_point
```

- [ ] **Step 2: Rewrite `_support_skeleton_generation()` to build one vertical segment per filtered seed**

```python
    def _support_skeleton_generation(self, envelope):
        boundary_mesh = self.boundaryMesh
        start_points = self._unsupported_seed_points(boundary_mesh)
        print(
            "[SupportGenerationRegular] skeleton start: "
            f"unsupported_faces={int(np.count_nonzero(boundary_mesh.cell_data['unsupported']))}, "
            f"start_points={len(start_points)}, support_radius={float(self.params.supportRadius):.3f}"
        )

        if len(start_points) == 0:
            skeleton = self._annotate_skeleton_metadata(self._build_skeleton_mesh([]))
            print("[SupportGenerationRegular] skeleton done: branches=0, reason=no_start_points")
            return {"skeleton": skeleton}

        support_skeleton = []
        for seed in start_points:
            landing_point = self._regular_support_endpoint(boundary_mesh, seed)
            support_skeleton.append([seed.copy(), landing_point.copy()])

        skeleton = self._annotate_skeleton_metadata(self._build_skeleton_mesh(support_skeleton))
        result = {"skeleton": skeleton}
        if skeleton.n_cells > 0 and self.params.supportRadius > 0:
            result["support"] = skeleton.tube(radius=self.params.supportRadius)
        print(
            "[SupportGenerationRegular] skeleton done: "
            f"branches={len(support_skeleton)}, skeleton_cells={skeleton.n_cells}"
        )
        return result
```

- [ ] **Step 3: Make skeleton metadata regular-specific instead of branching-specific**

```python
    def _annotate_skeleton_metadata(self, skeleton):
        skeleton.field_data["support_mode"] = np.asarray(["regular"])
        return skeleton
```

If the copied implementation still writes `branching_mode`, replace it with `support_mode` so the new file no longer exposes tree/direct semantics.

- [ ] **Step 4: Run the focused regular-support test file to verify it passes**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe src/test/test_support_generation_regular.py`
Expected: PASS

- [ ] **Step 5: Re-run the existing branching suite to verify the original algorithm was not touched**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe src/test/test_support_generation_branching.py`
Expected: PASS

- [ ] **Step 6: Commit the regular-support behavior**

```bash
git add src/algorithms/supportGeneration/supportGenerationRegular.py src/test/test_support_generation_regular.py
git commit -m "feat: add regular vertical support generation"
```

### Task 4: Final verification against the approved spec

**Files:**
- Verify: `src/algorithms/supportGeneration/supportGenerationRegular.py`
- Verify: `src/test/test_support_generation_regular.py`

- [ ] **Step 1: Re-run both focused test files as fresh verification evidence**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe src/test/test_support_generation_regular.py`
Expected: PASS

Run: `G:/Programs/anaconda3/envs/MAP/python.exe src/test/test_support_generation_branching.py`
Expected: PASS

- [ ] **Step 2: Check the implementation against the spec checklist**

Use this checklist:

- `supportGenerationRegular.py` exists with `SupportGenerationRegular`
- parameters keep only the regular-support surface
- regular support reuses the same unsupported seed-grid filtering behavior
- each filtered seed generates one vertical support segment
- the originating unsupported face self-hit is ignored
- supports stop on the first valid lower model hit or the bed plane
- `run()` still returns `envelope`, `skeleton`, and `support`
- the original `SupportGeneration` implementation remains unchanged

Expected: every line matches before making any completion claim

- [ ] **Step 3: Commit the plan file if needed**

```bash
git add docs/superpowers/plans/2026-04-19-support-generation-regular.md
git commit -m "docs: add regular support generation plan"
```
