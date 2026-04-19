# Support Generation Tree Seed Grid Filter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an `xyz` grid-based seed prefilter to `SupportGenerationTree` so unsupported face centers are reduced to one representative per occupied cell before octree leaf creation.

**Architecture:** Keep all octree merge and trunk-generation logic unchanged. Confine the behavior change to `SupportGenerationTree.Parameters` and `_unsupported_seed_points()` so the tree pipeline still consumes a plain `N x 3` seed array, only with fewer entries when `seedGridSize > 0`.

**Tech Stack:** Python, NumPy, PyVista, Pydantic, unittest

---

### Task 1: Add red tests for seed-grid behavior

**Files:**
- Modify: `src/test/test_support_generation_tree.py`
- Test: `src/test/test_support_generation_tree.py`

- [ ] **Step 1: Add the new parameter expectation test**

```python
    def test_parameters_include_seed_grid_size_with_zero_default(self):
        params = SupportGenerationTree.Parameters()

        self.assertTrue(hasattr(params, "seedGridSize"))
        self.assertAlmostEqual(float(params.seedGridSize), 0.0)
```

- [ ] **Step 2: Add the bucket representative selection test**

```python
    def test_unsupported_seed_points_keep_point_closest_to_xyz_bucket_center(self):
        algorithm = _make_algorithm(seedGridSize=1.0)
        seeds = np.asarray(
            [
                [0.10, 0.10, 0.10],
                [0.49, 0.49, 0.49],
                [1.20, 1.20, 1.20],
            ],
            dtype=float,
        )

        filtered = algorithm._grid_filter_seed_points(seeds)

        self.assertEqual(filtered.shape, (2, 3))
        np.testing.assert_allclose(filtered[0], np.asarray([0.49, 0.49, 0.49]), atol=1e-8)
        np.testing.assert_allclose(filtered[1], np.asarray([1.20, 1.20, 1.20]), atol=1e-8)
```

- [ ] **Step 3: Add the `z`-bucket separation test**

```python
    def test_grid_filter_keeps_points_from_different_z_buckets(self):
        algorithm = _make_algorithm(seedGridSize=1.0)
        seeds = np.asarray(
            [
                [0.20, 0.20, 0.20],
                [0.20, 0.20, 1.20],
            ],
            dtype=float,
        )

        filtered = algorithm._grid_filter_seed_points(seeds)

        self.assertEqual(filtered.shape, (2, 3))
        np.testing.assert_allclose(filtered, seeds, atol=1e-8)
```

- [ ] **Step 4: Add the integration test on unsupported face centers**

```python
    def test_unsupported_seed_points_apply_xyz_grid_filter_after_face_center_extraction(self):
        algorithm = _make_algorithm(seedGridSize=1.0)
        seeds = np.asarray(
            [
                [0.10, 0.10, 0.10],
                [0.49, 0.49, 0.49],
                [0.20, 0.20, 1.20],
            ],
            dtype=float,
        )
        boundary = pv.PolyData(seeds)
        boundary.cell_data["unsupported"] = np.asarray([1, 1, 1], dtype=bool)
        algorithm._face_centers = lambda mesh: seeds

        filtered = algorithm._unsupported_seed_points(boundary)

        self.assertEqual(filtered.shape, (2, 3))
        np.testing.assert_allclose(filtered[0], np.asarray([0.49, 0.49, 0.49]), atol=1e-8)
        np.testing.assert_allclose(filtered[1], np.asarray([0.20, 0.20, 1.20]), atol=1e-8)
```

- [ ] **Step 5: Run the focused test file to verify it fails for the expected reason**

Run: `python .\src\test\test_support_generation_tree.py`
Expected: FAIL because `SupportGenerationTree.Parameters` does not expose `seedGridSize` and `_grid_filter_seed_points()` does not exist yet

- [ ] **Step 6: Commit the red tests**

```bash
git add src/test/test_support_generation_tree.py
git commit -m "test: cover support tree seed grid filtering"
```

### Task 2: Implement the minimal seed-grid filter

**Files:**
- Modify: `src/algorithms/supportGeneration/supportGenerationTree.py`
- Modify: `src/test/test_support_generation_tree.py`

- [ ] **Step 1: Add the new parameter to `SupportGenerationTree.Parameters`**

```python
        seedGridSize: float = Field(
            title="SeedGridSize",
            default=0.0,
            ge=0.0,
            le=100.0,
        )
```

- [ ] **Step 2: Extract face-center computation into a helper so the integration test can isolate the grid filter**

```python
    def _face_centers(self, boundary_mesh):
        face_points = boundary_mesh.faces.reshape(-1, 4)[:, 1:]
        return np.asarray(boundary_mesh.points[face_points].mean(axis=1), dtype=float)
```

- [ ] **Step 3: Implement the grid-filter helper**

```python
    def _grid_filter_seed_points(self, points):
        points = np.asarray(points, dtype=float)
        if points.size == 0:
            return np.empty((0, 3), dtype=float)

        cell_size = float(getattr(self.params, "seedGridSize", 0.0))
        if cell_size <= 0.0 or points.shape[0] < 2:
            return points.copy()

        bbox_min = points.min(axis=0)
        buckets = {}
        for point in points:
            bucket = tuple(np.floor((point - bbox_min) / cell_size).astype(np.int64))
            buckets.setdefault(bucket, []).append(point)

        filtered = []
        for bucket in sorted(buckets):
            bucket_points = np.asarray(buckets[bucket], dtype=float)
            bucket_center = bbox_min + (np.asarray(bucket, dtype=float) + 0.5) * cell_size
            distances = np.linalg.norm(bucket_points - bucket_center[None, :], axis=1)
            filtered.append(bucket_points[int(np.argmin(distances))].copy())

        return np.asarray(filtered, dtype=float)
```

- [ ] **Step 4: Wire the helper into `_unsupported_seed_points()`**

```python
    def _unsupported_seed_points(self, boundary_mesh):
        unsupported_mask = np.asarray(boundary_mesh.cell_data["unsupported"], dtype=bool)
        if not np.any(unsupported_mask):
            return np.empty((0, 3), dtype=float)

        face_centers = self._face_centers(boundary_mesh)
        unsupported_points = face_centers[unsupported_mask]
        if unsupported_points.size == 0:
            return unsupported_points

        start_points = unsupported_points[unsupported_points[:, 2] > 0]
        return self._grid_filter_seed_points(start_points)
```

- [ ] **Step 5: Run the focused test file to verify it passes**

Run: `python .\src\test\test_support_generation_tree.py`
Expected: PASS

- [ ] **Step 6: Commit the implementation**

```bash
git add src/algorithms/supportGeneration/supportGenerationTree.py src/test/test_support_generation_tree.py
git commit -m "feat: add support tree seed grid filtering"
```

### Task 3: Verify the change against adjacent support-tree behavior

**Files:**
- Test: `src/test/test_support_generation_tree.py`

- [ ] **Step 1: Re-run the focused support-tree test suite**

Run: `python .\src\test\test_support_generation_tree.py`
Expected: PASS

- [ ] **Step 2: Check the implementation against the approved spec**

Use this checklist:
- `seedGridSize` exists and defaults to `0.0`
- `seedGridSize <= 0` preserves current behavior
- bucketing uses `x`, `y`, and `z`
- each occupied cell keeps exactly one point
- the retained representative is the point closest to the bucket center
- filtered seeds still flow unchanged into octree leaf initialization

Expected: every line matches the implementation before any completion claim

- [ ] **Step 3: Commit the plan file if it is not already committed**

```bash
git add docs/superpowers/plans/2026-04-18-support-generation-tree-seed-grid.md
git commit -m "docs: add support tree seed grid plan"
```
