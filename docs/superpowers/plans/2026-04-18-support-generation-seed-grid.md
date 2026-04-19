# SupportGeneration Seed Grid Filter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the same `xyz` seed-grid prefilter used by `SupportGenerationTree` to `SupportGeneration` so both `tree` and `direct` modes start from filtered unsupported seed points.

**Architecture:** Keep `SupportGeneration`'s envelope generation, branching logic, and outputs unchanged. Add `seedGridSize` to the parameter surface, mirror the tree-style `_face_centers()` and `_grid_filter_seed_points()` helpers inside `SupportGeneration`, and apply the filter immediately after unsupported-face-center extraction and `z > 0` filtering.

**Tech Stack:** Python, NumPy, PyVista, Pydantic, unittest

---

### Task 1: Add red tests for SupportGeneration seed filtering

**Files:**
- Modify: `src/test/test_support_generation_branching.py`
- Test: `src/test/test_support_generation_branching.py`

- [ ] **Step 1: Add a parameter-surface test for `seedGridSize`**

```python
    def test_parameters_include_seed_grid_size_with_zero_default(self):
        params = SupportGeneration.Parameters()

        self.assertIn("seedGridSize", SupportGeneration.Parameters.model_fields)
        self.assertAlmostEqual(float(params.seedGridSize), 0.0)
```

- [ ] **Step 2: Add a validation test rejecting negative `seedGridSize`**

```python
    def test_parameters_reject_negative_seed_grid_size(self):
        with self.assertRaises(ValidationError):
            SupportGeneration.Parameters(seedGridSize=-0.1)
```

- [ ] **Step 3: Add a direct helper test for `seedGridSize = 0` preserving current start points**

```python
    def test_seed_grid_size_zero_preserves_multi_point_unsupported_output(self):
        algorithm = _make_algorithm(seedGridSize=0.0)
        boundary = _build_two_face_boundary()

        seeds = algorithm._unsupported_seed_points(boundary)

        self.assertEqual(seeds.shape, (2, 3))
```

- [ ] **Step 4: Add direct helper tests for positive `seedGridSize` bucket reduction**

```python
    def test_grid_filter_reduces_points_per_xyz_bucket(self):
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
```

- [ ] **Step 5: Add a mode-agnostic integration test proving filtered seeds drive both branch modes**

```python
    def test_tree_and_direct_modes_use_filtered_start_point_count(self):
        filtered = np.asarray([[0.49, 0.49, 0.49], [0.20, 0.20, 1.20]], dtype=float)

        for mode in ("tree", "direct"):
            algorithm = _make_algorithm(branchingMode=mode)
            algorithm.boundaryMesh = _build_two_face_boundary()
            captured = {}

            def fake_sample(field_rbf, points):
                captured["count"] = int(points.shape[0])
                return np.tile(np.asarray([[0.0, 0.0, -1.0]], dtype=float), (points.shape[0], 1))

            algorithm._unsupported_seed_points = lambda mesh: filtered
            algorithm._sample_field_directions = fake_sample
            algorithm._resolve_envelope_field = lambda envelope: envelope.point_data["field"]

            envelope = _build_downward_envelope()
            algorithm._support_skeleton_generation(envelope)

            self.assertEqual(captured["count"], 2)
```

- [ ] **Step 6: Run the focused branching test file to verify it fails for the expected missing-filter reasons**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe src/test/test_support_generation_branching.py`
Expected: FAIL because `seedGridSize`, `_grid_filter_seed_points()`, and `_unsupported_seed_points()` filtering are not implemented in `SupportGeneration` yet

- [ ] **Step 7: Commit the red tests**

```bash
git add src/test/test_support_generation_branching.py
git commit -m "test: cover support generation seed filtering"
```

### Task 2: Implement tree-style seed filtering inside `SupportGeneration`

**Files:**
- Modify: `src/algorithms/supportGeneration/supportGeneration.py`
- Modify: `src/test/test_support_generation_branching.py`

- [ ] **Step 1: Add `seedGridSize` to `SupportGeneration.Parameters`**

```python
        seedGridSize: float = Field(title="SeedGridSize", default=0.0, ge=0.0)
```

- [ ] **Step 2: Add helper(s) mirroring the tree seed-filter implementation**

```python
    def _face_centers(self, boundary_mesh):
        face_points = boundary_mesh.faces.reshape(-1, 4)[:, 1:]
        return np.asarray(boundary_mesh.points[face_points].mean(axis=1), dtype=float)

    def _grid_filter_seed_points(self, points):
        points = np.asarray(points, dtype=float)
        if points.size == 0:
            return np.empty((0, 3), dtype=float)

        points = points.reshape(-1, 3)
        grid_size = float(getattr(self.params, "seedGridSize", 0.0))
        if grid_size <= 0.0:
            return points

        bbox_min = np.min(points, axis=0)
        bucket_groups = {}
        for idx, point in enumerate(points):
            bucket = tuple(np.floor((point - bbox_min) / grid_size).astype(np.int64))
            bucket_groups.setdefault(bucket, []).append(idx)

        filtered_points = []
        for bucket in sorted(bucket_groups):
            bucket_array = np.asarray(bucket, dtype=float)
            bucket_center = bbox_min + (bucket_array + 0.5) * grid_size
            indices = bucket_groups[bucket]
            candidates = points[indices]
            distances = np.linalg.norm(candidates - bucket_center[None, :], axis=1)
            min_distance = float(np.min(distances))
            tied = candidates[np.isclose(distances, min_distance, rtol=0.0, atol=1e-12)]
            if tied.shape[0] == 1:
                filtered_points.append(tied[0].copy())
                continue

            tie_break_order = np.lexsort((tied[:, 2], tied[:, 1], tied[:, 0]))
            filtered_points.append(tied[int(tie_break_order[0])].copy())

        if not filtered_points:
            return np.empty((0, 3), dtype=float)
        return np.asarray(filtered_points, dtype=float).reshape(-1, 3)
```

- [ ] **Step 3: Add `_unsupported_seed_points()` and route `_support_skeleton_generation()` through it**

```python
    def _unsupported_seed_points(self, boundary_mesh):
        unsupported_mask = np.asarray(boundary_mesh.cell_data["unsupported"], dtype=bool)
        if not np.any(unsupported_mask):
            return np.empty((0, 3), dtype=float)

        face_centers = self._face_centers(boundary_mesh)
        unsupported_points = face_centers[unsupported_mask]
        if unsupported_points.size == 0:
            return np.empty((0, 3), dtype=float)

        start_points = unsupported_points[unsupported_points[:, 2] > 0]
        return self._grid_filter_seed_points(start_points)
```

- [ ] **Step 4: Update `_support_skeleton_generation()` to use filtered start points before any branch-mode logic**

```python
        startPoints = self._unsupported_seed_points(boundaryMesh)
```

- [ ] **Step 5: Run the focused branching test file to verify it passes**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe src/test/test_support_generation_branching.py`
Expected: PASS

- [ ] **Step 6: Commit the implementation**

```bash
git add src/algorithms/supportGeneration/supportGeneration.py src/test/test_support_generation_branching.py
git commit -m "feat: add support generation seed grid filter"
```

### Task 3: Verify both branch modes still behave on the filtered seeds

**Files:**
- Test: `src/test/test_support_generation_branching.py`

- [ ] **Step 1: Re-run the focused branching suite as fresh verification evidence**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe src/test/test_support_generation_branching.py`
Expected: PASS

- [ ] **Step 2: Check the implementation against the approved spec**

Use this checklist:
- `SupportGeneration.Parameters` exposes `seedGridSize`
- negative `seedGridSize` is rejected
- `seedGridSize <= 0` preserves current behavior
- positive `seedGridSize` applies local-`bbox_min` `xyz` bucket filtering
- both `tree` and `direct` modes consume filtered `startPoints`
- no output-structure change was introduced

Expected: every line matches before making any completion claim

- [ ] **Step 3: Commit the plan file if needed**

```bash
git add docs/superpowers/plans/2026-04-18-support-generation-seed-grid.md
git commit -m "docs: add support generation seed grid plan"
```
