# Support Generation Branching Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `tree` and `direct` branching modes to `SupportGeneration`, preserve the current convergent trunk effect in `tree`, allow historical-trunk merges by radius-to-history instead of same-step coincidence, and make near-bed branches prefer landing on `z = 0` while still respecting the curvature limit derived from `iterationCurvatureRadius`.

**Architecture:** Keep the implementation inside `src/algorithms/supportGeneration/supportGeneration.py`, but split the existing `_support_skeleton_generation()` loop into small helpers so the new branching decisions can be tested without running the full envelope-generation pipeline. Add a dedicated regression file `src/test/test_support_generation_branching.py` with both helper-level and lightweight integration coverage, and keep `src/test/test_support_generation_lazy_import.py` as a focused lazy-import guard.

**Tech Stack:** Python, NumPy, PyVista, SciPy, scikit-learn, Pydantic, unittest

---

### Task 1: Lock Down The New Branching Rules With Failing Tests

**Files:**
- Create: `src/test/test_support_generation_branching.py`
- Modify: `src/algorithms/supportGeneration/supportGeneration.py`
- Test: `src/test/test_support_generation_branching.py`

- [ ] **Step 1: Create a lightweight algorithm builder and synthetic geometry fixtures**

```python
from __future__ import annotations

import math
import pathlib
import sys
import unittest
from unittest import mock

import numpy as np
import pyvista as pv

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from algorithms.supportGeneration.supportGeneration import SupportGeneration


def _make_algorithm(**overrides):
    algorithm = SupportGeneration.__new__(SupportGeneration)
    algorithm.params = SupportGeneration.Parameters(
        branchingMode="tree",
        cliffAngle=45.0,
        movingRatio=20,
        layerThickness=0.8,
        supportRadius=0.4,
        iterationStep=0.2,
        iterationCurvatureRadius=45.0,
        **overrides,
    )
    return algorithm


def _build_two_face_boundary() -> pv.PolyData:
    points = np.asarray(
        [
            [-0.8, -0.2, 1.4],
            [-0.4, 0.2, 1.4],
            [-1.0, 0.3, 1.4],
            [0.8, -0.2, 1.4],
            [0.4, 0.2, 1.4],
            [1.0, 0.3, 1.4],
        ],
        dtype=float,
    )
    faces = np.asarray([3, 0, 1, 2, 3, 3, 4, 5], dtype=np.int64)
    boundary = pv.PolyData(points, faces)
    boundary.cell_data["unsupported"] = np.asarray([1, 1], dtype=bool)
    return boundary


def _build_downward_envelope() -> pv.PolyData:
    envelope = pv.PolyData(
        np.asarray(
            [
                [-1.0, 0.0, 1.6],
                [1.0, 0.0, 1.6],
                [0.0, 0.0, 0.6],
            ],
            dtype=float,
        )
    )
    envelope.point_data["field"] = np.tile(
        np.asarray([[0.0, 0.0, 1.0]], dtype=float),
        (envelope.n_points, 1),
    )
    return envelope
```

- [ ] **Step 2: Write the failing tests for the new parameter surface and turning rule**

```python
class SupportGenerationBranchingTests(unittest.TestCase):
    def test_parameters_expose_branching_mode(self):
        params = SupportGeneration.Parameters()

        self.assertEqual(params.branchingMode, "tree")
        self.assertIn("branchingMode", SupportGeneration.Parameters.model_fields)

    def test_max_turn_angle_uses_theta_times_step_over_radius(self):
        algorithm = _make_algorithm(iterationStep=0.3, supportRadius=0.6, iterationCurvatureRadius=30.0)

        self.assertAlmostEqual(
            algorithm._max_turn_angle_rad(),
            math.radians(30.0) * 0.3 / 0.6,
            places=9,
        )
```

- [ ] **Step 3: Write the failing tests for history-merge eligibility and landing-priority height**

```python
    def test_history_merge_requires_lower_node_inside_support_radius(self):
        algorithm = _make_algorithm(supportRadius=0.35)
        active_points = np.asarray(
            [
                [0.00, 0.00, 1.00],
                [2.00, 0.00, 1.00],
            ],
            dtype=float,
        )
        historical_nodes = np.asarray(
            [
                [0.20, 0.00, 0.70],
                [2.20, 0.00, 1.20],
            ],
            dtype=float,
        )

        merge_indices, merge_distances = algorithm._find_history_merge_targets(
            active_points,
            historical_nodes,
        )

        self.assertEqual(int(merge_indices[0]), 0)
        self.assertEqual(int(merge_indices[1]), -1)
        self.assertLess(float(merge_distances[0]), 0.35)

    def test_landing_priority_height_uses_support_radius_and_step(self):
        algorithm = _make_algorithm(supportRadius=0.5, iterationStep=0.2)

        self.assertAlmostEqual(algorithm._landing_priority_height(), 0.5)
```

- [ ] **Step 4: Write the failing tests for limited turning and direct-mode behavior**

```python
    def test_limit_turn_towards_caps_each_iteration(self):
        algorithm = _make_algorithm()
        current_direction = np.asarray([[1.0, 0.0, 0.0]], dtype=float)
        target_direction = np.asarray([[0.0, 0.0, -1.0]], dtype=float)

        rotated = algorithm._limit_turn_towards(
            current_direction,
            target_direction,
            math.pi / 6.0,
        )

        actual_angle = math.acos(np.clip(float(np.dot(rotated[0], current_direction[0])), -1.0, 1.0))
        self.assertLessEqual(actual_angle, math.pi / 6.0 + 1e-6)

    def test_direct_mode_does_not_call_dbscan_and_keeps_two_branches(self):
        algorithm = _make_algorithm(branchingMode="direct", iterationStep=0.3, supportRadius=0.4)
        algorithm.boundaryMesh = _build_two_face_boundary()
        envelope = _build_downward_envelope()

        with mock.patch("algorithms.supportGeneration.supportGeneration.DBSCAN", side_effect=AssertionError("DBSCAN should not be used in direct mode")):
            result = algorithm._support_skeleton_generation(envelope)

        self.assertEqual(result["skeleton"].n_cells, 2)
```

- [ ] **Step 5: Write the failing integration tests for tree-mode merge-to-history and near-bed landing**

```python
    def test_tree_mode_can_attach_to_lower_historical_trunk_without_same_step_contact(self):
        algorithm = _make_algorithm(branchingMode="tree", iterationStep=0.2, supportRadius=0.45)
        algorithm.boundaryMesh = _build_two_face_boundary()
        envelope = _build_downward_envelope()

        target_schedule = iter(
            [
                np.asarray([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=float),
                np.asarray([[0.0, 0.0, -1.0], [-1.0, 0.0, -0.2]], dtype=float),
            ]
        )

        with mock.patch.object(algorithm, "_compute_tree_target_directions", side_effect=lambda points, field, iteration_count: next(target_schedule)):
            result = algorithm._support_skeleton_generation(envelope)

        self.assertLessEqual(result["skeleton"].n_cells, 2)
        trunk_points = result["skeleton"].points
        self.assertTrue(np.any(np.isclose(trunk_points[:, 0], 0.0, atol=0.5)))

    def test_near_bed_landing_stops_additional_history_merge_pursuit(self):
        algorithm = _make_algorithm(branchingMode="tree", iterationStep=0.2, supportRadius=0.4)

        self.assertTrue(
            algorithm._is_in_landing_priority_zone(
                np.asarray([[0.0, 0.0, algorithm._landing_priority_height() - 1e-3]], dtype=float)
            )[0]
        )
```

- [ ] **Step 6: Run the new test file to verify it fails for the expected reasons**

Run: `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_support_generation_branching.py'`

Expected: FAIL because `branchingMode`, `_max_turn_angle_rad()`, `_landing_priority_height()`, `_find_history_merge_targets()`, `_limit_turn_towards()`, `_compute_tree_target_directions()`, and the direct/tree branching split do not exist yet.

- [ ] **Step 7: Commit the RED-state tests**

```bash
git add src/test/test_support_generation_branching.py
git commit -m "test: add support generation branching coverage"
```

### Task 2: Add The Branching Parameters And Reusable Geometry Helpers

**Files:**
- Modify: `src/algorithms/supportGeneration/supportGeneration.py`
- Test: `src/test/test_support_generation_branching.py`

- [ ] **Step 1: Extend the parameter model with the new branching switch**

```python
class Parameters(BaseModel):
    cliffAngle: float = Field(title="CliffAngle", default=45.0, ge=0, le=90)
    movingRatio: int = Field(title="MovingRatio", default=20, ge=0, le=100)
    layerThickness: float = Field(title="LayerThickness", default=0.8, ge=0.1, le=2)
    supportRadius: float = Field(title="SupportRadius", default=1.6, ge=0.01, le=10)
    iterationStep: float = Field(title="IterationStep", default=0.8, ge=0.01, le=1)
    iterationCurvatureRadius: float = Field(title="IterationCurvatureRadius", default=15.0, ge=0, le=90)
    branchingMode: str = Field(
        title="BranchingMode",
        default="tree",
        description="Choose between convergent tree-style supports and direct field-following supports.",
    )
```

- [ ] **Step 2: Add helpers for mode validation and derived thresholds**

```python
def _branching_mode(self) -> str:
    mode = str(self.params.branchingMode).strip().lower()
    if mode not in {"tree", "direct"}:
        raise ValueError(f"Unsupported branchingMode: {self.params.branchingMode}")
    return mode


def _landing_priority_height(self) -> float:
    return max(float(self.params.supportRadius), 2.0 * float(self.params.iterationStep))


def _is_in_landing_priority_zone(self, points):
    points = np.asarray(points, dtype=float)
    return points[:, 2] <= self._landing_priority_height()
```

- [ ] **Step 3: Add helpers for vector normalization and the new turning-angle limit**

```python
def _normalize_vectors(self, vectors, fallback=None):
    vectors = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = vectors / np.maximum(norms, 1e-12)
    if fallback is not None:
        fallback = np.asarray(fallback, dtype=float)
        bad = norms[:, 0] <= 1e-12
        if np.any(bad):
            fallback_vectors = fallback[None, :] if fallback.ndim == 1 else fallback
            normalized[bad] = self._normalize_vectors(fallback_vectors[bad])
    return normalized


def _max_turn_angle_rad(self) -> float:
    theta_rad = np.deg2rad(float(self.params.iterationCurvatureRadius))
    return theta_rad * float(self.params.iterationStep) / float(self.params.supportRadius)
```

- [ ] **Step 4: Add a helper that rotates current directions toward targets without exceeding the per-step cap**

```python
def _limit_turn_towards(self, current_direction, target_direction, max_turn_angle_rad: float):
    current_direction = self._normalize_vectors(current_direction)
    target_direction = self._normalize_vectors(target_direction, fallback=current_direction)

    dots = np.clip(np.sum(current_direction * target_direction, axis=1), -1.0, 1.0)
    angles = np.arccos(dots)
    limited = target_direction.copy()

    rotate_mask = angles > max_turn_angle_rad
    if np.any(rotate_mask):
        axes = np.cross(current_direction[rotate_mask], target_direction[rotate_mask])
        axis_norm = np.linalg.norm(axes, axis=1, keepdims=True)
        degenerate = axis_norm[:, 0] <= 1e-12
        if np.any(~degenerate):
            axes[~degenerate] /= axis_norm[~degenerate]
            rotated = self.rotate_vector(
                current_direction[rotate_mask][~degenerate],
                axes[~degenerate],
                np.full(np.count_nonzero(~degenerate), max_turn_angle_rad, dtype=float),
            )
            limited_indices = np.where(rotate_mask)[0][~degenerate]
            limited[limited_indices] = rotated
    return self._normalize_vectors(limited, fallback=current_direction)
```

- [ ] **Step 5: Add a helper for historical-node merge eligibility**

```python
def _find_history_merge_targets(self, active_points, historical_nodes):
    active_points = np.asarray(active_points, dtype=float)
    historical_nodes = np.asarray(historical_nodes, dtype=float)
    if active_points.size == 0 or historical_nodes.size == 0:
        return np.full(active_points.shape[0], -1, dtype=np.int64), np.full(active_points.shape[0], np.inf, dtype=float)

    tree = scs.cKDTree(historical_nodes)
    distances, indices = tree.query(active_points)
    lower_mask = historical_nodes[indices, 2] < active_points[:, 2]
    merge_mask = np.isfinite(distances) & (distances < float(self.params.supportRadius)) & lower_mask
    indices = np.asarray(indices, dtype=np.int64)
    indices[~merge_mask] = -1
    return indices, distances
```

- [ ] **Step 6: Add a helper for the tree-mode cluster target direction so tests can patch it independently**

```python
def _compute_tree_target_directions(self, points, field_direction, iteration_count: int):
    distance_to_bed = points[:, 2]
    cluster_eps = min(
        float(np.max(distance_to_bed)) * 0.5,
        iteration_count * float(self.params.iterationStep) + 1.0,
    )
    if cluster_eps <= 0.0:
        return field_direction

    labels = DBSCAN(eps=cluster_eps, min_samples=1).fit_predict(points)
    centers = {
        label: points[labels == label].mean(axis=0)
        for label in np.unique(labels)
        if label != -1
    }
    raw_target = np.asarray([centers.get(label, point) - point for point, label in zip(points, labels)], dtype=float)
    return self._normalize_vectors(raw_target, fallback=field_direction)
```

- [ ] **Step 7: Run the branching test file again to verify failures move from missing helpers to the main loop behavior**

Run: `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_support_generation_branching.py'`

Expected: FAIL only in the direct/tree integration cases because the top-level skeleton-generation loop still uses the old one-mode behavior.

- [ ] **Step 8: Commit the helper scaffolding**

```bash
git add src/algorithms/supportGeneration/supportGeneration.py src/test/test_support_generation_branching.py
git commit -m "feat: add support generation branching helpers"
```

### Task 3: Rework `_support_skeleton_generation()` For Direct Mode, History Merges, And Near-Bed Landing

**Files:**
- Modify: `src/algorithms/supportGeneration/supportGeneration.py`
- Test: `src/test/test_support_generation_branching.py`

- [ ] **Step 1: Split the old loop into mode-specific target selection**

```python
mode = self._branching_mode()
max_turn_angle_rad = self._max_turn_angle_rad()
landing_priority_height = self._landing_priority_height()

field = fieldRBF(needIterPoints)
field = self._normalize_vectors(field)
landing_mask = self._is_in_landing_priority_zone(needIterPoints)
bed_direction = np.tile(np.asarray([[0.0, 0.0, -1.0]], dtype=float), (needIterPoints.shape[0], 1))

if mode == "direct":
    target_direction = field.copy()
    target_direction[landing_mask] = bed_direction[landing_mask]
else:
    target_direction = field.copy()
    far_mask = ~landing_mask
    if np.any(far_mask):
        target_direction[far_mask] = self._compute_tree_target_directions(
            needIterPoints[far_mask],
            field[far_mask],
            iterationCount,
        )
    target_direction[landing_mask] = bed_direction[landing_mask]
```

- [ ] **Step 2: Replace the old ad-hoc angle logic with `_limit_turn_towards()`**

```python
step_direction = self._limit_turn_towards(
    field,
    target_direction,
    max_turn_angle_rad,
)
proposed_points = needIterPoints + step_direction * float(self.params.iterationStep)
```

- [ ] **Step 3: Clamp bed crossings and keep near-bed branches landing instead of chasing late merges**

```python
cross_bed_mask = proposed_points[:, 2] <= 0.0
proposed_points[cross_bed_mask, 2] = 0.0

landing_mask_after_step = self._is_in_landing_priority_zone(proposed_points)
history_merge_candidate_mask = (~cross_bed_mask) & (~landing_mask_after_step) & (mode == "tree")
```

- [ ] **Step 4: Add the historical-node merge path using only nodes from previous iterations**

```python
merge_indices = np.full(proposed_points.shape[0], -1, dtype=np.int64)
stacked_history = np.empty((0, 3), dtype=float)
if np.any(history_merge_candidate_mask) and historical_nodes:
    stacked_history = np.vstack(historical_nodes)
    local_indices, _ = self._find_history_merge_targets(
        proposed_points[history_merge_candidate_mask],
        stacked_history,
    )
    merge_indices[np.where(history_merge_candidate_mask)[0]] = local_indices
```

- [ ] **Step 5: Update branch bookkeeping so same-iteration newborn points are not immediately eligible merge targets**

```python
new_history_nodes = []
idx = 0
for branch_index in range(len(needToIterateOld)):
    if not needToIterateOld[branch_index]:
        continue

    candidate_point = proposed_points[idx].copy()
    if cross_bed_mask[idx]:
        supportSkeleton[branch_index].append(candidate_point)
        needToIterate[branch_index] = False
        new_history_nodes.append(candidate_point)
    elif merge_indices[idx] >= 0:
        trunk_point = stacked_history[int(merge_indices[idx])].copy()
        supportSkeleton[branch_index].append(trunk_point)
        needToIterate[branch_index] = False
        new_history_nodes.append(candidate_point)
    else:
        supportSkeleton[branch_index].append(candidate_point)
        startPoints[branch_index] = candidate_point
        new_history_nodes.append(candidate_point)
    idx += 1

if new_history_nodes:
    historical_nodes.append(np.vstack(new_history_nodes))
```

- [ ] **Step 6: Preserve the existing boundary-stop condition after the new mode and merge logic**

```python
if iterationCount > 5 and np.any(needToIterateOld):
    needIterPointsPoly = pv.PolyData(proposed_points[~cross_bed_mask])
    distanceToBoundaryMesh = needIterPointsPoly.compute_implicit_distance(boundaryMesh)
    distanceToBoundary = distanceToBoundaryMesh.point_data['implicit_distance']
    isCloseToBoundary = np.where(distanceToBoundary < self.params.layerThickness)[0]
    needToIterate[np.where(needToIterateOld)[0][~cross_bed_mask][isCloseToBoundary]] = False
```

- [ ] **Step 7: Export the branching metadata on the skeleton result**

```python
skeleton.field_data["branching_mode"] = np.asarray([mode], dtype=object)
skeleton.field_data["landing_priority_height"] = np.asarray([landing_priority_height], dtype=float)
skeleton.field_data["max_turn_angle_deg_base"] = np.asarray([float(self.params.iterationCurvatureRadius)], dtype=float)
```

- [ ] **Step 8: Run the branching regression file and verify it is green**

Run: `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_support_generation_branching.py'`

Expected: PASS with the new parameter surface, history-merge rule, turn-limit helper, direct-mode DBSCAN bypass, and tree-mode merge-to-history behavior.

- [ ] **Step 9: Commit the main branching implementation**

```bash
git add src/algorithms/supportGeneration/supportGeneration.py src/test/test_support_generation_branching.py
git commit -m "feat: add support generation branching modes"
```

### Task 4: Verify Lazy Imports, Regressions, And Adjacent Support Behavior

**Files:**
- Modify: `src/test/test_support_generation_branching.py`
- Test: `src/test/test_support_generation_lazy_import.py`
- Test: `src/test/test_support_generation_branching.py`

- [ ] **Step 1: Add a regression assertion that tree mode still converges more than direct mode on the same synthetic setup**

```python
    def test_tree_mode_reduces_branch_spread_more_than_direct_mode(self):
        direct_algorithm = _make_algorithm(branchingMode="direct", iterationStep=0.2, supportRadius=0.4)
        tree_algorithm = _make_algorithm(branchingMode="tree", iterationStep=0.2, supportRadius=0.4)
        boundary = _build_two_face_boundary()
        envelope = _build_downward_envelope()
        direct_algorithm.boundaryMesh = boundary.copy(deep=True)
        tree_algorithm.boundaryMesh = boundary.copy(deep=True)

        direct_result = direct_algorithm._support_skeleton_generation(envelope.copy(deep=True))
        tree_result = tree_algorithm._support_skeleton_generation(envelope.copy(deep=True))

        direct_x_span = float(np.ptp(direct_result["skeleton"].points[:, 0]))
        tree_x_span = float(np.ptp(tree_result["skeleton"].points[:, 0]))
        self.assertLessEqual(tree_x_span, direct_x_span)
```

- [ ] **Step 2: Run the focused support-generation suites**

Run:
- `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_support_generation_branching.py'`
- `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_support_generation_lazy_import.py'`

Expected:
- `test_support_generation_branching.py`: PASS
- `test_support_generation_lazy_import.py`: PASS

- [ ] **Step 3: If a regression appears, fix helper boundaries instead of weakening the assertions**

```python
mode = self._branching_mode()
landing_mask = self._is_in_landing_priority_zone(needIterPoints)
step_direction = self._limit_turn_towards(field, target_direction, self._max_turn_angle_rad())
merge_indices, _ = self._find_history_merge_targets(
    proposed_points[history_merge_candidate_mask],
    stacked_history,
)
```

- [ ] **Step 4: Commit the verification pass**

```bash
git add src/algorithms/supportGeneration/supportGeneration.py src/test/test_support_generation_branching.py src/test/test_support_generation_lazy_import.py
git commit -m "test: verify support generation branching behavior"
```
