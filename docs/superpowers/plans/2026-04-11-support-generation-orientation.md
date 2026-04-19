# Support Generation Orientation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a preprocessing algorithm that infers a preferred support-generation orientation from inward-pointing boundary gradients on a tetrahedral scalar field, rotates the model so the averaged inward direction aligns with `+Z`, then offsets the rotated model upward by `15%` of its height.

**Architecture:** Keep this as a separate algorithm in `src/algorithms/supportGeneration/supportGenerationOrientation.py` so orientation inference remains independent from support construction. Reuse `tetraOperator.compute_cell_gradient(...)` for tetra gradients, implement small helper methods for face ownership, inward filtering, averaging, rotation, and offset, and verify behavior through a dedicated regression file.

**Tech Stack:** Python, NumPy, PyVista, Pydantic, unittest

---

### Task 1: Lock Down The Orientation Behavior With Failing Tests

**Files:**
- Create: `src/test/test_support_generation_orientation.py`
- Test: `src/test/test_support_generation_orientation.py`

- [ ] **Step 1: Create a minimal tetra-mesh fixture and algorithm builder**

```python
from __future__ import annotations

import math
import pathlib
import sys
import unittest

import numpy as np
import pyvista as pv

SRC_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_ROOT))

from algorithms.supportGeneration.supportGenerationOrientation import SupportGenerationOrientation


def _make_algorithm(**overrides):
    algorithm = SupportGenerationOrientation()
    params = {"zOffsetRatio": 0.15}
    params.update(overrides)
    algorithm.params = SupportGenerationOrientation.Parameters(**params)
    return algorithm


def _build_single_tetra_mesh() -> pv.UnstructuredGrid:
    points = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    cells = np.asarray([4, 0, 1, 2, 3], dtype=np.int64)
    celltypes = np.asarray([pv.CellType.TETRA], dtype=np.uint8)
    mesh = pv.UnstructuredGrid(cells, celltypes, points)
    mesh.point_data["scalar"] = points[:, 2]
    return mesh
```

- [ ] **Step 2: Write the failing parameter/default and inward-filter tests**

```python
class SupportGenerationOrientationTests(unittest.TestCase):
    def test_parameters_expose_default_z_offset_ratio(self):
        params = SupportGenerationOrientation.Parameters()

        self.assertAlmostEqual(params.zOffsetRatio, 0.15)

    def test_inward_filter_keeps_negative_normal_dot_gradient(self):
        algorithm = _make_algorithm()
        normals = np.asarray(
            [
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        gradients = np.asarray(
            [
                [0.0, 0.0, -2.0],
                [0.0, 0.0, 2.0],
            ],
            dtype=float,
        )

        inward_mask = algorithm._classify_inward_gradients(normals, gradients)

        np.testing.assert_array_equal(inward_mask, np.asarray([True, False]))
```

- [ ] **Step 3: Write the failing average-direction and rotation tests**

```python
    def test_average_inward_direction_is_normalized(self):
        algorithm = _make_algorithm()
        inward_gradients = np.asarray(
            [
                [0.0, 0.0, -2.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=float,
        )

        direction = algorithm._average_inward_direction(inward_gradients)

        np.testing.assert_allclose(direction, np.asarray([0.0, 0.0, -1.0]), atol=1e-8)

    def test_rotation_aligns_average_direction_with_positive_z(self):
        algorithm = _make_algorithm()
        direction = np.asarray([1.0, 0.0, 0.0], dtype=float)

        axis, angle = algorithm._rotation_to_positive_z(direction)
        rotated = algorithm.rotate_vector(direction, axis, angle)

        np.testing.assert_allclose(rotated, np.asarray([0.0, 0.0, 1.0]), atol=1e-6)
```

- [ ] **Step 4: Write the failing transform and metadata tests**

```python
    def test_rotation_about_center_preserves_center_before_offset(self):
        algorithm = _make_algorithm(zOffsetRatio=0.0)
        mesh = _build_single_tetra_mesh()

        transformed = algorithm._rotate_and_offset_mesh(
            mesh,
            np.asarray([1.0, 0.0, 0.0], dtype=float),
        )

        np.testing.assert_allclose(transformed.center, mesh.center, atol=1e-6)

    def test_offset_uses_fifteen_percent_of_rotated_height(self):
        algorithm = _make_algorithm(zOffsetRatio=0.15)
        mesh = _build_single_tetra_mesh()

        transformed = algorithm._rotate_and_offset_mesh(
            mesh,
            np.asarray([0.0, 0.0, 1.0], dtype=float),
        )

        original_center = np.asarray(mesh.center, dtype=float)
        transformed_center = np.asarray(transformed.center, dtype=float)
        expected_offset = (mesh.bounds[5] - mesh.bounds[4]) * 0.15
        self.assertAlmostEqual(transformed_center[2] - original_center[2], expected_offset, places=6)

    def test_run_writes_orientation_metadata(self):
        algorithm = _make_algorithm()
        mesh = _build_single_tetra_mesh()

        result = algorithm.run(algorithm.params, mesh=type("M", (), {"pv_mesh": mesh})(), field_name="scalar")

        self.assertIn("orientation_inward_average", result.field_data)
        self.assertIn("orientation_z_offset", result.field_data)
```

- [ ] **Step 5: Run the new test file and verify RED**

Run: `& 'G:\\Programs\\anaconda3\\envs\\MAP\\python.exe' '.\\src\\test\\test_support_generation_orientation.py'`

Expected: FAIL because `SupportGenerationOrientation` and its helpers do not exist yet.

- [ ] **Step 6: Commit the RED-state tests**

```bash
git add src/test/test_support_generation_orientation.py
git commit -m "test: add support generation orientation coverage"
```

### Task 2: Implement The New Orientation Algorithm Surface

**Files:**
- Create: `src/algorithms/supportGeneration/supportGenerationOrientation.py`
- Test: `src/test/test_support_generation_orientation.py`

- [ ] **Step 1: Create the class skeleton and parameter model**

```python
from algorithms.algorithmBase import AlgorithmBase
from algorithms.tools.tetraOperator import tetraOperator
from pydantic import BaseModel, Field
from utils.lazyImports import require
from utils.meshType import meshType


class SupportGenerationOrientation(AlgorithmBase):
    class Parameters(BaseModel):
        zOffsetRatio: float = Field(title="ZOffsetRatio", default=0.15, ge=0.0, le=1.0)

    def lazyimport(self):
        require(globals(), np="numpy")
        require(globals(), pv="pyvista")
```

- [ ] **Step 2: Add mesh/scalar validation helpers**

```python
    def _validate_tetrahedral_mesh(self, mesh):
        if not isinstance(mesh, pv.UnstructuredGrid):
            raise TypeError("Support Generation Orientation expects a tetrahedral UnstructuredGrid.")
        if mesh.n_cells == 0:
            raise ValueError("The tetrahedral mesh is empty.")
        if not np.all(np.asarray(mesh.celltypes) == pv.CellType.TETRA):
            raise ValueError("Support Generation Orientation only supports tetrahedral cells.")

    def _resolve_point_scalar(self, mesh, field_name):
        if field_name not in mesh.point_data:
            raise KeyError(f"Point scalar field '{field_name}' not found on mesh.")
        scalar = np.asarray(mesh.point_data[field_name], dtype=float)
        if scalar.ndim != 1:
            raise ValueError(f"Point scalar field '{field_name}' must be one-dimensional.")
        if scalar.shape[0] != mesh.n_points:
            raise ValueError("Point scalar field length does not match mesh points.")
        if not np.all(np.isfinite(scalar)):
            raise ValueError("Point scalar field contains non-finite values.")
        return scalar
```

- [ ] **Step 3: Run tests to verify partial RED still points at missing behavior**

Run: `& 'G:\\Programs\\anaconda3\\envs\\MAP\\python.exe' '.\\src\\test\\test_support_generation_orientation.py'`

Expected: FAIL on missing inward/rotation/transform helpers.

- [ ] **Step 4: Commit the algorithm skeleton**

```bash
git add src/algorithms/supportGeneration/supportGenerationOrientation.py
git commit -m "feat: add support generation orientation skeleton"
```

### Task 3: Implement Boundary Ownership, Inward Averaging, And Transform

**Files:**
- Modify: `src/algorithms/supportGeneration/supportGenerationOrientation.py`
- Test: `src/test/test_support_generation_orientation.py`

- [ ] **Step 1: Add boundary-face ownership and inward classification helpers**

```python
    def _build_boundary_face_owner_map(self, mesh):
        cells = mesh.cells.reshape(-1, 5)[:, 1:]
        owners = {}
        for cell_id, tet in enumerate(cells):
            faces = (
                (tet[0], tet[1], tet[2]),
                (tet[0], tet[1], tet[3]),
                (tet[0], tet[2], tet[3]),
                (tet[1], tet[2], tet[3]),
            )
            for face in faces:
                key = tuple(sorted(int(i) for i in face))
                owners.setdefault(key, []).append(cell_id)
        return {key: ids[0] for key, ids in owners.items() if len(ids) == 1}

    def _classify_inward_gradients(self, normals, gradients):
        normals = np.asarray(normals, dtype=float)
        gradients = np.asarray(gradients, dtype=float)
        return np.sum(normals * gradients, axis=1) < 0.0
```

- [ ] **Step 2: Add averaging and rotation helpers**

```python
    def _average_inward_direction(self, inward_gradients):
        inward_gradients = np.asarray(inward_gradients, dtype=float)
        if inward_gradients.shape[0] == 0:
            raise ValueError("No inward-pointing boundary gradients were found.")
        average = inward_gradients.mean(axis=0)
        norm = np.linalg.norm(average)
        if norm <= 1e-12:
            raise ValueError("Averaged inward direction is too small to normalize.")
        return average / norm

    def _rotation_to_positive_z(self, direction):
        direction = np.asarray(direction, dtype=float)
        direction = direction / np.linalg.norm(direction)
        target = np.asarray([0.0, 0.0, 1.0], dtype=float)
        axis = np.cross(direction, target)
        axis_norm = np.linalg.norm(axis)
        if axis_norm <= 1e-12:
            return np.asarray([0.0, 0.0, 1.0], dtype=float), 0.0
        axis = axis / axis_norm
        angle = float(np.arccos(np.clip(np.dot(direction, target), -1.0, 1.0)))
        return axis, angle
```

- [ ] **Step 3: Add rotate-and-offset helper**

```python
    def _rotate_and_offset_mesh(self, mesh, inward_direction):
        rotated = mesh.copy(deep=True)
        center = np.asarray(rotated.center, dtype=float)
        axis, angle = self._rotation_to_positive_z(inward_direction)
        rotated.rotate_vector(axis, np.degrees(angle), point=center, inplace=True)
        height = float(rotated.bounds[5] - rotated.bounds[4])
        z_offset = float(self.params.zOffsetRatio * height)
        rotated.translate((0.0, 0.0, z_offset), inplace=True)
        rotated.field_data["orientation_rotation_axis"] = axis
        rotated.field_data["orientation_rotation_angle_deg"] = np.asarray([np.degrees(angle)], dtype=float)
        rotated.field_data["orientation_z_offset"] = np.asarray([z_offset], dtype=float)
        return rotated
```

- [ ] **Step 4: Run tests to verify GREEN on helpers**

Run: `& 'G:\\Programs\\anaconda3\\envs\\MAP\\python.exe' '.\\src\\test\\test_support_generation_orientation.py'`

Expected: Remaining failures should now be concentrated in `run(...)` wiring and metadata completion.

- [ ] **Step 5: Commit the helper implementation**

```bash
git add src/algorithms/supportGeneration/supportGenerationOrientation.py
git commit -m "feat: add orientation helper pipeline"
```

### Task 4: Wire `run(...)`, Metadata, And Final Verification

**Files:**
- Modify: `src/algorithms/supportGeneration/supportGenerationOrientation.py`
- Test: `src/test/test_support_generation_orientation.py`
- Test: `src/test/test_support_generation_lazy_import.py`

- [ ] **Step 1: Implement the end-to-end `run(...)` flow**

```python
    def run(self, params, **kwargs):
        self.params = params
        mesh = kwargs["mesh"].pv_mesh.copy(deep=True)
        field_name = kwargs["field_name"]

        self._validate_tetrahedral_mesh(mesh)
        self._resolve_point_scalar(mesh, field_name)

        gradients = tetraOperator.compute_cell_gradient(mesh, field_name, useCache=True, saveCache=True)
        boundary = mesh.extract_geometry().compute_normals(cell_normals=True, point_normals=False)
        owner_map = self._build_boundary_face_owner_map(mesh)

        boundary_faces = boundary.faces.reshape(-1, 4)[:, 1:]
        owner_ids = []
        for face in boundary_faces:
            key = tuple(sorted(int(i) for i in face))
            if key not in owner_map:
                raise ValueError(f"Boundary face {key} does not map to exactly one tetrahedron.")
            owner_ids.append(owner_map[key])

        owner_ids = np.asarray(owner_ids, dtype=np.int64)
        boundary_gradients = gradients[owner_ids]
        inward_mask = self._classify_inward_gradients(boundary.cell_data["Normals"], boundary_gradients)
        inward_direction = self._average_inward_direction(boundary_gradients[inward_mask])

        transformed = self._rotate_and_offset_mesh(mesh, inward_direction)
        transformed.field_data["orientation_inward_average"] = inward_direction
        transformed.field_data["orientation_source_scalar"] = np.asarray([field_name])
        return transformed
```

- [ ] **Step 2: Add class metadata methods**

```python
    @classmethod
    def name(cls):
        return "Support Generation Orientation"

    @classmethod
    def inputMeshTypes(cls):
        return meshType.TETRA

    @classmethod
    def inputFieldTypes(cls):
        return "point_scalar"
```

- [ ] **Step 3: Run the focused regressions**

Run:

```bash
& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_support_generation_orientation.py'
& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_support_generation_lazy_import.py'
```

Expected:

- `Ran ... tests ... OK`
- no module-import regression from the new algorithm file

- [ ] **Step 4: Commit the finished implementation**

```bash
git add src/algorithms/supportGeneration/supportGenerationOrientation.py src/test/test_support_generation_orientation.py
git commit -m "feat: add support generation orientation preprocessing"
```

### Task 5: Optional Follow-Up Integration Hook

**Files:**
- Modify: whichever UI/action path launches support generation after the user chooses to use the transformed mesh

- [ ] **Step 1: Do not implement this in the first pass unless explicitly requested**

```text
Keep the algorithm independent first. Only add automatic chaining into SupportGeneration after the base orientation algorithm is tested and accepted.
```

## Self-Review

- Spec coverage: the plan covers the new algorithm surface, tetra-gradient reuse, boundary-face ownership, inward filtering, average-to-`+Z` rotation, center-preserving rotation, `15%` default offset, metadata, and focused tests.
- Placeholder scan: no `TODO`/`TBD` placeholders remain.
- Type consistency: the plan consistently uses `SupportGenerationOrientation`, `zOffsetRatio`, `point_scalar`, and a transformed tetrahedral mesh return value.
