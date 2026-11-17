# 3AxisSlicer Auto Regularization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `3AxisSlicer` Auto mode more globally coherent and robust by adding a global smoothness weight, changing `maxStressClipPercent` default to `10.0`, and clamping the final reconstructed direction fields back into the nozzle cone before validation.

**Architecture:** Keep the change local to `src/algorithms/slicer/3AxisSlicer.py` and extend the existing iterative Auto-mode loop rather than replacing it with a new solver. Cover the behavior with focused regressions in `src/test/test_3axis_slicer.py`, including default values, Auto-mode metadata, and the new final clamp-before-validate path.

**Tech Stack:** Python, NumPy, PyVista, Pydantic, unittest

---

### Task 1: Lock Down The New Auto-Mode Behavior With Failing Tests

**Files:**
- Modify: `src/test/test_3axis_slicer.py`
- Test: `src/test/test_3axis_slicer.py`

- [ ] **Step 1: Write the failing test for the new defaults and parameter surface**

```python
def test_parameters_expose_global_smooth_weight_and_new_default_clip(self):
    params = threeAxisSlicer.Parameters()

    self.assertIn("globalSmoothWeight", threeAxisSlicer.Parameters.model_fields)
    self.assertEqual(params.maxStressClipPercent, 10.0)
    self.assertAlmostEqual(params.globalSmoothWeight, 0.35)
```

- [ ] **Step 2: Write the failing test that Auto mode exports the new metadata**

```python
def test_auto_mode_exports_global_smooth_weight_metadata(self):
    algorithm = threeAxisSlicer()
    mesh = _build_two_tetra_mesh_with_principal_stress()
    mesh_item = SimpleNamespace(pv_mesh=mesh)
    params = _make_params(directionMode="Auto", globalSmoothWeight=0.4)

    output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    self.assertIn("global_smooth_weight", output_mesh.field_data)
    self.assertAlmostEqual(float(output_mesh.field_data["global_smooth_weight"][0]), 0.4)
```

- [ ] **Step 3: Write the failing test that final point-direction drift is clamped instead of failing spuriously**

```python
def test_auto_mode_clamps_final_reconstructed_point_directions_before_validation(self):
    algorithm = threeAxisSlicer()
    mesh = _build_tetra_mesh_with_principal_stress()
    mesh_item = SimpleNamespace(pv_mesh=mesh)
    params = _make_params(directionMode="Auto", nozzleApexAngleDeg=30.0, iterationCount=1)

    forced_point_direction = np.tile(
        np.asarray([[0.8, 0.0, 0.2]], dtype=float),
        (mesh.n_points, 1),
    )
    forced_cell_gradient = np.tile(
        np.asarray([[0.8, 0.0, 0.2]], dtype=float),
        (mesh.n_cells, 1),
    )

    def fake_reconstruct_scalar_from_direction(_mesh, point_direction):
        return (
            np.zeros(_mesh.n_points, dtype=float),
            forced_cell_gradient.copy(),
            forced_point_direction.copy(),
        )

    algorithm._reconstruct_scalar_from_direction = fake_reconstruct_scalar_from_direction

    output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    self.assertGreaterEqual(
        float(output_mesh.point_data["gradient_point"][:, 2].min()),
        math.cos(math.radians(30.0)) - 1e-6,
    )
```

- [ ] **Step 4: Write the failing test that `globalSmoothWeight` does not affect Specified mode semantics**

```python
def test_specified_mode_ignores_global_smooth_weight(self):
    algorithm = threeAxisSlicer()
    mesh = _build_tetra_mesh_with_principal_stress()
    mesh_item = SimpleNamespace(pv_mesh=mesh)
    params = _make_params(
        directionMode="Specified",
        nozzleDirectionX=0.0,
        nozzleDirectionY=0.0,
        nozzleDirectionZ=1.0,
        globalSmoothWeight=0.9,
    )

    output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    np.testing.assert_allclose(
        output_mesh.point_data["target_direction"],
        np.tile(np.asarray([[0.0, 0.0, 1.0]], dtype=float), (mesh.n_points, 1)),
        atol=1e-6,
    )
```

- [ ] **Step 5: Run the focused test file to verify the new tests fail**

Run: `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_3axis_slicer.py'`

Expected: FAIL because `globalSmoothWeight` does not exist yet, `maxStressClipPercent` still defaults to `30.0`, no `global_smooth_weight` metadata exists, and the current final validation still raises before clamping.

- [ ] **Step 6: Commit the RED-state tests**

```bash
git add src/test/test_3axis_slicer.py
git commit -m "test: add 3AxisSlicer auto regularization coverage"
```

### Task 2: Add The Auto-Mode Global Regularization Parameters And Helpers

**Files:**
- Modify: `src/algorithms/slicer/3AxisSlicer.py`
- Test: `src/test/test_3axis_slicer.py`

- [ ] **Step 1: Extend the parameter model with the new default clip and global smooth weight**

```python
class Parameters(BaseModel):
    directionMode: Literal["Auto", "Specified"] = Field(default="Auto", ...)
    nozzleDirectionX: float = Field(default=0.0, ...)
    nozzleDirectionY: float = Field(default=0.0, ...)
    nozzleDirectionZ: float = Field(default=1.0, ...)
    nozzleApexAngleDeg: float = Field(default=30.0, ge=1.0, le=89.0, ...)
    maxStressClipPercent: float = Field(
        default=10.0,
        ge=1.0,
        le=100.0,
        title="MaxStressClipPercent",
        description="Clip stress magnitude at this percentage of the global maximum before weighting.",
    )
    globalSmoothWeight: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        title="GlobalSmoothWeight",
        description="Whole-field regularization weight used only in Auto mode.",
    )
```

- [ ] **Step 2: Add a helper that computes a global printable reference direction**

```python
def _compute_global_printable_direction(self, point_vectors, nozzle_angle_rad: float):
    average_direction = np.mean(np.asarray(point_vectors, dtype=float), axis=0, keepdims=True)
    average_direction = self._normalize_vectors(average_direction)
    average_direction = self._clamp_to_nozzle_cone(average_direction, nozzle_angle_rad)
    return np.tile(average_direction, (point_vectors.shape[0], 1))
```

- [ ] **Step 3: Add a helper that blends the local stress target with the global smooth target**

```python
def _blend_auto_targets(
    self,
    stress_target,
    global_target,
    stress_weight,
    global_smooth_weight: float,
):
    blended = (
        (1.0 - global_smooth_weight) * stress_target
        + global_smooth_weight * global_target
    )
    return self._normalize_vectors(blended, fallback=global_target)
```

- [ ] **Step 4: Add a helper that clamps and validates the final realized point field**

```python
def _finalize_point_direction_field(self, direction_field, nozzle_angle_rad: float, fallback_vectors):
    clamped = self._clamp_to_nozzle_cone(
        np.asarray(direction_field, dtype=float),
        nozzle_angle_rad,
        fallback_vectors=fallback_vectors,
    )
    self._validate_final_direction_field(clamped, nozzle_angle_rad)
    return clamped
```

- [ ] **Step 5: Add a helper that clamps the exported cell gradient field before validation**

```python
def _finalize_cell_gradient_field(self, cell_gradient, nozzle_angle_rad: float, fallback_vectors):
    clamped = self._clamp_to_nozzle_cone(
        np.asarray(cell_gradient, dtype=float),
        nozzle_angle_rad,
        fallback_vectors=fallback_vectors,
    )
    self._validate_non_degenerate_vectors(clamped, "Exported cell gradient field")
    self._validate_exported_cell_gradient_field(clamped, nozzle_angle_rad)
    return clamped
```

- [ ] **Step 6: Run the focused test file to verify the new parameter and helper scaffolding still leaves RED tests failing only on `run()` behavior**

Run: `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_3axis_slicer.py'`

Expected: FAILs move from missing parameter/helper surface to Auto-mode behavior mismatches, but import and instantiation still succeed.

- [ ] **Step 7: Commit the helper scaffolding**

```bash
git add src/algorithms/slicer/3AxisSlicer.py src/test/test_3axis_slicer.py
git commit -m "feat: add 3AxisSlicer auto regularization parameters"
```

### Task 3: Rework Auto Mode To Use Global Regularization And Clamp Final Drift

**Files:**
- Modify: `src/algorithms/slicer/3AxisSlicer.py`
- Test: `src/test/test_3axis_slicer.py`

- [ ] **Step 1: Update `_compute_target_direction()` so it returns the local printable stress target**

```python
def _compute_target_direction(self, current_direction, stress_direction, stress_weight, nozzle_angle_rad):
    vertical = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=float), (current_direction.shape[0], 1))
    orthogonal_direction = self._project_current_to_stress_orthogonal(current_direction, stress_direction)
    feasible_direction = self._clamp_to_nozzle_cone(
        orthogonal_direction,
        nozzle_angle_rad,
        fallback_vectors=current_direction,
    )
    target_direction = (1.0 - stress_weight[:, None]) * vertical + stress_weight[:, None] * feasible_direction
    return self._normalize_vectors(target_direction, fallback=vertical)
```

- [ ] **Step 2: Update the Auto-mode iteration loop to mix local and global targets**

```python
for _ in range(params.iterationCount):
    stress_target_direction = self._compute_target_direction(
        current_direction,
        stress_direction,
        stress_weight,
        nozzle_angle_rad,
    )
    global_target_direction = self._compute_global_printable_direction(
        current_direction,
        nozzle_angle_rad,
    )
    blended_target_direction = self._blend_auto_targets(
        stress_target_direction,
        global_target_direction,
        stress_weight,
        params.globalSmoothWeight,
    )
    updated_direction = self._rotate_towards(
        current_direction,
        blended_target_direction,
        step_angle_rad * stress_weight,
    )
```

- [ ] **Step 3: Keep the existing local neighbor smoothing and clamp after every update**

```python
updated_direction = self._smooth_point_vectors(
    updated_direction,
    edges,
    params.smoothingWeight,
)
updated_direction = self._clamp_to_nozzle_cone(
    updated_direction,
    nozzle_angle_rad,
    fallback_vectors=current_direction,
)
```

- [ ] **Step 4: Clamp the realized point field after reconstruction instead of validating raw drift**

```python
scalar_field, cell_gradient, reconstructed_direction = self._reconstruct_scalar_from_direction(
    mesh,
    updated_direction,
)
current_direction = self._finalize_point_direction_field(
    reconstructed_direction,
    nozzle_angle_rad,
    fallback_vectors=updated_direction,
)
```

- [ ] **Step 5: Clamp the final Auto-mode point and cell outputs before validation/export**

```python
final_direction = self._finalize_point_direction_field(
    final_direction,
    nozzle_angle_rad,
    fallback_vectors=reconstruction_direction,
)

cell_reference = np.mean(final_direction[mesh.cells.reshape(-1, 5)[:, 1:]], axis=1)
cell_gradient = self._finalize_cell_gradient_field(
    cell_gradient,
    nozzle_angle_rad,
    fallback_vectors=cell_reference,
)
```

- [ ] **Step 6: Export the new metadata field**

```python
mesh.field_data['global_smooth_weight'] = np.array([params.globalSmoothWeight], dtype=float)
```

- [ ] **Step 7: Run the focused test file and verify it is green**

Run: `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_3axis_slicer.py'`

Expected: PASS with the new default, metadata, and final clamp-before-validate behavior.

- [ ] **Step 8: Commit the Auto-mode implementation**

```bash
git add src/algorithms/slicer/3AxisSlicer.py src/test/test_3axis_slicer.py
git commit -m "feat: regularize 3AxisSlicer auto mode"
```

### Task 4: Verify Adjacent Behavior And Prevent Regressions

**Files:**
- Modify: `src/test/test_3axis_slicer.py`
- Test: `src/test/test_slicer.py`
- Test: `src/test/test_simple_principal_stress_field.py`

- [ ] **Step 1: Add a regression test that legacy diagnostics still exist in Auto mode**

```python
def test_auto_mode_keeps_existing_diagnostic_outputs(self):
    algorithm = threeAxisSlicer()
    mesh = _build_two_tetra_mesh_with_principal_stress()
    mesh_item = SimpleNamespace(pv_mesh=mesh)
    params = _make_params(directionMode="Auto")

    output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    for name in (
        "slicer_value",
        "stress_direction",
        "stress_weight",
        "target_direction",
        "gradient_point",
        "orthogonality_error_deg",
        "nozzle_tilt_deg",
    ):
        self.assertIn(name, output_mesh.point_data)
```

- [ ] **Step 2: Run the slicer-adjacent regression suites**

Run:
- `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_3axis_slicer.py'`
- `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_slicer.py'`
- `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_simple_principal_stress_field.py'`

Expected:
- `test_3axis_slicer.py`: PASS
- `test_slicer.py`: PASS
- `test_simple_principal_stress_field.py`: PASS

- [ ] **Step 3: If any cone-safety regression appears, fix the clamp path instead of weakening the safety assertions**

```python
final_direction = self._finalize_point_direction_field(
    final_direction,
    nozzle_angle_rad,
    fallback_vectors=reconstruction_direction,
)
cell_gradient = self._finalize_cell_gradient_field(
    cell_gradient,
    nozzle_angle_rad,
    fallback_vectors=cell_reference,
)
```

- [ ] **Step 4: Commit the verification pass**

```bash
git add src/algorithms/slicer/3AxisSlicer.py src/test/test_3axis_slicer.py
git commit -m "test: verify 3AxisSlicer auto regularization"
```
