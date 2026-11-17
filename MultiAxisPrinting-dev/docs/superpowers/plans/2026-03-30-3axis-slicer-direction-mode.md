# 3AxisSlicer Direction Mode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `Auto` and `Specified` nozzle-direction modes to `3AxisSlicer`, preserving current automatic optimization while allowing an explicit print direction that is clamped to the nozzle cone and recorded in result metadata.

**Architecture:** Keep all behavior inside `src/algorithms/slicer/3AxisSlicer.py` so the existing algorithm registration and widget generation continue to work. Extend the parameter model with a mode switch and XYZ inputs, add a small set of helper methods for specified-direction validation and post-reconstruction cone checks, and cover the new behavior with focused unit tests in a dedicated test file.

**Tech Stack:** Python, PyVista, NumPy, Pydantic, unittest

---

### Task 1: Lock Down The New Direction-Mode Behavior With Failing Tests

**Files:**
- Create: `src/test/test_3axis_slicer.py`
- Modify: `src/algorithms/slicer/3AxisSlicer.py`
- Test: `src/test/test_3axis_slicer.py`

- [ ] **Step 1: Write the failing test for the new parameters**

```python
def test_parameters_expose_direction_mode_and_xyz_inputs(self):
    self.assertEqual(
        list(threeAxisSlicer.Parameters.model_fields.keys()),
        [
            "directionMode",
            "nozzleDirectionX",
            "nozzleDirectionY",
            "nozzleDirectionZ",
            "nozzleApexAngleDeg",
            "maxStressClipPercent",
            "iterationCount",
            "iterationStepAngleDeg",
            "smoothingWeight",
            "minActiveStressWeight",
        ],
    )
```

- [ ] **Step 2: Write the failing test for specified mode using the provided direction**

```python
def test_run_in_specified_mode_uses_requested_direction_for_reconstruction(self):
    algorithm = threeAxisSlicer()
    mesh_item = SimpleNamespace(pv_mesh=_build_tetra_mesh_with_vector_field())
    params = threeAxisSlicer.Parameters(
        directionMode="Specified",
        nozzleDirectionX=1.0,
        nozzleDirectionY=0.0,
        nozzleDirectionZ=0.0,
        nozzleApexAngleDeg=89.0,
    )

    output = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    expected = np.tile(np.asarray([1.0, 0.0, 0.0]), (output.n_points, 1))
    np.testing.assert_allclose(output.point_data["target_direction"], expected, atol=1e-6)
    np.testing.assert_allclose(output.field_data["specified_nozzle_direction_used"].reshape(-1), np.asarray([1.0, 0.0, 0.0]))
    self.assertEqual(output.field_data["direction_mode"][0], "Specified")
```

- [ ] **Step 3: Write the failing test for clamping outside the nozzle cone**

```python
def test_specified_direction_is_clamped_and_recorded_when_outside_cone(self):
    algorithm = threeAxisSlicer()
    mesh_item = SimpleNamespace(pv_mesh=_build_tetra_mesh_with_vector_field())
    params = threeAxisSlicer.Parameters(
        directionMode="Specified",
        nozzleDirectionX=1.0,
        nozzleDirectionY=0.0,
        nozzleDirectionZ=0.0,
        nozzleApexAngleDeg=30.0,
    )

    output = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    used = output.field_data["specified_nozzle_direction_used"].reshape(-1)
    self.assertGreaterEqual(float(used[2]), np.cos(np.deg2rad(30.0)) - 1e-6)
    self.assertEqual(int(output.field_data["specified_direction_clamped"][0]), 1)
```

- [ ] **Step 4: Write the failing test for zero specified direction**

```python
def test_specified_mode_rejects_zero_direction(self):
    algorithm = threeAxisSlicer()
    mesh_item = SimpleNamespace(pv_mesh=_build_tetra_mesh_with_vector_field())
    params = threeAxisSlicer.Parameters(
        directionMode="Specified",
        nozzleDirectionX=0.0,
        nozzleDirectionY=0.0,
        nozzleDirectionZ=0.0,
    )

    with self.assertRaisesRegex(ValueError, "zero"):
        algorithm.run(params, mesh=mesh_item, field_name="principal_stress")
```

- [ ] **Step 5: Write the failing test for auto mode staying within the cone**

```python
def test_auto_mode_output_stays_within_nozzle_cone(self):
    algorithm = threeAxisSlicer()
    mesh_item = SimpleNamespace(pv_mesh=_build_tetra_mesh_with_vector_field())
    params = threeAxisSlicer.Parameters(directionMode="Auto", nozzleApexAngleDeg=35.0)

    output = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    self.assertIn("slicer_value", output.point_data)
    self.assertEqual(output.field_data["direction_mode"][0], "Auto")
    self.assertGreaterEqual(float(output.point_data["gradient_point"][:, 2].min()), np.cos(np.deg2rad(35.0)) - 1e-6)
```

- [ ] **Step 6: Run the new test file to verify it fails for the expected reasons**

Run: `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_3axis_slicer.py'`

Expected: FAIL because `threeAxisSlicer.Parameters` does not yet contain `directionMode/nozzleDirectionX/Y/Z`, no specified-mode metadata exists, and zero-vector validation is missing.

- [ ] **Step 7: Commit the failing test scaffold**

```bash
git add src/test/test_3axis_slicer.py
git commit -m "test: add 3AxisSlicer direction mode coverage"
```

### Task 2: Implement Direction-Mode Selection And Validation In 3AxisSlicer

**Files:**
- Modify: `src/algorithms/slicer/3AxisSlicer.py`
- Test: `src/test/test_3axis_slicer.py`

- [ ] **Step 1: Extend the parameter model with the new UI-facing fields**

```python
class Parameters(BaseModel):
    directionMode: str = Field(
        default="Auto",
        title="DirectionMode",
        description="Choose whether to automatically optimize the nozzle direction or use a specified print direction.",
    )
    nozzleDirectionX: float = Field(default=0.0, title="NozzleDirectionX")
    nozzleDirectionY: float = Field(default=0.0, title="NozzleDirectionY")
    nozzleDirectionZ: float = Field(default=1.0, title="NozzleDirectionZ")
    nozzleApexAngleDeg: float = Field(...)
```

- [ ] **Step 2: Add a helper that validates and clamps a specified direction**

```python
def _resolve_specified_direction(self, params: Parameters, nozzle_angle_rad: float):
    original = np.asarray(
        [params.nozzleDirectionX, params.nozzleDirectionY, params.nozzleDirectionZ],
        dtype=float,
    )
    if not np.all(np.isfinite(original)):
        raise ValueError("Specified nozzle direction must be finite.")
    if float(np.linalg.norm(original)) <= 1e-12:
        raise ValueError("Specified nozzle direction cannot be zero.")

    normalized = self._normalize_vectors(original[None, :])[0]
    clamped = self._clamp_to_nozzle_cone(normalized[None, :], nozzle_angle_rad)[0]
    was_clamped = not np.allclose(normalized, clamped, atol=1e-8)
    return normalized, clamped, was_clamped
```

- [ ] **Step 3: Add a helper that enforces the final cone constraint after reconstruction**

```python
def _validate_final_direction_field(self, point_direction, nozzle_angle_rad: float):
    point_direction = np.asarray(point_direction, dtype=float)
    if not np.all(np.isfinite(point_direction)):
        raise ValueError("Final nozzle direction field contains non-finite values.")

    min_allowed_z = float(np.cos(nozzle_angle_rad)) - 1e-6
    if float(point_direction[:, 2].min()) < min_allowed_z:
        raise ValueError("Final nozzle direction field violates nozzleApexAngleDeg.")
```

- [ ] **Step 4: Branch the top-level `run()` method into `Auto` and `Specified` paths**

```python
mode = str(params.directionMode).strip().lower()
if mode not in {"auto", "specified"}:
    raise ValueError(f"Unsupported direction mode: {params.directionMode}")

if mode == "specified":
    original_direction, used_direction, was_clamped = self._resolve_specified_direction(
        params,
        nozzle_angle_rad,
    )
    current_direction = np.tile(used_direction[None, :], (n_points, 1))
    scalar_field, cell_gradient, reconstructed_direction = self._reconstruct_scalar_from_direction(
        mesh,
        current_direction,
    )
    current_direction = self._clamp_to_nozzle_cone(
        reconstructed_direction,
        nozzle_angle_rad,
        fallback_vectors=current_direction,
    )
    final_target_direction = np.tile(used_direction[None, :], (n_points, 1))
else:
    # keep the existing iterative optimization loop unchanged
```

- [ ] **Step 5: Validate the final direction field and store the new metadata**

```python
self._validate_final_direction_field(current_direction, nozzle_angle_rad)

mesh.field_data["direction_mode"] = np.asarray([params.directionMode], dtype=object)
if mode == "specified":
    mesh.field_data["specified_nozzle_direction_original"] = np.asarray(original_direction, dtype=float)[None, :]
    mesh.field_data["specified_nozzle_direction_used"] = np.asarray(used_direction, dtype=float)[None, :]
    mesh.field_data["specified_direction_clamped"] = np.asarray([int(was_clamped)], dtype=np.int64)
else:
    mesh.field_data["specified_nozzle_direction_original"] = np.asarray([[np.nan, np.nan, np.nan]], dtype=float)
    mesh.field_data["specified_nozzle_direction_used"] = np.asarray([[np.nan, np.nan, np.nan]], dtype=float)
    mesh.field_data["specified_direction_clamped"] = np.asarray([0], dtype=np.int64)
```

- [ ] **Step 6: Update the algorithm help text so the UI explains both modes**

```python
return (
    "Input a principal stress vector field. In Auto mode the slicer optimizes a feasible "
    "layer-normal field under the nozzle apex-angle constraint while trying to stay "
    "perpendicular to the principal stress. In Specified mode it reconstructs the scalar "
    "field from the requested print direction, clamps that direction to the nozzle cone if needed, "
    "and records the clamped result in field_data."
)
```

- [ ] **Step 7: Run the new test file to verify the implementation passes**

Run: `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_3axis_slicer.py'`

Expected: PASS with all direction-mode tests green.

- [ ] **Step 8: Commit the implementation**

```bash
git add src/algorithms/slicer/3AxisSlicer.py src/test/test_3axis_slicer.py
git commit -m "feat: add specified direction mode to 3AxisSlicer"
```

### Task 3: Verify Backward Compatibility And Result Safety

**Files:**
- Modify: `src/test/test_3axis_slicer.py`
- Test: `src/test/test_slicer.py`
- Test: `src/test/test_simple_principal_stress_field.py`

- [ ] **Step 1: Add a regression test that the output still contains the expected legacy fields**

```python
def test_output_keeps_existing_direction_and_diagnostic_fields(self):
    algorithm = threeAxisSlicer()
    mesh_item = SimpleNamespace(pv_mesh=_build_tetra_mesh_with_vector_field())
    params = threeAxisSlicer.Parameters(directionMode="Auto")

    output = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    for key in (
        "slicer_value",
        "stress_direction",
        "stress_weight",
        "target_direction",
        "gradient_point",
        "orthogonality_error_deg",
        "nozzle_tilt_deg",
    ):
        self.assertIn(key, output.point_data)
```

- [ ] **Step 2: Run the focused tests that cover slicer-adjacent workflows**

Run:
- `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_3axis_slicer.py'`
- `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_slicer.py'`
- `& 'G:\Programs\anaconda3\envs\MAP\python.exe' '.\src\test\test_simple_principal_stress_field.py'`

Expected:
- `test_3axis_slicer.py`: PASS
- `test_slicer.py`: PASS
- `test_simple_principal_stress_field.py`: PASS

- [ ] **Step 3: If any safety check fails, tighten the helper logic instead of weakening the tests**

```python
current_direction = self._clamp_to_nozzle_cone(
    reconstructed_direction,
    nozzle_angle_rad,
    fallback_vectors=current_direction,
)
self._validate_final_direction_field(current_direction, nozzle_angle_rad)
```

- [ ] **Step 4: Commit the verification pass**

```bash
git add src/algorithms/slicer/3AxisSlicer.py src/test/test_3axis_slicer.py
git commit -m "test: verify 3AxisSlicer direction mode compatibility"
```
