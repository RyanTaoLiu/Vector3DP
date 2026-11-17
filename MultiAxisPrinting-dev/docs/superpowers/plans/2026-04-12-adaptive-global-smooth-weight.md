# Adaptive Global Smooth Weight Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `globalSmoothWeight` adapt automatically in both reinforce slicer variants based on stress-direction coherence and per-iteration field stability, while preserving the current nozzle-cone guarantees.

**Architecture:** Keep the existing `Auto` / `Specified` split and the current cone-clamp pipeline. Add three small helper computations inside each variant: stress coherence, field stability, and adaptive global weight. Wire the adaptive weight only into `Auto` mode, emit logs and metadata, and verify behavior through focused synthetic tests plus a `temp2.vtk` smoke run.

**Tech Stack:** Python, NumPy, PyVista, unittest, existing tetraOperator reconstruction utilities

---

## File Structure

- Modify: `src/test/test_3axis_reinforce_slicer_variants.py`
  - Extend the existing variant regression suite with coherence/stability/logging assertions.
- Modify: `src/algorithms/slicer/3AxisReinforceSlicerAlternating.py`
  - Add adaptive-weight helper methods and use them in `Auto` mode.
- Modify: `src/algorithms/slicer/3AxisReinforceSlicerJoint.py`
  - Mirror the adaptive-weight logic in the joint update path.
- Create: `docs/superpowers/plans/2026-04-12-adaptive-global-smooth-weight.md`
  - This plan file.

No new shared utility module is needed for this iteration; keep scope tight and preserve the current file ownership.

### Task 1: Write the Regression Tests First

**Files:**
- Modify: `src/test/test_3axis_reinforce_slicer_variants.py`
- Test: `src/test/test_3axis_reinforce_slicer_variants.py`

- [ ] **Step 1: Add synthetic mesh helpers and stdout capture helpers**

```python
import contextlib
import io


def _build_low_coherence_stress_mesh() -> pv.UnstructuredGrid:
    mesh = _build_tetra_mesh_with_principal_stress()
    mesh.point_data["principal_stress"] = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    return mesh


def _run_algorithm_with_stdout(slicer_cls, mesh, **param_overrides):
    algorithm = slicer_cls()
    mesh_item = SimpleNamespace(pv_mesh=mesh)
    params = _make_params(slicer_cls, **param_overrides)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        result = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")
    return result, buffer.getvalue()
```

- [ ] **Step 2: Add failing tests for low coherence, adaptive logging, and metadata**

```python
    def _assert_low_coherence_keeps_adaptive_weight_small(self, slicer_cls):
        mesh = _build_low_coherence_stress_mesh()
        result, stdout = _run_algorithm_with_stdout(
            slicer_cls,
            mesh,
            directionMode="Auto",
            globalSmoothWeight=0.35,
            iterationCount=4,
            nozzleApexAngleDeg=45.0,
        )

        stress_coherence = float(np.asarray(result.field_data["stress_coherence"]).reshape(-1)[0])
        adaptive_max = float(np.asarray(result.field_data["adaptive_global_weight_max"]).reshape(-1)[0])

        self.assertLess(stress_coherence, 0.8)
        self.assertLess(adaptive_max, 0.2)
        self.assertIn("adaptive_global_weight", stdout)

    def _assert_high_coherence_produces_nonzero_adaptive_weight(self, slicer_cls):
        mesh = _build_tetra_mesh_with_principal_stress()
        result, stdout = _run_algorithm_with_stdout(
            slicer_cls,
            mesh,
            directionMode="Auto",
            globalSmoothWeight=0.35,
            iterationCount=4,
            nozzleApexAngleDeg=45.0,
        )

        stress_coherence = float(np.asarray(result.field_data["stress_coherence"]).reshape(-1)[0])
        adaptive_max = float(np.asarray(result.field_data["adaptive_global_weight_max"]).reshape(-1)[0])
        adaptive_mean = float(np.asarray(result.field_data["adaptive_global_weight_mean"]).reshape(-1)[0])

        self.assertGreater(stress_coherence, 0.8)
        self.assertGreater(adaptive_max, 0.0)
        self.assertGreater(adaptive_mean, 0.0)
        self.assertIn("field_stability", stdout)
```

- [ ] **Step 3: Add failing tests for first-iteration zero weight and cone preservation**

```python
    def _assert_first_iteration_starts_with_zero_adaptive_weight(self, slicer_cls):
        mesh = _build_tetra_mesh_with_principal_stress()
        _, stdout = _run_algorithm_with_stdout(
            slicer_cls,
            mesh,
            directionMode="Auto",
            globalSmoothWeight=0.35,
            iterationCount=3,
            nozzleApexAngleDeg=45.0,
        )

        self.assertIn("iter=0", stdout)
        self.assertIn("adaptive_global_weight=0.0000", stdout)

    def _assert_final_gradient_stays_inside_cone(self, slicer_cls):
        mesh = _build_tetra_mesh_with_principal_stress()
        result, _ = _run_algorithm_with_stdout(
            slicer_cls,
            mesh,
            directionMode="Auto",
            globalSmoothWeight=0.35,
            iterationCount=4,
            nozzleApexAngleDeg=45.0,
        )

        axis = np.asarray(result.field_data["global_print_direction_used"], dtype=float).reshape(-1, 3)[0]
        gradient = np.asarray(result.point_data["gradient_point"], dtype=float)
        alignment = gradient @ axis
        self.assertTrue(np.all(alignment >= math.cos(math.radians(45.0)) - 1e-6))
```

- [ ] **Step 4: Wire the tests into both variants**

```python
    def test_alternating_low_coherence_keeps_adaptive_weight_small(self):
        self._assert_low_coherence_keeps_adaptive_weight_small(AlternatingSlicer)

    def test_joint_low_coherence_keeps_adaptive_weight_small(self):
        self._assert_low_coherence_keeps_adaptive_weight_small(JointSlicer)

    def test_alternating_high_coherence_produces_nonzero_adaptive_weight(self):
        self._assert_high_coherence_produces_nonzero_adaptive_weight(AlternatingSlicer)

    def test_joint_high_coherence_produces_nonzero_adaptive_weight(self):
        self._assert_high_coherence_produces_nonzero_adaptive_weight(JointSlicer)
```

- [ ] **Step 5: Run the new tests and verify they fail for the right reason**

Run:

```powershell
& 'G:/Programs/anaconda3/envs/MAP/python.exe' '.\src\test\test_3axis_reinforce_slicer_variants.py'
```

Expected: FAIL because `stress_coherence`, `adaptive_global_weight_mean`, and `adaptive_global_weight_max` are not written yet, and the new log substrings are absent.

- [ ] **Step 6: Commit the failing test scaffolding**

```powershell
git add -- 'src/test/test_3axis_reinforce_slicer_variants.py'
git commit -m "test: cover adaptive reinforce global weight"
```

### Task 2: Implement Adaptive Weight in Alternating

**Files:**
- Modify: `src/algorithms/slicer/3AxisReinforceSlicerAlternating.py`
- Test: `src/test/test_3axis_reinforce_slicer_variants.py`

- [ ] **Step 1: Add helper methods for stress coherence, field stability, and adaptive weight**

```python
    def _compute_stress_coherence(self, stress_direction, stress_weight):
        active = np.asarray(stress_weight, dtype=float) > 1e-12
        if not np.any(active):
            return 0.0

        active_direction = np.asarray(stress_direction, dtype=float)[active]
        active_weight = np.asarray(stress_weight, dtype=float)[active]
        covariance = np.einsum("i,ij,ik->jk", active_weight, active_direction, active_direction)
        eigvals = np.linalg.eigvalsh(covariance)
        lam2 = float(eigvals[-1])
        lam1 = float(eigvals[-2]) if eigvals.size >= 2 else 0.0
        if lam2 <= 1e-12:
            return 0.0
        return float(np.clip((lam2 - lam1) / lam2, 0.0, 1.0))

    def _compute_field_stability(self, previous_direction, current_direction, step_angle_rad: float):
        if previous_direction is None:
            return 0.0
        cos_angle = np.clip(
            np.sum(previous_direction * current_direction, axis=1),
            -1.0,
            1.0,
        )
        mean_theta = float(np.mean(np.arccos(cos_angle)))
        if step_angle_rad <= 1e-12:
            return 1.0
        return float(np.clip(1.0 - mean_theta / step_angle_rad, 0.0, 1.0))

    def _compute_adaptive_global_weight(self, base_weight: float, stress_coherence: float, field_stability: float):
        adaptive_weight = float(base_weight) * float(stress_coherence) * float(field_stability)
        return float(np.clip(adaptive_weight, 0.0, float(base_weight)))
```

- [ ] **Step 2: Use the adaptive weight inside `Auto` mode and collect per-iteration history**

```python
        stress_coherence = self._compute_stress_coherence(stress_direction, stress_weight)
        adaptive_weight_history = []
        previous_direction = None

        for iteration_idx in range(params.iterationCount):
            field_stability = self._compute_field_stability(
                previous_direction,
                current_direction,
                step_angle_rad,
            )
            adaptive_global_weight = self._compute_adaptive_global_weight(
                params.globalSmoothWeight,
                stress_coherence,
                field_stability,
            )
            adaptive_weight_history.append(adaptive_global_weight)

            target_direction = self._blend_auto_targets(
                local_target_direction,
                global_target_direction,
                adaptive_global_weight,
            )
            previous_direction = current_direction.copy()
```

- [ ] **Step 3: Add iteration and final logs**

```python
            print(
                "[3AxisReinforceSlicerAlternating] iter="
                f"{iteration_idx}: field_stability={field_stability:.4f}, "
                f"adaptive_global_weight={adaptive_global_weight:.4f}, "
                f"global_axis={np.array2string(global_print_direction, precision=4)}"
            )

        print(
            "[3AxisReinforceSlicerAlternating] end: "
            f"stress_coherence={stress_coherence:.4f}, "
            f"adaptive_weight_min={min(adaptive_weight_history):.4f}, "
            f"adaptive_weight_mean={float(np.mean(adaptive_weight_history)):.4f}, "
            f"adaptive_weight_max={max(adaptive_weight_history):.4f}"
        )
```

- [ ] **Step 4: Write metadata fields for diagnostics**

```python
        mesh.field_data["stress_coherence"] = np.array([stress_coherence], dtype=float)
        mesh.field_data["adaptive_global_weight_mean"] = np.array(
            [float(np.mean(adaptive_weight_history))],
            dtype=float,
        )
        mesh.field_data["adaptive_global_weight_max"] = np.array(
            [float(np.max(adaptive_weight_history))],
            dtype=float,
        )
```

- [ ] **Step 5: Run the focused tests and verify Alternating now passes its cases**

Run:

```powershell
& 'G:/Programs/anaconda3/envs/MAP/python.exe' '.\src\test\test_3axis_reinforce_slicer_variants.py'
```

Expected: the Alternating-related adaptive tests pass; Joint-related adaptive tests still fail until Task 3 is implemented.

- [ ] **Step 6: Commit the Alternating implementation**

```powershell
git add -- 'src/algorithms/slicer/3AxisReinforceSlicerAlternating.py' 'src/test/test_3axis_reinforce_slicer_variants.py'
git commit -m "feat: add adaptive weight to alternating reinforce slicer"
```

### Task 3: Implement Adaptive Weight in Joint

**Files:**
- Modify: `src/algorithms/slicer/3AxisReinforceSlicerJoint.py`
- Test: `src/test/test_3axis_reinforce_slicer_variants.py`

- [ ] **Step 1: Add the same helper methods to the joint variant**

```python
    def _compute_stress_coherence(self, stress_direction, stress_weight):
        active = np.asarray(stress_weight, dtype=float) > 1e-12
        if not np.any(active):
            return 0.0
        active_direction = np.asarray(stress_direction, dtype=float)[active]
        active_weight = np.asarray(stress_weight, dtype=float)[active]
        covariance = np.einsum("i,ij,ik->jk", active_weight, active_direction, active_direction)
        eigvals = np.linalg.eigvalsh(covariance)
        lam2 = float(eigvals[-1])
        lam1 = float(eigvals[-2]) if eigvals.size >= 2 else 0.0
        if lam2 <= 1e-12:
            return 0.0
        return float(np.clip((lam2 - lam1) / lam2, 0.0, 1.0))
```

- [ ] **Step 2: Apply the adaptive weight to both the target blend and the joint axis update**

```python
            adaptive_global_weight = self._compute_adaptive_global_weight(
                params.globalSmoothWeight,
                stress_coherence,
                field_stability,
            )

            global_print_direction = self._update_global_print_direction_joint(
                current_direction,
                stress_direction,
                stress_weight,
                adaptive_global_weight,
                fallback_direction=global_print_direction,
            )

            target_direction = self._blend_auto_targets(
                local_target_direction,
                global_target_direction,
                adaptive_global_weight,
            )
```

- [ ] **Step 3: Add the same metadata and logs as Alternating**

```python
        mesh.field_data["stress_coherence"] = np.array([stress_coherence], dtype=float)
        mesh.field_data["adaptive_global_weight_mean"] = np.array(
            [float(np.mean(adaptive_weight_history))],
            dtype=float,
        )
        mesh.field_data["adaptive_global_weight_max"] = np.array(
            [float(np.max(adaptive_weight_history))],
            dtype=float,
        )
```

- [ ] **Step 4: Run the focused suite and verify all variant tests are green**

Run:

```powershell
& 'G:/Programs/anaconda3/envs/MAP/python.exe' '.\src\test\test_3axis_reinforce_slicer_variants.py'
```

Expected: PASS for the existing cone-axis tests and the new adaptive-weight tests for both variants.

- [ ] **Step 5: Commit the Joint implementation**

```powershell
git add -- 'src/algorithms/slicer/3AxisReinforceSlicerJoint.py' 'src/test/test_3axis_reinforce_slicer_variants.py'
git commit -m "feat: add adaptive weight to joint reinforce slicer"
```

### Task 4: Regression Verification and `temp2.vtk` Smoke Run

**Files:**
- Modify: none
- Test: `src/test/test_3axis_reinforce_slicer_variants.py`

- [ ] **Step 1: Re-run the focused variant regression suite**

Run:

```powershell
& 'G:/Programs/anaconda3/envs/MAP/python.exe' '.\src\test\test_3axis_reinforce_slicer_variants.py'
```

Expected: PASS

- [ ] **Step 2: Re-run the existing reinforce slicer regression suite**

Run:

```powershell
& 'G:/Programs/anaconda3/envs/MAP/python.exe' '.\src\test\test_3axis_reinforce_slicer.py'
```

Expected: PASS

- [ ] **Step 3: Run a manual smoke script on `temp2.vtk` for both variants**

```powershell
@'
import importlib
import os
import sys
from types import SimpleNamespace
import numpy as np
import pyvista as pv

sys.path.insert(0, os.path.abspath('src'))

alts = importlib.import_module('algorithms.slicer.3AxisReinforceSlicerAlternating').threeAxisReinforceSlicerAlternating
joint = importlib.import_module('algorithms.slicer.3AxisReinforceSlicerJoint').threeAxisReinforceSlicerJoint

mesh = pv.read(r'data/mesh/temp2.vtk')

for name, cls in [('Alternating', alts), ('Joint', joint)]:
    result = cls().run(
        cls.Parameters(
            directionMode='Auto',
            nozzleApexAngleDeg=45.0,
            maxStressClipPercent=10.0,
            globalSmoothWeight=0.35,
            iterationCount=5,
            iterationStepAngleDeg=5.0,
            smoothingWeight=0.05,
            minActiveStressWeight=0.05,
        ),
        mesh=SimpleNamespace(pv_mesh=mesh.copy(deep=True)),
        field_name='principal_stress',
    )
    print(name)
    print('stress_coherence', float(np.asarray(result.field_data['stress_coherence']).reshape(-1)[0]))
    print('adaptive_global_weight_mean', float(np.asarray(result.field_data['adaptive_global_weight_mean']).reshape(-1)[0]))
    print('adaptive_global_weight_max', float(np.asarray(result.field_data['adaptive_global_weight_max']).reshape(-1)[0]))
'@ | & 'G:/Programs/anaconda3/envs/MAP/python.exe' -
```

Expected: both variants print finite `stress_coherence`, `adaptive_global_weight_mean`, and `adaptive_global_weight_max`, with `adaptive_global_weight_max <= globalSmoothWeight`.

- [ ] **Step 4: Commit the verification checkpoint**

```powershell
git status --short
git commit --allow-empty -m "chore: verify adaptive reinforce global weight"
```
