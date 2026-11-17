# 3AxisSlicer Auto Regularization Design

## Goal

Stabilize `3AxisSlicer` Auto mode so the final reconstructed direction field remains printable under `nozzleApexAngleDeg`, while avoiding the current failure mode where only a small subset of vertices strongly satisfies the local objectives and the reconstructed field drifts outside the nozzle cone.

This change also updates the default stress clipping behavior to make the algorithm less dominated by low-value stress regions.

## Problem Summary

Current Auto mode behaves like a mostly local iterative optimizer:

- it tries to make each pointwise direction as perpendicular as possible to the principal stress
- it applies only local neighbor smoothing
- it reconstructs a scalar field from that direction field
- it validates the reconstructed direction field against `nozzleApexAngleDeg`

In practice, this can fail with:

- `ValueError("Final reconstructed direction field violates nozzleApexAngleDeg.")`

The likely cause is that the final LSQ reconstruction and point/cell conversion introduce small but real cone violations after the local optimization stage. The current implementation validates the final field but does not actively regularize the whole direction field toward a globally coherent printable solution.

## Design Goals

- Keep `nozzleApexAngleDeg` as a hard constraint for the final printable direction field.
- Keep "as perpendicular as possible to principal stress" as a soft objective in Auto mode.
- Add a global smoothness objective so the whole field evolves coherently instead of only satisfying the local objective at a few points.
- Preserve the existing `Specified` direction mode behavior.
- Change `maxStressClipPercent` default from `30.0` to `10.0`.

## Non-Goals

- Do not replace the current Auto optimizer with a brand-new global solver.
- Do not relax the final nozzle cone constraint into a soft constraint.
- Do not change `Specified` mode into a stress-aware optimizer.

## Parameter Changes

Update `threeAxisSlicer.Parameters` as follows:

- `maxStressClipPercent`
  - default changes from `30.0` to `10.0`
- `globalSmoothWeight: float`
  - default `0.35`
  - range `[0.0, 1.0]`
  - description: weight of the global direction-field regularization term in Auto mode

Existing parameters remain:

- `smoothingWeight`
  - continues to mean local neighbor smoothing
- `nozzleApexAngleDeg`
  - default remains `30.0` unless changed later by explicit user request

## Objective Model

### Hard constraint

`nozzleApexAngleDeg` remains a hard constraint on the actual printable direction field.

That means:

- the working Auto-mode direction field must be clamped into the nozzle cone after every update step
- the reconstructed final point direction field must also end inside the nozzle cone
- the exported cell gradient field must remain inside the nozzle cone

### Soft objective 1: stress orthogonality

Auto mode continues to prefer directions perpendicular to the maximum principal stress.

This remains weighted by the clipped stress magnitude, so high-stress regions influence the direction field more strongly than low-stress regions.

### Soft objective 2: global smoothness

Add a global regularization target computed from the current Auto-mode direction field:

- compute a global average printable direction from the current point direction field
- normalize it
- pull each point direction toward that global printable direction by `globalSmoothWeight`

This is intentionally simple and stable. It reduces isolated aggressive directions and biases the solution toward a coherent whole-field orientation without forcing a perfectly constant field.

### Existing local smoothing

Keep the current edge-based neighbor smoothing step controlled by `smoothingWeight`.

The two smoothing mechanisms serve different purposes:

- `smoothingWeight`: local continuity between neighboring vertices
- `globalSmoothWeight`: whole-field coherence

## Auto Mode Update Rule

Each Auto-mode iteration should conceptually do this:

1. Compute the stress-orthogonal feasible target as today.
2. Compute a global printable reference direction from the current field.
3. Blend the two soft targets:
   - stress target weighted by `stress_weight`
   - global reference weighted by `globalSmoothWeight`
4. Rotate the current field toward the blended target.
5. Apply local neighbor smoothing.
6. Clamp the updated point field into the nozzle cone.
7. Reconstruct the scalar field and recover the realized point direction field.
8. Clamp the realized point field into the nozzle cone before the next iteration.

This preserves the current iterative structure while adding explicit whole-field regularization.

## Final Reconstruction Behavior

The final reconstructed point direction field should no longer be handled as "validate only".

Instead:

1. reconstruct the final point field from the scalar field
2. clamp that realized point field into the nozzle cone
3. validate that the clamped field is finite and non-degenerate
4. build cell gradients
5. normalize and clamp the exported cell gradient field into the nozzle cone
6. validate the final exported point and cell fields

This keeps the cone angle as a hard constraint while making the final stage more robust to small reconstruction drift.

## Specified Mode

`Specified` mode remains unchanged in principle:

- user XYZ direction is normalized
- if needed it is clamped into the nozzle cone
- that clamped direction is used for reconstruction
- stress orthogonality stays diagnostic only

The new `globalSmoothWeight` parameter has no effect in `Specified` mode.

## Output Semantics

Keep existing outputs and add one more metadata field:

- `point_data['gradient_point']`
  - actual final printable point direction field
- `point_data['target_direction']`
  - Auto mode: blended optimization target
  - Specified mode: clamped specified direction
- `point_data['stress_weight']`
  - unchanged conceptually, but now derived using the new default clip of `10%`

Add:

- `field_data['global_smooth_weight']`

Keep:

- `field_data['direction_mode']`
- `field_data['specified_nozzle_direction_original']`
- `field_data['specified_nozzle_direction_used']`
- `field_data['specified_direction_clamped']`
- `field_data['max_stress_clip_value']`
- `field_data['nozzle_apex_angle_deg']`
- `field_data['iteration_count']`
- `field_data['iteration_step_angle_deg']`

## Error Handling

Still raise explicit errors for truly invalid outputs:

- non-finite stress field
- non-tetrahedral input
- zero specified direction
- non-finite final reconstructed direction field
- degenerate final reconstructed direction field
- non-finite exported cell gradient field

Do not raise just because the raw reconstructed field drifts slightly outside the cone before clamping. The pipeline should first clamp back into the feasible printable set, then validate.

## Testing

Add or update tests for:

- `maxStressClipPercent` default is `10.0`
- Auto mode preserves final point directions inside `nozzleApexAngleDeg`
- Auto mode preserves final cell gradients inside `nozzleApexAngleDeg`
- Auto mode still produces diagnostic stress orthogonality outputs
- Auto mode global regularization metadata is exported
- Specified mode remains unaffected by the new regularization weight
- Final reconstruction drift is corrected by cone clamping rather than failing spuriously

## Recommended Default Values

- `nozzleApexAngleDeg = 30.0`
- `maxStressClipPercent = 10.0`
- `globalSmoothWeight = 0.35`
- `smoothingWeight = 0.15`

These defaults aim to keep the current behavior recognizable while reducing local overfitting and improving printable stability.
