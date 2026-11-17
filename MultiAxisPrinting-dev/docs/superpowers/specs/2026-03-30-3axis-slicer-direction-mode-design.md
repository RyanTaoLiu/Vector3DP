# 3AxisSlicer Direction Mode Design

## Goal

Extend `3AxisSlicer` so the nozzle direction can come from either:

- automatic optimization under the nozzle cone constraint, or
- a user-specified print direction.

The behavior must stay backward compatible for existing workflows that rely on the current automatic optimization.

## Parameters

Add the following parameters to `threeAxisSlicer.Parameters`:

- `directionMode`: enum-like string with values `Auto` and `Specified`
- `nozzleDirectionX`
- `nozzleDirectionY`
- `nozzleDirectionZ`

`Auto` remains the default.

## Direction Selection Behavior

### Auto mode

Keep the current iterative optimization workflow:

- build stress direction and stress weight from the selected vector field
- optimize a feasible nozzle / layer-normal direction field
- enforce `nozzleApexAngleDeg`
- use "stay as perpendicular as possible to principal stress" as the optimization objective

### Specified mode

Interpret `nozzleDirectionX/Y/Z` as the requested print direction:

- reject a zero-length vector with a clear `ValueError`
- normalize the vector
- clamp it to the nearest feasible direction inside `nozzleApexAngleDeg`
- record that clamping happened as a warning in result metadata
- use the clamped direction as the actual direction for scalar reconstruction

Specified mode must not drift away from the requested direction in order to improve stress orthogonality. Stress orthogonality remains diagnostic output only in this mode.

## Safety Rules

The final direction field used to reconstruct `slicer_value` must satisfy the nozzle cone constraint.

After reconstruction:

- if any direction contains non-finite values, raise an error
- if the final direction field still violates `nozzleApexAngleDeg` beyond tolerance, raise an error

This guarantees the output remains collision-safe with respect to the configured nozzle cone limit.

## Output Fields

Keep the existing outputs and clarify their meaning:

- `point_data['gradient_point']`: the actual direction used to reconstruct the scalar field
- `point_data['target_direction']`:
  - Auto mode: optimization target direction
  - Specified mode: user-requested direction after cone clamping

Add result metadata to `field_data`:

- `direction_mode`
- `specified_nozzle_direction_original`
- `specified_nozzle_direction_used`
- `specified_direction_clamped`

These metadata fields allow the UI and downstream algorithms to distinguish manual direction control from automatic optimization.

## Error Handling

Raise explicit errors for:

- missing or malformed selected vector field
- non-tetrahedral input mesh
- zero specified direction vector
- invalid or non-finite reconstructed direction field
- final direction field violating the nozzle cone constraint after reconstruction

Specified-mode clamping is not an error by itself; it is recorded as warning metadata.

## Testing

Add tests covering:

- Auto mode preserves the current optimization path
- Specified mode uses the provided direction for reconstruction
- Specified directions outside the nozzle cone are clamped and recorded in metadata
- Zero specified direction raises an error
- Final reconstructed directions still satisfy the nozzle cone constraint
