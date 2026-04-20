# Support Generation Orientation Design

## Goal

Add a new support-generation-related preprocessing algorithm that estimates a preferred build orientation from a tetrahedral scalar field, rotates the model so the averaged inward-facing boundary gradient aligns with `+Z`, keeps the model center effectively stable during rotation, then offsets the rotated model upward along `+Z` by a configurable fraction of the model height before the user runs support generation.

## Problem Summary

Current support generation assumes the mesh orientation is already suitable. The user wants a lightweight way to infer a promising print orientation directly from a tetrahedral scalar field:

- inspect all boundary triangles of the tetra mesh
- find the tetrahedron that owns each boundary triangle
- compute the scalar gradient on that tetrahedron
- decide whether that gradient points inward or outward relative to the boundary-face normal
- keep only the inward-pointing gradients
- average them into a single preferred inward direction
- rotate the whole model so that direction aligns with `+Z`
- preserve the model center during rotation as much as practical
- then offset the rotated model upward by `15%` of the model height

This preprocessing output is intended to feed the existing `SupportGeneration` workflow.

## Recommended Approach

Implement this as a separate algorithm under `src/algorithms/supportGeneration/` rather than embedding it inside `SupportGeneration.run()`.

Why:

- it keeps orientation inference separate from support construction
- it can be reused independently for inspection and experimentation
- it is much easier to test than a deeply integrated support-generation branch

## Non-Goals

- Do not automatically run `SupportGeneration` from this new algorithm.
- Do not replace the existing support generation logic.
- Do not optimize over many candidate rotations.
- Do not add a UI wizard in this change.
- Do not tetrahedralize surface meshes inside this algorithm; input is expected to already be a tetrahedral mesh.

## New Algorithm

### Name

Recommended class name: `SupportGenerationOrientation`

Recommended file:

- `src/algorithms/supportGeneration/supportGenerationOrientation.py`

### Input

- tetrahedral `pv.UnstructuredGrid`
- one `point_scalar` field name
- parameter `zOffsetRatio`
  - default `0.15`
  - valid range should be conservative, e.g. `0.0 <= zOffsetRatio <= 1.0`

### Output

Return a transformed tetrahedral mesh copy.

The returned mesh should include orientation metadata so downstream tools can inspect what happened.

Recommended output metadata:

- `field_data["orientation_inward_average"]`
- `field_data["orientation_rotation_axis"]`
- `field_data["orientation_rotation_angle_deg"]`
- `field_data["orientation_z_offset"]`
- `field_data["orientation_source_scalar"]`

## Geometry And Field Rules

### Gradient source

Use the scalar field on tetra points and compute one gradient per tetrahedral cell.

Preferred implementation source:

- `algorithms.tools.tetraOperator.compute_cell_gradient(mesh, scalar_name)`

This avoids duplicating tetra gradient math that already exists in the codebase.

### Boundary extraction

Extract the boundary surface from the tetra mesh and compute triangle normals.

For each boundary triangle:

- find its three point ids in the tetra mesh
- find the unique tetrahedron that contains exactly those three point ids as one of its faces
- read the gradient of that tetrahedron

The owner lookup must be deterministic and should raise a clear error if a boundary triangle cannot be matched to exactly one tetrahedron.

### Inward vs outward test

Let:

- `n` = outward boundary face normal
- `g` = owning tetrahedron scalar gradient

Interpretation:

- if `dot(n, g) < 0`, then the gradient points inward
- if `dot(n, g) >= 0`, then the gradient points outward or tangent enough to ignore

Only inward-pointing gradients participate in the average.

### Averaging

Average the inward gradients in vector form, then normalize the result.

If no inward-facing gradients exist, raise a clear error rather than silently guessing.

If the averaged vector is near zero after cancellation, raise a clear error.

## Transform Rules

### Rotation target

Rotate the mesh so the normalized averaged inward vector aligns with `+Z = [0, 0, 1]`.

### Rotation center

Use the mesh center as the rotation pivot so the model center remains effectively unchanged by rotation.

Recommended center source:

- `mesh.center`

The rotation itself should not introduce a net translation other than numerical noise.

### Upward offset

After rotation, compute the model height from the rotated mesh bounds:

- `height = z_max - z_min`

Then translate the mesh upward by:

- `z_offset = zOffsetRatio * height`

Default:

- `zOffsetRatio = 0.15`

This offset is always along global `+Z`.

### Center behavior

Expected center behavior:

- before offset: the rotated mesh center should remain approximately equal to the original center
- after offset: the final center should differ from the rotated center only by `[0, 0, z_offset]`

## Suggested Public Behavior

When run successfully, the algorithm should:

1. validate that the input mesh is tetrahedral
2. validate that the selected scalar field exists on points
3. compute per-tetra gradients
4. extract the boundary triangles and outward normals
5. map each boundary triangle to its owning tetrahedron
6. collect inward gradients
7. compute the normalized inward average
8. compute the rotation aligning that vector to `+Z`
9. rotate the mesh around its center
10. compute rotated height
11. offset upward by `zOffsetRatio * height`
12. attach metadata and return the transformed mesh copy

## Error Handling

Raise explicit errors for:

- non-tetrahedral input mesh
- missing scalar field
- scalar field not living on tetra points
- empty mesh
- boundary face without exactly one owning tetrahedron
- no inward-pointing boundary gradients
- averaged inward direction too small to normalize
- non-finite gradients or transform outputs

## Testing

Add focused unit/integration coverage for:

- parameter default exposes `zOffsetRatio = 0.15`
- inward/outward test keeps only `dot(normal, gradient) < 0`
- averaging inward vectors produces a normalized preferred direction
- computed rotation maps the preferred direction onto `+Z`
- rotating about mesh center preserves center before offset
- final translation adds exactly `height * 0.15` to `z`
- returned mesh stores the expected metadata
- invalid inputs raise clear errors

Recommended test file:

- `src/test/test_support_generation_orientation.py`

## Integration With Existing Workflow

This algorithm is intentionally a preprocessing step.

Expected user flow:

1. run `SupportGenerationOrientation` on the tetra mesh with the chosen scalar field
2. use the returned transformed tetra mesh as the input to `SupportGeneration`

This keeps support generation itself unchanged while enabling orientation-aware preparation.
