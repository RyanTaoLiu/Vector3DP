# SupportGeneration Seed Grid Filter Design

## Goal

Add the same `xyz` seed-grid prefilter currently used by `SupportGenerationTree` to the existing `SupportGeneration` algorithm so both `tree` and `direct` branching modes start from a reduced set of unsupported seed points.

This change is intentionally scoped to `SupportGeneration` only. It comes before the planned `SupportGenerationRegular` split so the new regular variant can reuse the same seed-filter behavior later.

## Problem Summary

`SupportGeneration._support_skeleton_generation()` currently uses every unsupported boundary-face center above the bed as a start point:

- compute unsupported boundary faces
- convert them to face centers
- keep points with `z > 0`
- immediately seed tree/direct support propagation

This means:

- dense unsupported patches can produce many redundant start points
- both `tree` and `direct` modes pay the cost of propagating seeds that are spatially interchangeable
- the upcoming `SupportGenerationRegular` work would otherwise have to solve seed filtering independently

`SupportGenerationTree` already has a grid-based seed filter. The user wants the same filtering behavior applied to `SupportGeneration` first.

## Recommended Approach

Replicate the `SupportGenerationTree` seed-filter behavior directly inside `SupportGeneration`.

Why this approach is recommended now:

- it is the smallest change that gives the existing algorithm the desired behavior
- it keeps the current `SupportGeneration` public output contract unchanged
- it matches the user-approved `tree` implementation, reducing behavioral drift
- it prepares a clean baseline for the later `SupportGenerationRegular` split

## Scope

Modify only the seed-selection stage used by `SupportGeneration._support_skeleton_generation()`.

Do not change:

- the `tree` branching logic
- the `direct` branching logic
- envelope generation or extrapolation
- support skeleton output structure
- support tubing behavior

## Parameter Changes

Update `SupportGeneration.Parameters` with:

- `seedGridSize`
  - type `float`
  - default `0.0`
  - validation `>= 0.0`

Semantics:

- `seedGridSize <= 0`: disable seed-grid filtering and preserve current behavior
- `seedGridSize > 0`: use this as the `xyz` grid cell size for start-point filtering

## Seed Filter Behavior

Add the same helper behavior already used by `SupportGenerationTree`:

1. compute boundary-face centers
2. keep unsupported centers only
3. keep only candidates with `z > 0`
4. if `seedGridSize <= 0`, return those start points unchanged
5. otherwise:
   - compute local `bbox_min` over the candidate seed cloud
   - define bucket indices with `floor((point - bbox_min) / seedGridSize)`
   - keep one representative point per occupied `xyz` bucket
   - choose the candidate closest to the bucket center

The filtered start-point array then feeds the existing propagation logic for both branching modes.

## Integration Point

Integrate the filter in `SupportGeneration._support_skeleton_generation()` immediately after the current unsupported-face-center extraction and `z > 0` filtering, before:

- start-point logging
- tree/direct branch propagation state initialization
- any branch-mode-specific logic

Both `tree` and `direct` modes must receive the same filtered `startPoints`.

## Helper Structure

Mirror the tree implementation structure inside `SupportGeneration`:

- `_face_centers(boundary_mesh)` if needed
- `_grid_filter_seed_points(points)`

This is intentionally acceptable duplication for now because the user asked to get the behavior into `SupportGeneration` first, before broader refactoring.

## Non-Goals

- Do not extract a shared base helper between `SupportGeneration` and `SupportGenerationTree` in this change.
- Do not create `SupportGenerationRegular` in this change.
- Do not change `branchingMode`.
- Do not alter existing support field/extrapolation behavior.

## Testing Requirements

Update `src/test/test_support_generation_branching.py` with focused coverage for:

- `seedGridSize` exists on `SupportGeneration.Parameters` with default `0.0`
- negative `seedGridSize` is rejected by validation
- `seedGridSize = 0` preserves multi-point unsupported output
- positive `seedGridSize` performs the same `xyz` bucket reduction behavior as the tree implementation
- both `tree` and `direct` modes initialize from the filtered start-point count, not the raw unsupported-face count

The existing branching tests should continue to pass after the new filter is added.

## Success Criteria

This work is successful when:

- `SupportGeneration` exposes `seedGridSize`
- filtered seeds behave the same way as in `SupportGenerationTree`
- both `tree` and `direct` modes consume the filtered seeds
- focused support-generation tests pass without changing the existing output contract
