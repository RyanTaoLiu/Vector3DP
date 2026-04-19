# SupportGenerationRegular Design

## Goal

Add a new `SupportGenerationRegular` algorithm by copying the current `SupportGeneration` structure into a separate file and removing the tree/direct branching behavior.

The new algorithm should keep the same top-level output structure as `SupportGeneration`:

- `envelope`
- `skeleton`
- `support`

It should reuse the existing unsupported-seed extraction and seed-grid filtering behavior, but generate regular supports by tracing each filtered seed straight downward along global `-Z`.

## Scope

Create a new file:

- `src/algorithms/supportGeneration/supportGenerationRegular.py`

Create a new class:

- `SupportGenerationRegular`

Keep these stages aligned with the existing support-generation pipeline:

- `_domain_generation()`
- `_envelope_extrapolation()`
- seed filtering via `_unsupported_seed_points()`
- `run()` output contract

Replace only the support-skeleton generation behavior with a regular vertical support implementation.

## Non-Goals

This change does not:

- modify the existing `SupportGeneration` class
- refactor `SupportGeneration` and `SupportGenerationTree` into a shared base
- write envelope fields back into the support output
- preserve tree/direct branching mode behavior inside the new regular algorithm

## File Strategy

Use `supportGeneration.py` as the starting point and copy it into `supportGenerationRegular.py`.

Then remove tree-specific behavior so the new file stays structurally familiar, but its active support path is only the regular vertical-support path.

This keeps the split low-risk and avoids entangling the current tree-capable implementation while the new regular variant is introduced.

## Parameter Surface

`SupportGenerationRegular.Parameters` should stay close to the existing parameter shell, but remove parameters that only exist for tree/direct branching.

Keep:

- `cliffAngle`
- `movingRatio`
- `layerThickness`
- `supportRadius`
- `seedGridSize`

Remove:

- `iterationStep`
- `iterationCurvatureRadius`
- `branchingMode`

The new algorithm does not iterate, does not steer by field direction, and does not choose between tree/direct branching modes.

## Seed Selection

`SupportGenerationRegular` should reuse the same seed filtering behavior already implemented in the current `SupportGeneration` worktree copy:

1. read unsupported boundary faces
2. convert them to face centers
3. keep only points with `z > 0`
4. apply the existing `seedGridSize` `xyz` grid filter

This means regular supports start from the same filtered seed set that the current tree/direct implementation now uses.

## Regular Skeleton Behavior

Each filtered seed produces one independent vertical support segment.

For each seed:

1. shoot a ray along global `-Z`
2. ignore the self-hit on the originating unsupported face
3. if the ray hits the model below the seed, stop at the nearest valid lower hit
4. otherwise stop at the bed plane `z = 0`

The resulting support skeleton is a collection of two-point polylines:

- `[seed, landing_point]`

There is no branching, merging, steering, curvature limiting, or history-based attachment.

## Ray-Trace Rules

Use the boundary mesh for intersection checks.

Recommended implementation behavior:

- start ray tracing from a point slightly below the seed by a small epsilon along `-Z`
- trace toward a point far below the model
- reject hits that are effectively the originating face/self-intersection
- among remaining hits, choose the nearest valid point below the seed
- if no valid hit remains, use `(seed_x, seed_y, 0.0)`

The self-hit rejection is required so a seed does not immediately terminate on the same unsupported face that generated it.

## Skeleton And Output

`_support_skeleton_generation()` should return a `skeleton` mesh built from the vertical line segments.

As with the existing implementation:

- annotate skeleton metadata if that helper remains useful
- generate `support` with `skeleton.tube(radius=self.params.supportRadius)` when there are skeleton cells
- preserve the `run()` result shape so callers still receive `envelope`, `skeleton`, and optionally `support`

The output contract should match `SupportGeneration`, even though the internal skeleton-generation strategy is different.

## Testing Requirements

Add a focused test file for the new algorithm, or extend the current support-generation tests if that is the clearer local pattern.

Required coverage:

- `SupportGenerationRegular.Parameters` exposes only the regular-support parameter surface
- `seedGridSize` is preserved and validated
- unsupported seeds are filtered through the same grid filter behavior
- each seed generates a vertical line segment
- self-hit on the originating unsupported face is ignored
- a valid lower model hit stops the support at the hit point
- no lower model hit causes the support to stop at `z = 0`
- `run()` preserves the `envelope` / `skeleton` / `support` output structure

## Success Criteria

This work is successful when:

- `supportGenerationRegular.py` exists with a `SupportGenerationRegular` class
- the new class no longer contains tree/direct branching behavior
- supports are generated only by vertical `-Z` projection from filtered seeds
- self-hits on the originating unsupported face are ignored
- supports stop on the first valid lower model hit or the bed plane
- the algorithm preserves the same top-level output contract as `SupportGeneration`
