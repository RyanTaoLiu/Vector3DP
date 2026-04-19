# SupportGenerationTree Cleanup Design

## Goal

Remove dead parameters and legacy helper paths from `SupportGenerationTree` so the file reflects the current tree-support implementation instead of a mix of active logic and historical code.

The cleanup must preserve the current behavior of the active tree-support pipeline and keep the recent `seedGridSize` seed-filter feature intact.

## Problem Summary

`src/algorithms/supportGeneration/supportGenerationTree.py` currently mixes:

- the active tree-support execution path
- legacy support-generation code retained from earlier branching and curvature experiments
- helper functions that still reference parameters no longer present in `SupportGenerationTree.Parameters`

This creates three concrete problems:

- the file is harder to read because active and dead paths are interleaved
- some legacy helpers appear callable but would fail at runtime because they reference removed params such as `iterationCurvatureRadius` or `historyMergeRadiusMultiplier`
- maintenance work such as the new seed-grid feature has to navigate code that no longer belongs to the current algorithm contract

## Active Scope To Preserve

Keep the current behavior of the live path:

- `run()`
- `_build_lpd_from_scalar()`
- `_normalize_vector_field()`
- `_domain_generation()`
- `_envelope_extrapolation()`
- `_support_skeleton_generation()`

Keep all helpers directly or indirectly required by that path, including:

- seed extraction and seed-grid filtering
- octree leaf initialization
- octree level merging
- mesh building and metadata annotation
- boundary-intersection and bed-clamping behavior currently used by the active tree algorithm

## Cleanup Strategy

Use the current call graph as the deletion boundary.

Recommended rule:

- if a parameter, helper, or code block is not used by the active execution path and is not needed by current tests, remove it
- if a helper is only referenced by another removable legacy helper, remove the whole cluster together
- do not keep compatibility shims for deleted legacy interfaces inside this file

This is a cleanup, not a feature addition.

## What To Remove

### 1. Legacy skeleton-generation path

Remove:

- `_support_skeleton_generation_legacy()`

Why:

- it is not part of the active execution path
- it references legacy curvature-style parameters that the class no longer defines
- it duplicates support-generation logic that should not continue to live beside the active octree tree path

### 2. Legacy branching/history helpers no longer used by the active tree flow

Remove any helper that is no longer reachable from the active `_support_skeleton_generation()` path and is only leftover from older branching/history code.

Based on current inspection, this cleanup is expected to remove functions in the following categories when they are confirmed unreachable:

- legacy turn-limiting helpers
- historical-trunk merge helpers from the older branching model
- field-sampling helpers retained from the previous iterative propagation approach

Examples of likely removal candidates:

- `_history_merge_radius()`
- `_limit_turn_towards()`
- `_resolve_envelope_field()`
- `_sample_field_directions()`
- `_bed_reaching_directions()`
- `_clamp_to_negative_z_cone()`
- `_apply_trunk_attraction()`
- `_apply_near_bed_verticalization()`
- `_build_trunk_regions()`
- `_choose_feasible_trunk_region()`
- `_merge_next_layer_candidates()`
- `_collect_historical_nodes()`
- `_find_history_merge_targets()`
- `_merge_target_reached_mask()`
- `_points_inside_model_mask()` only if it becomes unreachable after the cleanup
- `_clamp_points_to_bed()` only if it becomes unreachable after the cleanup
- `_advance_layer_elements()`

The implementation phase must verify reachability before deleting each item.

## Parameter Cleanup

`SupportGenerationTree.Parameters` should contain only fields required by the active tree-support path and its current tests.

Keep:

- `cliffAngle`
- `movingRatio`
- `layerThickness`
- `supportRadius`
- `seedGridSize`
- `minLeafRadiusEdgeLengthMultiplier`
- `minNodeSizeEdgeLengthMultiplier`
- `iterationStep`

Do not reintroduce any legacy parameters.

Do not keep placeholder params solely to satisfy dead helper code.

## Non-Goals

- Do not redesign the tree-support algorithm.
- Do not change the current octree merge behavior.
- Do not change the semantics of the `seedGridSize` filter.
- Do not split this file into multiple modules in this task.
- Do not make broad refactors outside `supportGenerationTree.py` and its focused tests.

## Testing Requirements

Update `src/test/test_support_generation_tree.py` so it covers the cleaned public and internal surface that still matters.

The cleanup must keep passing:

- current seed-grid tests
- current octree tree-behavior tests that still target active helpers
- current run/output shape tests

Adjust or remove tests only when they target functions being intentionally deleted as dead code.

## Verification

At minimum, rerun:

- `src/test/test_support_generation_tree.py`

If cleanup touches behavior that overlaps adjacent support code, also rerun any directly relevant neighboring support tests before claiming completion.

## Risks

- A helper may look dead while still being indirectly used by the active path.
- Tests may currently miss one indirect dependency, so implementation must verify reachability carefully before deletion.
- Because the file has accumulated historical layers, cleanup may expose assumptions in existing tests that need to be rewritten to target active behavior instead of removed internals.

## Success Criteria

This cleanup is successful when:

- `supportGenerationTree.py` no longer contains obviously dead legacy code paths
- no remaining helper in the file references parameters that the class no longer defines
- the active tree-support pipeline behavior remains unchanged under focused tests
- the file is materially easier to understand because only the current tree-support implementation remains
