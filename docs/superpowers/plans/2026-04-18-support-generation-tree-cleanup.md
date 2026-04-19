# SupportGenerationTree Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove dead parameters and legacy helper paths from `SupportGenerationTree` while preserving the current active tree-support behavior and the new seed-grid filtering flow.

**Architecture:** Treat `run() -> _domain_generation() -> _envelope_extrapolation() -> _support_skeleton_generation()` as the only live algorithm path. Keep helpers that are reachable from that path, delete unreachable legacy clusters such as the old skeleton-generation branch and dead branching/history helpers, and adjust focused tests so they target only the cleaned active surface.

**Tech Stack:** Python, NumPy, PyVista, Pydantic, unittest

---

### Task 1: Add red tests that pin the cleaned public surface

**Files:**
- Modify: `src/test/test_support_generation_tree.py`
- Test: `src/test/test_support_generation_tree.py`

- [ ] **Step 1: Add a test that rejects legacy parameters on the cleaned parameter model**

```python
    def test_parameters_do_not_accept_removed_legacy_fields(self):
        with self.assertRaises(ValidationError):
            SupportGenerationTree.Parameters(iterationCurvatureRadius=15.0)

        with self.assertRaises(ValidationError):
            SupportGenerationTree.Parameters(historyMergeRadiusMultiplier=3.0)
```

- [ ] **Step 2: Add a test that legacy helper methods no longer exist on the class**

```python
    def test_legacy_helpers_are_removed_from_support_generation_tree(self):
        algorithm = _make_algorithm()

        self.assertFalse(hasattr(algorithm, "_support_skeleton_generation_legacy"))
        self.assertFalse(hasattr(algorithm, "_advance_layer_elements"))
        self.assertFalse(hasattr(algorithm, "_history_merge_radius"))
```

- [ ] **Step 3: Run the focused tree test file to verify it fails for the expected cleanup reasons**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe src/test/test_support_generation_tree.py`
Expected: FAIL because the cleaned surface tests will detect that legacy params and helpers still exist

- [ ] **Step 4: Commit the red tests**

```bash
git add src/test/test_support_generation_tree.py
git commit -m "test: cover support tree cleanup surface"
```

### Task 2: Delete unreachable legacy code from `supportGenerationTree.py`

**Files:**
- Modify: `src/algorithms/supportGeneration/supportGenerationTree.py`
- Modify: `src/test/test_support_generation_tree.py`

- [ ] **Step 1: Remove the legacy skeleton-generation branch and its dead parameter references**

```python
# delete the entire `_support_skeleton_generation_legacy()` method
# do not leave a stub or compatibility wrapper behind
```

- [ ] **Step 2: Remove dead helper clusters not reachable from the active tree path**

```python
# delete legacy helpers once verified unreachable from `_support_skeleton_generation()`, such as:
# - `_history_merge_radius`
# - `_limit_turn_towards`
# - `_resolve_envelope_field`
# - `_sample_field_directions`
# - `_bed_reaching_directions`
# - `_clamp_to_negative_z_cone`
# - `_apply_trunk_attraction`
# - `_apply_near_bed_verticalization`
# - `_build_trunk_regions`
# - `_choose_feasible_trunk_region`
# - `_merge_next_layer_candidates`
# - `_collect_historical_nodes`
# - `_find_history_merge_targets`
# - `_merge_target_reached_mask`
# - `_advance_layer_elements`
#
# remove `_points_inside_model_mask` and `_clamp_points_to_bed` too if they become unreachable after the cleanup
```

- [ ] **Step 3: Keep the active chain intact and minimal**

```python
# preserve:
# - Parameters fields currently used by active tests and the active path
# - seed-grid helpers
# - octree helpers used by `_support_skeleton_generation()`
# - mesh/output helpers used by `run()`
```

- [ ] **Step 4: Run the focused tree test file to verify the cleanup passes**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe src/test/test_support_generation_tree.py`
Expected: PASS

- [ ] **Step 5: Commit the cleanup**

```bash
git add src/algorithms/supportGeneration/supportGenerationTree.py src/test/test_support_generation_tree.py
git commit -m "refactor: remove support tree legacy code"
```

### Task 3: Verify active tree behavior still holds after cleanup

**Files:**
- Test: `src/test/test_support_generation_tree.py`

- [ ] **Step 1: Re-run the focused tree suite as fresh verification evidence**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe src/test/test_support_generation_tree.py`
Expected: PASS

- [ ] **Step 2: Check the cleanup result against the approved spec**

Use this checklist:
- the active `run() -> _support_skeleton_generation()` path is unchanged in behavior
- `seedGridSize` flow still works
- no remaining helper in the file references undefined legacy params
- `_support_skeleton_generation_legacy()` is gone
- removed helpers are no longer present on the class
- the file surface now matches the current tree-support implementation instead of mixed historical paths

Expected: every line matches before making any completion claim

- [ ] **Step 3: Commit the plan file if needed**

```bash
git add docs/superpowers/plans/2026-04-18-support-generation-tree-cleanup.md
git commit -m "docs: add support tree cleanup plan"
```
