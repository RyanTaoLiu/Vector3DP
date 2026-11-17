# 3-Axis Layer Collision Detection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add fixed-Z collision detection for slicer-generated layers.

**Architecture:** Keep the existing `CollectionDetectLayers` algorithm class, but split deterministic layer grouping, sampling, and fixed-Z nozzle placement into small helper methods. The FCL collision loop consumes those helpers and returns visualization meshes.

**Tech Stack:** Python, PyVista, NumPy, python-fcl, unittest.

---

### Task 1: Tests For 3-Axis Helpers

**Files:**
- Create: `src/test/test_collision_detect_layers.py`
- Modify: `src/algorithms/collisionDetect/collectionDetectLayers.py`

- [ ] **Step 1: Write the failing tests**

Add tests that instantiate `CollectionDetectLayers`, build simple `pv.MultiBlock` layer meshes, and assert grouping, sampling, and fixed-Z transform behavior.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m unittest src.test.test_collision_detect_layers`
Expected: FAIL because the helper methods are not implemented yet.

- [ ] **Step 3: Implement helpers**

Add `ordered_layers_from_multiblock()`, `sample_layer_points()`, `fixed_z_transform_components()`, and `apply_transform_components_to_mesh()`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m unittest src.test.test_collision_detect_layers`
Expected: PASS.

### Task 2: Wire Helpers Into Collision Loop

**Files:**
- Modify: `src/algorithms/collisionDetect/collectionDetectLayers.py`

- [ ] **Step 1: Write a focused run-path test where possible**

Use pure helper output for assertions when FCL is unavailable.

- [ ] **Step 2: Replace local-normal alignment in `run()`**

Use fixed-Z placement for the 3-axis path and keep previous-layer accumulation.

- [ ] **Step 3: Run collision and slicer tests**

Run: `python -m unittest src.test.test_collision_detect_layers src.test.test_slicer`
Expected: PASS in a configured Python environment.
