# SupportGenerationTree Layered Hierarchy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor `SupportGenerationTree` from path-based stepping into a layered hierarchical tree builder that merges branches level-by-level like Orca/Prusa organic supports.

**Architecture:** Replace the current per-seed stepping state with per-layer active support elements. Each layer computes cone-limited downward candidates, chooses either trunk-directed cone descent or vertical descent, merges candidates into shared parent elements, then emits a shared-node graph. The final skeleton mesh is built from graph nodes and edges, and the tube geometry remains downstream of that graph.

**Tech Stack:** Python, NumPy, SciPy cKDTree, PyVista, unittest

---

### Task 1: Lock in layered-element behavior with failing tests

**Files:**
- Modify: `src/test/test_support_generation_tree.py`
- Test: `src/test/test_support_generation_tree.py`

- [ ] **Step 1: Write a failing test for layer-step element merging**

```python
def test_advance_layer_elements_merges_two_elements_into_one_parent():
    elements = [
        {"node_id": 0, "point": np.array([-0.05, 0.0, 1.0])},
        {"node_id": 1, "point": np.array([0.05, 0.0, 1.0])},
    ]
    next_elements, edges = algorithm._advance_layer_elements(elements, field_rbf, history_nodes)
    assert len(next_elements) == 1
    assert len(edges) == 2
```

- [ ] **Step 2: Run the tree tests to verify red**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe .\src\test\test_support_generation_tree.py`
Expected: FAIL because `_advance_layer_elements` does not exist yet

- [ ] **Step 3: Add a failing test for shared parent graph topology**

```python
def test_layer_step_reuses_single_parent_node_for_merged_children():
    ...
```

- [ ] **Step 4: Re-run the tree tests to keep them red**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe .\src\test\test_support_generation_tree.py`
Expected: FAIL for the same missing helper reason

### Task 2: Introduce layered active elements and graph emission

**Files:**
- Modify: `src/algorithms/supportGeneration/supportGenerationTree.py`
- Modify: `src/test/test_support_generation_tree.py`

- [ ] **Step 1: Add a minimal active-element representation**

```python
def _make_active_element(self, node_id, point):
    return {"node_id": int(node_id), "point": np.asarray(point, dtype=float)}
```

- [ ] **Step 2: Add `_advance_layer_elements(...)`**

```python
def _advance_layer_elements(self, active_elements, fieldRBF, history_nodes):
    # project one layer down
    # choose cone-descent toward trunk or vertical fallback
    # merge same-layer candidates into shared parents
    # return next active elements and emitted graph edges
```

- [ ] **Step 3: Rewire `_support_skeleton_generation(...)` to iterate over active elements**

```python
active_elements = [self._make_active_element(i, p) for i, p in enumerate(startPoints)]
while active_elements:
    active_elements, new_edges = self._advance_layer_elements(...)
```

- [ ] **Step 4: Emit the skeleton from shared graph nodes/edges**

```python
skeleton = self._build_skeleton_mesh_from_graph(node_points, edge_list)
```

- [ ] **Step 5: Run the tree tests to verify green**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe .\src\test\test_support_generation_tree.py`
Expected: PASS

### Task 3: Verify regression safety

**Files:**
- Test: `src/test/test_support_generation_tree.py`
- Test: `src/test/test_support_generation_branching.py`
- Test: `src/test/test_support_generation_lazy_import.py`

- [ ] **Step 1: Run focused tree tests**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe .\src\test\test_support_generation_tree.py`
Expected: PASS

- [ ] **Step 2: Run support branching regressions**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe .\src\test\test_support_generation_branching.py`
Expected: PASS

- [ ] **Step 3: Run lazy import regressions**

Run: `G:/Programs/anaconda3/envs/MAP/python.exe .\src\test\test_support_generation_lazy_import.py`
Expected: PASS
