# SupportGenerationTree Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a new pure-tree support generation algorithm by copying the existing support generation implementation into a tree-only variant that can evolve independently.

**Architecture:** Keep the current `SupportGeneration` algorithm unchanged. Create a sibling `SupportGenerationTree` class that preserves the tree-generation pipeline, removes `direct` mode and `branchingMode`, and reuses the same lazy imports, envelope generation, skeleton generation, and support tube output structure.

**Tech Stack:** Python, PyVista, NumPy, Pydantic, unittest

---

### Task 1: Add failing tests for the new tree-only algorithm

**Files:**
- Create: `src/test/test_support_generation_tree.py`
- Test: `src/test/test_support_generation_tree.py`

- [ ] **Step 1: Write the failing test**

```python
from algorithms.supportGeneration.supportGenerationTree import SupportGenerationTree


def test_parameters_are_tree_only():
    params = SupportGenerationTree.Parameters()
    assert not hasattr(params, "branchingMode")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python .\src\test\test_support_generation_tree.py`
Expected: FAIL with module import error because `supportGenerationTree.py` does not exist yet

- [ ] **Step 3: Expand tests for tree behavior parity**

```python
def test_support_generation_tree_uses_tree_cluster_defaults():
    params = SupportGenerationTree.Parameters()
    assert params.clusterEpsEdgeLengthMultiplier == 4.0
    assert params.clusterUpdateInterval == 5
    assert params.historyMergeRadiusMultiplier == 3.0
```

- [ ] **Step 4: Re-run tests to keep them red**

Run: `python .\src\test\test_support_generation_tree.py`
Expected: FAIL for the same missing module/class reason

- [ ] **Step 5: Commit**

```bash
git add src/test/test_support_generation_tree.py
git commit -m "test: add support generation tree coverage"
```

### Task 2: Implement the new tree-only algorithm

**Files:**
- Create: `src/algorithms/supportGeneration/supportGenerationTree.py`
- Modify: `src/test/test_support_generation_tree.py`

- [ ] **Step 1: Copy the implementation skeleton from the existing algorithm**

```python
class SupportGenerationTree(AlgorithmBase):
    class Parameters(BaseModel):
        cliffAngle: float = Field(title="CliffAngle", default=45.0, ge=0, le=90)
        movingRatio: int = Field(title="MovingRatio", default=20, ge=0, le=100)
        layerThickness: float = Field(title="LayerThickness", default=0.8, ge=0.1, le=2)
        supportRadius: float = Field(title="SupportRadius", default=1.6, ge=0.01, le=10)
        clusterEpsEdgeLengthMultiplier: float = Field(title="ClusterEpsEdgeLengthMultiplier", default=4.0, ge=0.1, le=50.0)
        clusterUpdateInterval: int = Field(title="ClusterUpdateInterval", default=5, ge=1, le=100)
        historyMergeRadiusMultiplier: float = Field(title="HistoryMergeRadiusMultiplier", default=3.0, ge=0.1, le=20.0)
        iterationStep: float = Field(title="IterationStep", default=0.8, ge=0.01, le=1)
        iterationCurvatureRadius: float = Field(title="IterationCurvatureRadius", default=15.0, ge=0, le=90)
```

- [ ] **Step 2: Remove direct-mode branching and hardwire tree-path helpers**

```python
def _branching_mode(self) -> str:
    return "tree"
```

- [ ] **Step 3: Keep output behavior compatible with the existing support algorithm**

```python
def run(self, **kwargs):
    self.lpd_scalar_name = kwargs['field_name']
    self.lazyimport()
    self.mesh = kwargs['input_mesh'].copy()
    envelope = self._domain_generation()
    self.envelope = self._envelope_extrapolation(envelope)
    self.support_skeleton = self._support_skeleton_generation(self.envelope)
    self.support = self._support_generation(self.support_skeleton)
    return {
        'envelope': self.envelope,
        'support_skeleton': self.support_skeleton,
        'support': self.support,
    }
```

- [ ] **Step 4: Run the new tests and make them pass**

Run: `python .\src\test\test_support_generation_tree.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/algorithms/supportGeneration/supportGenerationTree.py src/test/test_support_generation_tree.py
git commit -m "feat: add support generation tree algorithm"
```

### Task 3: Verify compatibility with existing support generation tests

**Files:**
- Test: `src/test/test_support_generation_tree.py`
- Test: `src/test/test_support_generation_branching.py`
- Test: `src/test/test_support_generation_lazy_import.py`

- [ ] **Step 1: Run focused tree tests**

Run: `python .\src\test\test_support_generation_tree.py`
Expected: PASS

- [ ] **Step 2: Run existing branching regression tests**

Run: `python .\src\test\test_support_generation_branching.py`
Expected: PASS

- [ ] **Step 3: Run lazy import regression**

Run: `python .\src\test\test_support_generation_lazy_import.py`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/plans/2026-04-13-support-generation-tree.md
git commit -m "docs: add support generation tree implementation plan"
```
