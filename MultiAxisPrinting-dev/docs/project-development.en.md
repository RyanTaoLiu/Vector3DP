# MultiAxisPrinting Development Guide

## 1. Purpose

This document describes the current development baseline of the `MultiAxisPrinting` repository, including the current version, module boundaries, the mesh implementation under the Qt MVP-style architecture, the threading and decoupling strategy of the `algorithms` module, the lazy-loading mechanism, the recommended Git workflow, and the completed/TODO status of each major module.

Chinese version:

- `docs/project-development.md`

Related templates:

- `docs/templates/algorithm_template.py`
- `docs/templates/test_algorithm_template.py`

Documentation contributor reference used in branch examples:

- `ltaocg`

## 2. Current Version Information

- Project name: `MultiAxisPrinting`
- Formal version: `0.1.0`
- Canonical version source: repository-root `VERSION`
- Current development branch: `dev`
- Current baseline commit: `635089a`
- Baseline commit date: `2026-04-19`
- Baseline commit message: `fix: align reinforce naming and cell scalar rendering`

Recommendations:

- Treat `VERSION` as the single source of truth for releases.
- Read the version at runtime for the main window title, About dialog, packaging metadata, and future CI/CD release steps.

## 3. Repository Structure

- `src/main.py`
  Qt application bootstrap.
- `src/components`
  Main window, mesh tree, PyVista viewer, logger, and data-management UI components.
- `src/algorithms`
  Algorithm plugin system, parameter widgets, thread wrappers, and slicing/FEA/support/collision/toolpath modules.
- `src/utils`
  Shared helpers such as lazy imports, mesh typing, point selection, tet IO, global paths, and version loading.
- `src/test`
  `unittest` test modules and targeted regression tests.
- `resources`
  Icons, QSS files, and settings resources.
- `data`
  Default mesh and project directories.
- `docs`
  Development docs, workflow docs, and templates.

## 4. Core Architecture

The project is a desktop algorithm workbench built on top of `PyQt5 + PyVista + Pydantic`. The core flow is:

1. The user imports a mesh.
2. `DataManager` calls mesh IO helpers and writes results into `MeshTreeModel`.
3. `MeshTreeView` renders the tree and `MeshPyvistaViewer` listens to model signals to update 3D actors.
4. The user opens an algorithm dialog from the `Algorithm` menu.
5. `AlgorithmWidget` builds the parameter UI from the algorithm definition and resolves input meshes, fields, execution mode, and threading behavior.
6. The algorithm returns a mesh, a mesh collection, or mutates the input mesh in place.
7. The result is written back into `MeshTreeModel`, which refreshes the tree and viewer.

Current strengths:

- `MeshTreeModel` is the shared source of truth for both tree and 3D view state.
- Algorithms can be added without changing `MainWindow`.
- Pydantic parameter models keep algorithm UIs compact and consistent.
- Worker-thread execution reduces UI blocking for long-running algorithms.

## 5. How Mesh Works in the Qt MVP Pattern

The project is best described as a Qt MVC + MVP hybrid:

- a Qt `QAbstractItemModel`-based Model layer
- a `QWidget/QTreeView/QtInteractor` View layer
- a Presenter/Coordinator layer centered on `MainWindow`, `DataManager`, `AlgorithmManager`, and `AlgorithmWidget`
- Qt `signal/slot` communication between those layers

### 5.1 Responsibility Mapping

#### Model

- `components/meshView/meshTreeModel.py`
  Owns the mesh tree structure, visibility, display mode, active scalar field, and insertion/removal notifications.
- `components/meshView/meshItem.py`
  Represents one mesh node and stores `pv_mesh`, actors, mesh type, display state, and field metadata.
- `utils/meshType.py`
  Defines mesh-type enums and algorithm input filtering rules.

#### View

- `components/meshView/meshTreeView.py`
  Displays the mesh tree and supports rename, delete, drag/drop, display-mode editing, and active-field selection.
- `components/meshView/meshPyvistaViewer.py`
  Builds and refreshes 3D actors, scalar rendering, vector glyph overlays, and geometry updates.
- `components/logger/loggerWidget.py`
  Displays GUI logs.
- `components/meshView/pointSelectionDialog.py`
  Handles interactive point selection and boundary-condition editing.

#### Presenter / Coordinator

- `components/mainWindow.py`
  Composes the model, views, docks, menus, and top-level actions.
- `components/dataManager/dataManager.py`
  Handles import/export logic and project-level coordination.
- `algorithms/algorithmManager.py`
  Scans algorithm directories, creates menu entries, and opens algorithm dialogs.
- `algorithms/algorithmWidget.py`
  Translates an algorithm definition into an executable UI workflow.

### 5.2 Mesh Execution Flow

- `DataManager.importMesh()` loads files through mesh IO helpers.
- `MeshTreeModel.add_mesh()` stores the result as a `MeshItem`.
- `MeshTreeView` reflects model updates automatically.
- `MeshPyvistaViewer` listens for model changes and rebuilds or updates the corresponding actors.
- Algorithm output is pushed back into the same model so the tree and viewer stay synchronized.

### 5.3 Field References and Viewer Rendering Rules

- `MeshItem` distinguishes point and cell fields through prefixed references:
  `p:<name>` for point fields and `c:<name>` for cell fields.
- For backward compatibility with older saved UI state and field names, the code still accepts
  `point_based:<name>` and `cell_based:<name>`.
- `MeshPyvistaViewer` resolves the field reference first, then decides whether the render source is point-data or cell-data.
- On newer PyVista versions, cell-based scalar rendering should use `preference="cell"` rather than the removed `use_cell_scalars=True` argument.
- Cell-based vector overlays are still generated from `cell_centers()` before glyphing so the arrow overlay remains point-driven.

## 6. `algorithms` Module Design

### 6.1 Registration and Discovery

The algorithm system is plugin-like and uses directory scanning plus base-class detection:

- `AlgorithmManager` recursively scans `src/algorithms`
- any Python file containing an `AlgorithmBase` subclass can be discovered
- the menu hierarchy mirrors the directory structure, such as `slicer`, `fea`, `supportGeneration`, and `toolpathGeneration`

### 6.2 Threading Strategy

Algorithms run in worker threads by default:

- `AlgorithmBase.executionMode()` returns `thread` by default
- `AlgorithmWidget._launch()` chooses the execution path from `executionMode()`
- in threaded mode, `AlgorithmThreadWrapper(QThread)` instantiates the algorithm and calls `run()`
- algorithms emit `progress_changed` for progress-bar updates
- the wrapper emits `finished(result)` back to `AlgorithmWidget`

Typical exceptions:

- interactive algorithms such as `DefineFEABoundaryConditions`
- in-place editing algorithms such as `PlaceOnZPlane`
- main-thread live-preview algorithms such as `MeshTransformation`

### 6.3 Decoupling from the Main Module

The algorithm platform is decoupled from the main module in four main ways:

- `MainWindow` depends on `AlgorithmManager`, not on concrete algorithm implementations
- algorithms expose behavior through a stable metadata and base-class surface
- parameter schemas flow through `Parameters`, runtime inputs flow through `kwargs`
- input filtering happens at the `AlgorithmWidget + MeshTreeModel + MeshItem` boundary

This keeps new algorithms independent from the top-level window wiring and allows categories to grow without editing the shell application.

### 6.4 Lazy Loading

Lazy loading is implemented in `utils/lazyImports.py` through:

- `_LazyMod`
  Lazy-loads a whole module.
- `_LazyAttr`
  Lazy-loads a specific attribute from a module.
- `require(globals(), ...)`
  Injects lazy proxies into the module namespace.

Current status:

- the lazy-load infrastructure already exists
- many algorithms are already using it
- `supportGeneration.py` now lazy-loads heavy dependencies such as `tetgen` and `scipy.spatial`
- the repository still needs continued cleanup to remove remaining heavy top-level imports

## 7. Git Workflow, Contributors, and Commit Rules

Recommended integration path:

- `feat/* -> dev -> main`

### 7.1 Branch Roles

- `main`
  Stable, release-oriented code only.
- `dev`
  Shared daily integration branch.
- `feat/*`
  Short-lived feature branches.
- `fix/*`
  Short-lived bugfix branches.
- `docs/*`
  Documentation branches.
- `test/*`
  Test-only branches when needed.

### 7.2 Contributor Identifier in Branch Names

Feature-like branches should include a contributor identifier so ownership stays visible during parallel development.

Recommended format:

- `feat/<contributor>/<topic>`
- `fix/<contributor>/<topic>`
- `docs/<contributor>/<topic>`
- `test/<contributor>/<topic>`
- `refactor/<contributor>/<topic>`

Contributor identifier rule:

- prefer Git username first
- if Git username is unavailable, use the local-part of the configured email
- keep it lowercase and stable across branches

Current repository example:

- contributor identifier: `ltaocg`
- branch example: `feat/ltaocg/version-about-dialog`

Note:

- `dev` and `main` are shared integration branches and do not need contributor identifiers in their names.

### 7.3 Recommended Daily Flow

1. Branch from `dev` using `feat/<contributor>/<topic>`.
2. Implement and test locally on the feature branch.
3. Merge into `dev`.
4. Validate integrated behavior on `dev`.
5. Merge `dev` into `main` when preparing a release.

### 7.4 Conventional Commits Requirement

The project should use the Conventional Commits style for all new commits.

Required format:

- `<type>(<scope>): <summary>`

Recommended commit types:

- `feat`
- `fix`
- `docs`
- `refactor`
- `test`
- `chore`
- `perf`
- `build`
- `ci`

Examples:

- `feat(slicer): add direction-mode validation`
- `fix(main-window): read version from VERSION file`
- `docs(branching): document feat-dev-main workflow`
- `test(support-generation): cover lazy import behavior`

## 8. Module Status and TODOs

### 8.1 App Bootstrap and Main Window

Completed:

- Qt startup flow works
- `Mesh Tree`, `Mesh Viewer`, and `Logger` docks are assembled
- automatic algorithm discovery is connected to the `Algorithm` menu
- `QSettings` stores and restores layout state
- the main window can read `VERSION` and show it in the title/About entry point

TODO:

- most File-menu actions are still not wired to real logic
- project dirty-state handling is missing
- About content can be expanded later with environment/build metadata

### 8.2 Mesh View and Model

Completed:

- hierarchical mesh/folder management
- rename, delete, and drag-drop to folder support
- visibility, display mode, and active-scalar switching
- scalar rendering and vector glyph overlays in the viewer
- automatic actor rebuild after geometry notifications

TODO:

- actor rebuild performance on larger datasets
- stronger tree-selection to 3D-highlighting integration
- persistence for folders and project trees

### 8.3 Data Management and File IO

Completed:

- mesh import/export
- dedicated `.tet` read/write support
- mesh-type inference from cell types or field data

TODO:

- `saveProjectAs()` and `openProjectInFolder()` are not implemented
- project save/load is not closed-loop yet
- `Recent Files` and `Recent Projects` are not implemented

### 8.4 Logging

Completed:

- stdout/stderr redirection to both console and GUI logger
- thread-safe GUI logging through Qt signals
- colored log output by level

TODO:

- file logging
- structured log metadata
- clearer logger layering and naming conventions

### 8.5 Algorithm Platform Core

Completed:

- unified algorithm base interface
- automatic discovery and menu generation
- Pydantic-based parameter UI generation
- threaded execution plus main-thread execution support
- live-preview foundation for in-place mesh edits

TODO:

- stricter result contracts
- cancellation, timeout handling, and error categorization
- cleaner separation inside `AlgorithmWidget`

### 8.6 `slicer`

Completed:

- `Slicer`
- `HeatMethodSlicer`
- `3AxisReinforceSlicer` with direction modes, nozzle constraints, smoothing, validation, and strong tests

TODO:

- `S3Slicer.py` is still empty
- `HeatMethodSlicer` needs more tests
- slicer output naming and metadata still need standardization

### 8.7 `fea`

Completed:

- interactive boundary-condition assignment
- boundary-condition masks written back to meshes
- simplified principal-stress solving
- targeted unit tests

TODO:

- formalize semantics, units, and solver assumptions
- add more material and load cases

### 8.8 `supportGeneration`

Completed:

- support-domain generation, alpha-shape, skeleton-building, and vector-field extrapolation logic
- dedicated support skeleton mesh type
- reduced top-level heavy imports through lazy loading

TODO:

- consolidate the prototype into a more stable module
- add unit tests
- clarify the stable input/output contract

### 8.9 `toolpathGeneration`

Completed:

- `ContourToolpathGerneration` implements the core contour-based toolpath flow

TODO:

- `zigzagToolpathGeneration.py` is empty
- multi-layer result organization is incomplete
- toolpath formats and tests still need work

### 8.10 `collisionDetect`

Completed:

- `python-fcl`-based collision-detection prototype
- per-layer nozzle alignment and collision collection logic in `CollectionDetectLayers`

TODO:

- unfinished `CollectionDetectMesh.run()`
- standardized inputs/outputs
- tests

### 8.11 Utilities and Test Module

Completed:

- utility algorithms for tetrahedral generation, gradients, transformations, glyphs, and measurements
- shared lazy-loading and mesh typing utilities
- test coverage for `3AxisReinforceSlicer`, `AlgorithmWidget`, `DataManager`, `MeshPyvistaViewer`, and `PointSelectionDialog`
- minimal regression tests for `VERSION` loading and `supportGeneration` lazy import

TODO:

- unify helper style and inline help text
- add CI
- expand coverage for `supportGeneration`, `toolpathGeneration`, and `collisionDetect`

## 9. Templates

Two templates are provided for future algorithm work:

- `docs/templates/algorithm_template.py`
- `docs/templates/test_algorithm_template.py`

Recommended workflow:

1. Copy the algorithm template into the correct algorithm category.
2. Rename the class, parameter model, help text, and input types.
3. Copy the test template into `src/test`.
4. Write the smallest failing test first, then implement the algorithm.

## 10. Summary

The repository already has the shape of a strong extensible desktop algorithm platform. The most mature areas today are:

- the Qt main UI and mesh data model
- the algorithm plugin framework
- `3AxisReinforceSlicer`
- interactive FEA boundary-condition editing plus simplified principal-stress solving
- targeted GUI and algorithm tests

The best next investment is still to stabilize the foundation:

- version propagation
- Git workflow discipline
- project save/load
- algorithm contracts
- placeholder modules
- testing and CI
