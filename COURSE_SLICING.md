# Course slicing: planar and two-guide interpolation

Restart the preset interface after updating. The new actions use the existing
project, field display and layer/toolpath inspection workflows.

## Planar baseline

For layers directly from a closed surface or tetrahedral model, choose
**Algorithm → Slicing → Layer extraction → Model → Extract planar layers (exact spacing)**.

Choose Z, X, Y or a custom plane normal, layer spacing, and the first plane's
offset above the minimum model projection. The first-plane offset is relative
to the model, not a printer platform. The planes advance by the requested
physical spacing; the maximum tangential face is excluded. Holes and separate
material islands remain in the filled sections. No input smoothing or remeshing
runs. Open/non-manifold input is rejected. Z-normal output carries fixed-axis
provenance; other normals require a compatible explicit downstream frame.

To display a planar scalar field before extracting layers, use the existing
**Slicing → Field generation → Model → Analytic → Generate coordinate / planar scalar field**.
The general scalar-field extractor estimates layer spacing; use the new planar
action when exact plane locations are required.

## Interpolation between bottom and top guides

1. Import the model and two separate guide surfaces in common coordinates.
   The guides may be open surfaces. Extend them across the intended slicing
   region to avoid distance-to-guide-edge artifacts. Intersecting, touching or
   near-coincident guides are rejected.
2. Generate a tetrahedral volume of the model with **Pre-processing → Volume
   meshing → Generate tetrahedral mesh (TetGen)** if needed. Retain the original
   surface/guide meshes. Refine the source surface and volume sufficiently to
   resolve the smallest features you intend to show.
3. Choose **Slicing → Field generation → Model → Analytic → Generate
   interpolated scalar field (two guides)**. Select the volume, bottom guide
   and top guide. The default output scalar is `slicer_value`.
4. Display the scalar field. At each volume vertex, the method evaluates
   `distance(bottom) / (distance(bottom) + distance(top))`, using unsigned
   Euclidean distances to the guide triangles. Bottom is 0, top is 1. The
   tetrahedral mesh represents the resulting field by piecewise-linear
   interpolation. This is a geometric construction without neural training.
5. Select **Slicing → Layer extraction → Model → Extract interpolation-field
   layers** and select the generated volume and scalar. The layer-spacing
   control uses the existing extractor's estimate. Equal scalar increments do
   not imply uniform physical layer height; inspect the actual layers/heights.
   Layers use scalar-interval centres strictly inside the guide range; the
   extremal guide levels are excluded to avoid degenerate boundary contours.
   Exactly zero-area contour faces and exactly coincident points are cleaned;
   there is no positive vertex-merge tolerance or small-feature cutoff.

## Feature-preserving remeshing

The interpolation extractor defaults to a **0.25 mm target layer edge length**
and **0.005 mm maximum remesh deviation**. Both are editable. Advanced controls
include iterations (10), crease angle (30 degrees), and the remeshing method.
These values assume model coordinates in millimetres; they are starting values,
not a claim of validation on Yuhu8.

The guarded remesher skips the legacy marching-cube decimation stage, limits
local operations, and independently checks the final surface and boundary
displacement in both directions. Connected components, boundary-loop counts,
Euler characteristic and nearest-source normal orientation must be retained.
If ordinary remeshing fails these checks, it tries edge refinement of the
original triangles without collapsing, smoothing, swaps or reprojection, and
records the fallback. A failed refinement also stops the run. The tolerance is
never silently increased.

Each remeshed layer records its target, tolerance and JSON audit. Checks use
vertices/triangle centroids and boundary vertices/edge midpoints: this is a
sampled audit, not a continuous Hausdorff-distance bound.

A smaller layer edge size improves tessellation but cannot recover features
already missing from the model, guide surfaces or tetrahedral field. For very
small features, refine those inputs first. TetGen's maximum volume is not an
edge-length guarantee; preserving boundary facets can restrict refinement.

The interpolation construction does not optimize or certify support, stress
alignment, collision clearance, scalar monotonicity, or machine motion. Keep
the two guide meshes with the starting course project so the field is
reproducible. The existing general extractor retains its legacy defaults.

## Toolpaths and adaptive waypoint sampling

After extracting and remeshing the interpolation layers, select their layer
collection and choose **Slicing → Toolpath planning → Generate model toolpaths**.
**Automatic** recognizes guide-interpolation layers and selects **Surface-field
(experimental)** with **Layer-normal** heights. Explicit saved planner choices
remain in effect; select Surface-field explicitly when reopening an older setup
that selected Projected.

The extraction step already remeshes the layers. Leave **Remesh before
Surface-field planning** off to use those audited meshes directly. Choose the
bead width/spacing, contour count and infill pattern as usual, and keep
**Reduce redundant waypoints** enabled. Under **Advanced**, the defaults are:

- **Surface waypoint chord error:** 0.005 mm relative to the original path on
  the remeshed layer.
- **Surface waypoint normal tolerance:** 2 degrees of interpolation error at
  removed waypoints.
- **Surface maximum waypoint spacing:** 1 mm, shortened where details require.

Fine mesh triangles support the geometric field solvers. They do not need to
produce one machine waypoint per triangle crossing. Adaptive reduction keeps
more points at curves and normal changes, and fewer along smooth regions. It
selects existing positions/normals and preserves strand endpoints, closed-loop
seams, sharp turns, bead widths and explicit travel breaks. It also bounds arc
length loss per replacement to 0.5%. Normal heights are calculated afterwards.

These controls change points along each path. **Toolpath spacing / width** and
**infill density** control the spacing between deposited paths. Dense infill
therefore remains dense. Remesh and waypoint tolerances are separate budgets;
neither recovers detail absent from the original geometry or volume field.

Each component's `waypoint_sampling` diagnostics record before/after counts and
per-strand bounds in `batch_paths.meta.json`. Disabling waypoint reduction keeps
the initial sampled triangle-crossing paths. Legacy raw pipeline configurations
without `surface_field.waypoint_sampling` retain their old collinear reduction.

A complete synthetic curved-guide example, including remeshed layers, paths,
heights and a reopenable project, is in
`verification/interpolation_paths_20261117`. It is a workflow check; Yuhu8 still
needs its actual guide surfaces and model-specific inspection. Experimental
normal-mode toolpaths remain for inspection, with existing machine-export guards.

## Projected model + support course defaults

New projected jobs use **Support height outliers → Clamp and warn**. Measured
support-normal gaps above **Verified support normal height limit** (0.5 mm by
default) retain their actual diagnostic values, while their extrusion heights
are capped at that limit. Warnings remain in the log, mesh metadata and course
report. This does not fill the physical gap or certify bridge performance.
Choose **Require layer refinement** to restore the strict height export guard.
Old processed jobs need fresh heights to acquire the explicit warning policy;
old outlier reports are not silently relabelled as accepted.

The chronological support-start backing check always runs. Repairs are separate
options, off by default: **Repair support starts at existing anchors** reorders
existing strands; **Repair small floating support holes** changes qualified
slice holes using the saved field; **Repair backing by inserting shared layers**
re-extracts affected shared levels and replans. Infill can provide anchors for
repair, but failed backing and invalid/unverified heights still block machine
export. Experimental layer-normal paths retain their inspection-only guards.
Explicit saved repair selections remain effective.

Tree recovery remains enabled, including its bounded recovery search. Layer
generation still requires an explicit **Skip unrooted contacts and continue**
choice to omit failed components; omitted contacts remain reported as unsupported.

**Model sparse infill density** is a fraction: the historical default 0.25 means
25%, not 0.25 mm. It applies only to the **sparse** model pattern outside the
solid base/top bands. **Hybrid**, **raster** and **contours** ignore it, and the
dialog disables it for those patterns. Regular support density (15%) and contact
support density are independent settings.
