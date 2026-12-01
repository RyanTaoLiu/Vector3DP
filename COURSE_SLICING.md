# Slicing workflows

Follow the [course guide](course_reporting/web/instructions.html) for the exercises,
and use the [supplied files](course_reporting/web/supplied-files/index.html) for inputs and saved comparisons.

Restart the interface after updating. Open Help > Course Instructions for the
local illustrated hands-on guide and File > Export Course Result for reporting.

## Planar field in the introductory exercise

Generate a coordinate scalar field with Axis Z, then use **Extract model layers
from scalar field** with nominal spacing 0.2 mm. Select the resulting layer
collection for toolpaths. This demonstrates the same field-to-layer route used
by optimized fields.

## Fertility: field and coarse layer preview

**Collision loss enabled/disabled** means that training objective was on/off.
It does not state whether actual collisions were found. The independent
post-training check is off in this course preview.

Use the supplied Z-up Fertility volume and apply Support-friendly before the
course overrides. Keep **Optimize collisions on** and **Check nominal tool
collisions after training off**. Under **Layer output**, enable **Generate layers**
and set **Approximate layer spacing (mm) = 1.0**. This coarser course preview
uses fewer layers than the 0.2 mm default. The spacing is approximate; inspect
the saved spacing report and individual layers with distinct layer colours.
Keep Interior sample spacing and Base band at 2.5 mm, and Up axis Z.

Record a new run as **Not checked** for post-training nominal collisions.
Supplied reference reports belong to their saved runs; these settings do not
retrain or recheck them. Stop at the field/layer preview, before supports,
toolpaths or export. Follow the illustrated course guide for the full checklist.

For the downloads, follow one route: extract the planar, collision loss enabled and
collision loss disabled **VTU ZIPs**, then use **File > Import Mesh** to keep them in the
same workspace. The planar mesh is the training input; the other two are saved
reference results. Save your own project to keep this workspace. Supplied
portable projects are optional complete workspaces, listed separately in the
[course file instructions](course_reporting/README.md#fertility-use-mesh-files-in-one-workspace).

## Direct planar slicing (alternative)

Choose **Algorithm > Slicing > Layer extraction > Model > Extract planar layers
(exact spacing)** on the closed model surface or tetrahedral mesh. Select Z,
layer spacing and the first offset above the model minimum. Holes and separate
islands are retained. Planes advance by the requested physical spacing.

## emnbossed_Shape: interpolate its own top and bottom

An [OBJ copy](course_reporting/web/lesson-assets/emnbossed_Shape_z_up.obj.zip)
is also available. It has the same points, faces and Z-up pose as the VTP.
Choose one format, extract its ZIP and import the mesh once.

1. Download the [embossed-shape mesh](course_reporting/web/lesson-assets/emnbossed_Shape_z_up.vtp.zip),
   extract the VTP and import it. The current application source also includes
   `MultiAxisPrinting-dev/data/mesh/emnbossed_Shape_z_up.vtp`. It is already Z-up
   and bed-aligned; retain the supplied pose. Older installed snapshots can use
   the separate download without reinstalling.
2. Select **Algorithm > Slicing > Layer extraction > Model > Interpolate
   top/bottom surfaces (no TetGen)**. Always use the model's own surfaces.
   No guide files, tetrahedral mesh, scalar-field generation or training is needed.
3. Select **Build direction Z**, **Maximum layer gap 0.2 mm** and **First offset
   at thickest point 0.2 mm**. Use 0.4 mm gap for a quick geometry preview.
4. Keep **Remesh layers** and **Adaptive surface tessellation** on; start with
   **Geometry deviation 0.005 mm**. Apply. Inspect several individual layers.
5. Generate the planar comparison on the same source and pose using the same gap.

The direct construction overlays the top and bottom projected triangulations,
then interpolates their heights at corresponding XY positions:
`z(t) = (1-t) * bottom(x,y) + t * top(x,y)`. The projected footprint and holes
are retained. This route requires single-valued height surfaces in the build
direction. Maximum layer gap bounds vertical separation; thinner regions have
smaller gaps and first offsets. It is not a constant normal-thickness promise.

## Surface tessellation and toolpath waypoints

Adaptive tessellation keeps larger facets on flat areas and preserves curved
features within the sampled deviation budget. A simplification that exceeds the
budget retains the source detail. For uniform remeshing, turn Adaptive surface
tessellation off and start with **Uniform edge size 0.25 mm**. Small uniform
triangles can make the result much larger. No remeshing can restore missing
source features.

Select the curved layer collection and choose **Slicing > Toolpath planning >
Generate model toolpaths**. **Automatic (from layer job)** selects **Projected**
and **Fixed-axis** for these Z-up layers. The saved matching model snapshot is
used automatically; keep its link when moving the project. Use **Nominal height source → Automatic (from layers)** to read the saved
physical layer target. If the layers lack metadata, choose Manual and enter
the maximum gap used for extraction: **0.2 mm** normally, or **0.4 mm** for
the fast preview. This nominal value is separate from each computed local height.

Start with **0.5 mm path spacing**, **0.25 mm initial waypoint spacing**, and
**Reduce redundant waypoints** enabled. Under Advanced:

- **Maximum straight waypoint span:** 1.5 mm.
- **Waypoint chord error:** 0.005 mm.
- **Waypoint normal tolerance:** 2 degrees.

Reduction selects existing points, retains endpoints, seams, sharp turns,
width/tag changes and travel breaks, and limits 3D chord and normal error.
Curves, including changing Z, retain more points. Nearly straight paths use
fewer. Heights are computed after point selection. Inspect the linked run's
point-reduction input/output counts and stored height diagnostics.

Layer gap controls separation between surfaces, path spacing controls deposited
lines, and waypoint spacing controls positions along those lines. These are
separate settings. Machine export requires the usual height and motion checks.

## Local course report

Save the project and choose **File > Export Course Result**. Select the
**emnbossed_Shape interpolation** case, generated layers and toolpaths. Leave
Field empty: this route has no volume field. Mark the stages you generated.
Open the generated local HTML report, or load `result.course.json` on the course
page. There is no upload requirement. Preserve the project and its assets together.

## Projected model + support course defaults

New **Generate Curved Support Layers** dialogs use **Support trimming tolerance
(mm) = 0.025**. Small residual cut triangles are retained with a warning only
when an original inside vertex certifies that the entire triangle lies within
that physical distance of valid support. This uses a Euclidean distance bound;
the combined support-field residual is not assumed to be an exact distance.
For a requested 0.4 mm equal gap, the conservative accepted minimum is 0.375 mm.
The requested gap and layer schedule stay unchanged. Larger or unverified errors
continue through refinement and the existing strict failure/recovery path.
Set the tolerance to **0** for strict trimming. Existing saved backend jobs and
CLI defaults without the new setting remain strict.

Accepted face counts and maximum physical distance bounds remain visible in
warnings, layer metadata/VTP fields, `trim_approximation_report.json`, and the
shared export metadata. The raw geometry field is retained for diagnostics;
accepted triangles are not deleted or described as exactly inside the solid.
This policy does not replace backing, height or collision checks.

New projected jobs use **Support height outliers > Clamp and warn**. Measured
support-normal gaps above **Verified support normal height limit** (0.5 mm by
default) retain their actual diagnostic values, while their extrusion heights
are capped at that limit. Warnings remain in the log, mesh metadata and course
report. This does not fill the physical gap or certify bridge performance.
Choose **Require layer refinement** to restore the strict height export guard.
Old processed jobs need fresh heights to acquire the explicit warning policy;
old outlier reports are not silently relabelled as accepted.

The chronological support-start backing check always runs. **Repair small support
holes (Projected)** is on for new projected model + support jobs. Its default
**Mesh interpolation** triangulates each qualified small hole using its own
boundary vertices and heights. It requires the original closed model for new
material clearance checks, but no scalar field. Large holes, model-near holes
and protected hole lifetimes remain open; the source mesh stays unchanged.
**Saved field (advanced)** instead reconstructs heights from the saved support
field and requires field/mesh agreement. Neither method resolves genuinely
overlapping source facets. Experimental layer-normal paths do not use this repair.

**Correct layers onto saved scalar field** is an advanced option, off in new
support-layer dialogs. Off retains the extracted, clearance-trimmed mesh and
records scalar approximation error; it does not claim exact field alignment.
Turn it on for scalar projection/refinement, particularly when using the advanced
field-based repair. Mesh interpolation does not require it. Existing CLI layer
jobs without this flag retain strict scalar correction; existing explicit saved
selections remain effective. Old toolpath configs without a repair method retain
the saved-field method. Geometric overlap, clearance, height and backing checks
remain active.

Other repairs are off by default: **Repair support starts at existing anchors**
reorders existing strands; **Repair backing by inserting shared layers**
re-extracts affected shared levels and replans. Infill can provide anchors for
repair. Backing and height findings warn and continue; missing usable numeric
heights receive nominal fallback. No height-report qualification is required.
Experimental layer-normal paths retain their inspection-only guards.
Explicit saved repair selections remain effective.

Tree recovery remains enabled, including its bounded recovery search. For new
layer dialogs, **Skip unrooted contacts and continue** is on by default: slice the
rooted forest and omit failed components, with the omitted contact IDs/counts and
unfinished segments reported as unsupported. Turn it off to require every contact
to be rooted. Explicit saved settings remain effective. Prefer the best validated
recovery settings for the case before skipping; the successful T presets are
case-specific, including their cone angles, and are not universal routing defaults.
Keep the protected contact stages unless a particular experiment explicitly
changes them. Clearance, scalar-error diagnostics, height and backing checks remain active.

**Model sparse infill density** is a fraction: the historical default 0.25 means
25%, not 0.25 mm. It applies only to the **sparse** model pattern outside the
solid base/top bands. **Hybrid**, **raster** and **contours** ignore it, and the
dialog disables it for those patterns. Regular support density (15%) and contact
support density are independent settings.

## Early rejection during support layer extraction

Support refinement also reuses exact interior-triangle proofs within each
adaptive-refinement call. The cache holds at most 131,072 ordered triangle keys
(about 24 MiB estimated retained storage), then stops inserting. It uses the
original coordinates and is discarded before another geometry/layer call.
The outline tolerance, trimming allowance and conformity rules still apply.

Saved-field layer summaries now separate setup, extraction-pool wall time and
component export/report time. Per-layer metadata includes CPU and elapsed time,
so unusually slow runs can be investigated without treating all GUI action time
as refinement. Worker-time sums are distinct from stage wall time.

Height validation now chooses its default reference-cache byte budget from
available memory and the requested height worker count: at most one quarter of
currently available RAM across workers, capped at 4 GiB per worker. If memory
detection is unavailable, it retains the 256 MiB fallback. Explicit saved byte
and entry limits take precedence. These budgets estimate retained mesh/BVH
storage, not total process memory. Resolved limits and their policy are recorded
in height metadata; no new package dependency is required.
On Linux, readable cgroup memory limits also cap the available-memory estimate.
A known low/zero reading reduces cache retention; only an unavailable reading
uses the fixed fallback. Worker-count recommendations should be calibrated on
the computer that will run the job; the benchmark's eight workers are not a
universal application default.

Projected overlap validation keeps its bounded spatial queries, then combines
their returned triangle pairs for numerical checks. The same pairs are checked
in the same order, including shared contacts and genuine overlapping sheets.
This reduces repeated small-array work on dense support layers. It does not
disable projection validation or replace it with a sampling test.

Initial support-layer refinement rejects a triangle early only when an exact
model-distance bound proves its entire interior is inside the forbidden model
clearance. For triangle centroid c and maximum vertex distance R, the test is
`d(c) + R + 0.0001 mm < gap`. It uses exact signed model distance in bounded
batches, independently of the combined support field and its outside sentinels.

This shortcut runs automatically for hard support geometry with a closed model
and equal side/contact gaps. Open models, unequal gaps, smooth geometry, and
roof-based extraction retain the existing refinement. Uncertain triangles also
retain the existing refinement and clipping. The initial outline tolerance,
post-trim physical tolerance, layer schedule, and later nonlinear/detail repair
policies are unchanged. Both individual and batched layer extraction use it.

Layer timing metadata under `adaptive_extraction.early_clearance_rejection`
records eligibility, tested/rejected triangle counts and query time. These
counts include all initial refinement passes. Reduced candidate counts do not
guarantee a fixed wall-time reduction under competing machine load. Backing,
height and collision checks remain separate requirements.

## Shared three-axis and five-axis optimization controls

The two neural-field dialogs use the same section order: Loss functions,
Optimization, Stress selection, Geometry constraints, Initialization, Tool
reference, Collision checks and SDF, Layer output, and Advanced. Shared loss
switches and labels match. Base band is visible in both forms. Advanced remains
collapsed initially; search expands matching sections and restores their state
when cleared. Managed tool filenames and legacy workflow selectors stay hidden
during searches. Tool geometry is edited through the existing shared editor.

Inapplicable controls are disabled while their configured values are retained:
for example saved initializers disable new-network settings, and disabling
collision training disables training/SDF settings while the independent nominal
check remains selectable. Disabled does not erase a saved setting. Preset and
project restoration retain their existing numerical behavior.

Backend-specific objectives are retained. Three-axis spacing ratios/surface
preservation differ from five-axis gradient variation/late orientation. The
three-axis main optimizer currently has no top-stress-percent control and uses
fixed FPS; its network width remains 128. Five-axis retains its existing stress
selection, width and sampling controls. No unsupported counterpart is invented.
No loss formula, recipe, numerical default, serialized key or sampling method
was changed by this presentation work.

Angle labels explicitly preserve existing units/conventions: three-axis shows
Support overhang allowance; five-axis shows Support normal angle. A 45-degree
allowance corresponds to a 135-degree normal angle. Existing values are not
converted, and raw weights across the two backends are not interchangeable.

Five-axis tool geometry is measured from the nozzle tip in a local +Z/H frame.
H follows the positive normalized field gradient at each root. The current
editor supports the axisymmetric cone/cylinder enclosure, so axial yaw does not
change its collision volume. Build axis describes initialization/base selection,
not a fixed tool direction. The selected training and nominal profiles are
snapshotted into the field job. Support generation with From model reads that
job's nominal tool; portable projects preserve and rebind the job reference.
The bundled ABB enclosure remains an approximate geometry preset.


Three-axis course fields now prepare their slicing mesh automatically. Numerical inversions caused by thin tetrahedra are detected before model layers or support optimization; the unchanged trained network is resampled on quality tetrahedra, while the original FEA geometry and stress arrays remain available for reporting. The updated supplied A-bracket starter bundles include the sampling checkpoint and a checked slicing copy. Participants do not perform a separate mesh repair. A genuine reversal in the neural field is reported rather than flattened or accepted.

The preferred route is quality meshing before FEA/training. The default mesher allows boundary facet subdivision (Preserve surface facets off). Simple Principal Stress Field reuses a good tetrahedral input and regenerates an input containing severely thin elements before the solve, mapping the saved boundary masks to the new nodes. Inspect the reported fixed/load counts. The neural slicing-mesh check remains a fallback, not a replacement for good initial elements.
