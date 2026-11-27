# Current teaching sequence

Open the [participant course guide](web/instructions.html) for the current exercise order.

# Course instructions and results

Restart the interface. Use **File → Export Course Result…** after saving
the project. Choose the exercise and the actual
field/layer/toolpath scene items. Each stage has its own contribution setting.
Automatic detection recognizes numerical copies of supplied fields/layers;
an explicit declaration of training remains a declaration even when the result
matches a supplied field. Numerical equality is not proof of who ran training.

No participant ID, account, online upload or submission is required. Compare
your attempts locally with the supplied references and keep an observation.

The action saves a separate linked working copy in the chosen
results folder, preserving the opened starter project. It generates a local HTML report,
and writes a uniquely named `.course-result.zip` for local backup. The ZIP contains report JSON,
an offline comparison page and a project snapshot of the selected geometry.
Checkpoints and full training jobs remain in the original project. Keep that
project and its `_files` folder together; use Export Portable Project for a
complete transfer of its linked dependencies.

Toolpath reports display recorded support-height, unresolved/invalid height,
unverified support and backing counters separately from field collisions.
Missing diagnostics appear as **Not recorded**, rather than zero. Report
snapshots are inspection-only because they omit the linked validation jobs;
continue computation and machine export from the original full project.

The following describes the existing fine-spacing reference, not the optional fresh 0.6 mm preview. The half-A 8 mm complete-practical starter remembers the tested training,
support-field, short contact-growth, shared-layer and toolpath settings. It
includes matching initializer/SDF checkpoints, the tool profile, the exact
shared schedule and checked bed reinforcement input. Import it through
**File > Import Portable Project** into a new working folder. Solve FEA on
the model-only item; the supplied trained field is an optional fast-forward.
Lift the trained printer-frame field by 7.5 mm once before making supports.
Keep automatic support-height refinement off. Under **Advanced**, leave
**Check unsupported support runs (warning only)** off in the planner and
export dialogs for the course. If enabled, findings warn and continue.
Disabled checks are recorded as not evaluated.

The half-A recipe and complete-practical starter use regular support infill
ON at 0.15 (15%), contact infill at 0.35 (35%), and automatic support-start
repair off. Keep the supplied layer schedule and bed post. Import the
updated starter or apply the displayed course settings in an existing project.

The A-bracket lesson links the regenerated course A1 3MF for comparison. The
older historical archive remains a separate file. Saved-field downloads are in the comparison section. Historical full-scale
reference starters remain separate from the half-model results.
These field-comparison studies remain separate from the half-A complete practical.

Before distributing these local materials, run `python -m course_reporting.preflight`
from the application folder using its configured Python. This checks the offline
pages, screenshots, half-A starter, lesson controls, reference labels, portable
starter hashes and the regenerated program's recorded checks and archive
checksums. It does not retrain or certify a physical print. Local field metrics
remain visible on result cards when common-source comparison is unavailable.

The local course page loads **result.course.json**, found beside the report.
Load several files to compare attempts; each new run has its own case/run label.
Loading the same result twice does not duplicate it. Use **Save comparison** to
save the loaded metrics as `comparison.course.json` and reopen them later.
Files are read in the browser; loading a file does not upload or share it.

## Command line

Use the Python environment already configured for the interface. The standalone
reporting toolkit needs NumPy and PyVista; the numerical environment has both.
The CLI does not need Qt and performs no training.

```text
python course_report.py export "my_project.mapproject" --case T_3axis_8mm_Z_init --output course_results
```

If several eligible scene items exist, specify their exact names:

```text
python course_report.py export "my_project.mapproject" --case A_3axis_8mm --field "My trained field" --layers "My layers" --toolpaths none --field-origin participant --layers-origin participant --output course_results
```

Origins: `auto`, `participant`, `provided`, `refined`, `unknown`. Optional stages
can be omitted with `--layers none` or `--toolpaths none`. Add `--notes "..."`
to keep an observation with the result. Filenames are generated automatically;
the case and a unique run identifier distinguish each attempt.

To compare a folder of your own saved ZIP backups and/or result JSON files:

```text
python course_report.py collect course_results --output local_comparison
```

Open `local_comparison/index.html`. Copies of the same result are deduplicated;
different local attempts remain available, including repeats of the same case.
Supplied-field exercises are distinguished from generated/refined results.
Older participant-tagged reports remain readable with their original grouping.
Invalid files are listed in the comparison's `errors`. No upload is performed.

## Evaluation scope

Stress alignment and T regional arm mismatch are recomputed from the selected
tetrahedral scalar arrays using the fixed source meshes and source coordinate
frame. Fertility uses the same area-based 132-degree convention and excluded
2 mm base band as the supplied references. A/T/Fertility comparisons require
the same starter cell/point identities under a rigid pose. Geometry changes
are rejected instead of silently comparing different FEA data.

Layer counts and toolpath points/edge lengths are recomputed from saved geometry.
Stored normal heights and linked-run reduction diagnostics are labeled as such.
Travel breaks remain excluded from extrusion length. Missing stages and
unavailable measurements are not converted to zero.

A supplied nominal collision check can be reused only for an identical field
and the corresponding reference case/tool profile. It is clearly labeled as
a reused check. This first version does not launch a new nominal collision
check for an arbitrary participant field: those results say **Not evaluated**.
The T three-axis +Z reference's 14 residual origins remain visible. The T
five-axis references have no recorded collision checks.

The 8 mm and 4.5 mm tools differ in footprint as well as clearance. Alignment
describes stress tangency to layer planes, not mechanical strength or in-layer
hatch alignment. No continuous collision or machine-motion certificate is
produced. The emnbossed_Shape exercise uses its own model surfaces directly;
no volume field is needed. Select its generated layers and toolpaths and leave
Field empty when exporting a report. See COURSE_SLICING.md for the current route.


## Compare saved field VTUs

Open **Help > Course Instructions**, then click **Compare saved fields** in the course HTML. **Tools > Compare saved scalar fields…** is an alternative shortcut. Keep the interface open while using this local page. It accepts the common solved FEA volume and 1–12 field VTUs (up to 64 MiB each). Drag files onto the file selectors or browse. Processing uses an authenticated loopback service on this computer; no files are uploaded to an external site or written to temporary folders. Closing the application stops the service.

Export the common solved volume as `A_half_FEA.vtu`, and the original optimized field volumes as `A_half_5axis.vtu`, `A_half_3axis_tool4p5.vtu` and `A_half_3axis_tool8.vtu`, using File > Export Mesh As. Preserve the internal cell stress direction/signed-stress arrays and point `slicer_value`. Save Project or Export Portable Project separately to retain linked checkpoints. A raw VTU alone does not retain the full neural job.

The page selects tensile, compressive or all stress cells once from the source, with an optional highest-magnitude percentage (ties included). Every accepted field uses exactly those cells. It computes equal-cell mean and P95 stress-to-layer-plane angle, an angle histogram and a planar baseline in the selected source axis. Labels are editable and the comparison JSON can be downloaded. Different topology, scaling, distorted geometry and undefined selected gradients are rejected explicitly. Rigid rotations/translations are mapped back to the source frame. No nearest-point stress projection or interpolation is performed.

Use original model-correspondent field volumes, not repaired/remeshed slicing meshes. These metrics use piecewise-linear gradients of saved tetrahedral scalars, not neural derivatives. They describe stress tangency, not measured strength. This page does not run collision/support validation; use the separate job reports.

Standalone alternative, using the application’s configured Python: `python course_compare_fields.py`. Keep that terminal open; Ctrl+C stops the local service. This tool is independent of the course-result JSON comparison bench.


The guide now has one working sequence, with no Compute/Provided route selector. Saved fields are linked directly under Saved fields for comparison in the comparison bench and VTU comparison page. Begin from the model-only download; use supplied results as optional shortcuts later. The three saved half-A VTUs and their common FEA volume use the same supplied historical loading. The optional complete half-8 project is linked only as a downstream continuation shortcut.

Saved VTU download buttons now provide `.vtu.zip` archives so browsers save the file instead of displaying VTK XML. Extract the VTU before importing it or selecting it in the field comparator. Local-served mesh/archive responses also explicitly request a download.


## Supplied course files

The start of the course notes links to [the classified supplied-files folder](web/supplied-files/index.html). It offers per-exercise files and one ZIP with real exercise subfolders. Models, common FEA data, optimized fields, continuation projects and reference programs are labelled separately. Rebuild the index/archive with `python -m course_reporting.build_supplied_files` when supplied assets change; previous generated archives are preserved.

## Supplied files and saved-field comparison

Open the [classified file catalogue](web/supplied-files/index.html) for model-only
inputs, common FEA, saved fields, continuation projects and reference previews.
Its all-files ZIP is a versioned release download; individual input/result files
remain available beside the course page. Extract VTU ZIPs before importing the VTU.

The current source adds **Tools → Compare saved scalar fields…**. Select the common
FEA VTU and saved scalar-field VTUs, then choose tensile/compressive/all and top
percentage. It uses identical source cells, supports rigid pose changes, rejects
mesh/scale mismatches and reports mean/P95/histograms without projecting stresses.
This does not run collision/support checks or measure mechanical strength.

The standalone `python course_compare_fields.py` starts the same loopback service;
use the configured interface Python, keep its terminal open and press Ctrl+C to
stop. The interface closes its own service on exit. This raw-VTU comparison is
different from loading saved `result.course.json` files into the result bench.

These are source and course-material updates. Existing installer artifacts retain
their recorded versions; the new menu/service requires the matching updated source.
The supplied Fertility fields retain their recorded Y-up pose. Preserve that pose
when comparing them; this catalogue does not claim a new Z-up conversion.
