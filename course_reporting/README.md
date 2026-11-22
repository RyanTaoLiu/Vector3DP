# Course instructions and results

Restart the interface. Use **File → Export Course Result…** after saving
the project. Choose a participant ID, the assigned exercise and the actual
field/layer/toolpath scene items. Each stage has its own contribution setting.
Automatic detection recognizes numerical copies of supplied fields/layers;
an explicit declaration of training remains a declaration even when the result
matches a supplied field. Numerical equality is not proof of who ran training.

The action saves a participant-specific linked working copy in the chosen
results folder, preserving the opened starter project. It generates a local HTML report,
and writes a uniquely named `.course-result.zip`. The ZIP contains report JSON,
an offline comparison page and a project snapshot of the selected geometry.
Checkpoints and full training jobs remain in the original project. Keep that
project and its `_files` folder together; use Export Portable Project for a
complete transfer of its linked dependencies.

Toolpath reports display recorded support-height, unresolved/invalid height,
unverified support and backing counters separately from field collisions.
Missing diagnostics appear as **Not recorded**, rather than zero. Report
snapshots are inspection-only because they omit the linked validation jobs;
continue computation and machine export from the original full project.

The half-A 8 mm complete-practical starter remembers the tested training,
support-field, short contact-growth, shared-layer and toolpath settings. It
includes matching initializer/SDF checkpoints, the tool profile, the exact
shared schedule and checked bed reinforcement input. Import it through
**File > Import Portable Project** into a new working folder. Solve FEA on
the model-only item; the supplied trained field is an optional fast-forward.
Lift the trained printer-frame field by 7.5 mm once before making supports.
Keep automatic support-height refinement off and height/backing checks active.

New jobs and the complete-practical starter use regular support infill ON at
density 0.15 (15%). Contact density is separate. The half-A recipe, starter and
prepared 3MF were checked at this setting with zero recorded backing and
height failures. Keep the supplied layer schedule and bed post: infill does
not replace those geometry fixes. Saved explicit settings remain unchanged;
use Reset defaults in an existing toolpath dialog or import the updated starter.

The A-bracket lesson links the regenerated course A1 3MF for comparison. The
older historical archive remains a separate file. The nine full-scale/reference
field starters have their own downloads under **Continue from a supplied field**.
These field-comparison studies remain separate from the half-A complete practical.

Before distributing these local materials, run `python -m course_reporting.preflight`
from the application folder using its configured Python. This checks the offline
pages, screenshots, half-A starter, lesson controls, reference labels, portable
starter hashes and the regenerated program's recorded checks and archive
checksums. It does not retrain or certify a physical print. Local field metrics
remain visible on result cards when common-source comparison is unavailable.

The course website loads **result.course.json**, found beside the local report.
It also accepts an instructor's `class.course.json`. Files are read in the
browser; loading a file does not upload it or share it with the class.
Submit the ZIP separately using the collection method chosen by the instructor.

## Command line

Use the Python environment already configured for the interface. The standalone
reporting toolkit needs NumPy and PyVista; the numerical environment has both.
The CLI does not need Qt and performs no training.

```text
python course_report.py export "my_project.mapproject" --participant P023 --case T_3axis_8mm_Z_init --output course_results
```

If several eligible scene items exist, specify their exact names:

```text
python course_report.py export "my_project.mapproject" --participant P023 --case A_3axis_8mm --field "My trained field" --layers "My layers" --toolpaths none --field-origin participant --layers-origin participant --output course_results
```

Origins: `auto`, `participant`, `provided`, `refined`, `unknown`. Optional stages
can be omitted with `--layers none` or `--toolpaths none`. Add `--notes "..."`
to keep an observation with the result. Filenames are generated automatically;
case and participant identity come from the result document.

For instructor collection, put submission ZIPs and/or result JSON files into
one folder, then run:

```text
python course_report.py collect submissions --output class_report
```

Open `class_report/index.html`. Copies of the same submission are deduplicated,
and the latest result per participant/case is displayed. Supplied-field
exercises remain visible and are counted separately from declared field
training/refinement. Invalid files are listed in the collection's `errors`.
The browser viewer can also download a collection of its loaded results.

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
five-axis references have no collision checks, as requested for the course.

The 8 mm and 4.5 mm tools differ in footprint as well as clearance. Alignment
describes stress tangency to layer planes, not mechanical strength or in-layer
hatch alignment. No continuous collision or machine-motion certificate is
produced. The interpolation example is synthetic; an emnbossed_Shape-specific planar
reference and actual guide surfaces still need to be supplied for that exercise.
