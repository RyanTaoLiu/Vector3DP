# Course guide and local comparisons

For **course notes and screenshots only**, follow [course-note updates](../COURSE_NOTES.md). The current course source is shared by Windows, macOS and Linux; refreshing the notes does not require reinstalling the application. Installed offline guides remain snapshots until you refresh your reading copy.

Open **Help → Course Instructions** in the interface, or open the
[course guide](web/instructions.html) directly. The guide is readable offline.
Keep the application folder together so its screenshots and downloads resolve.
Begin with the [supplied course files](web/supplied-files/index.html): files are
grouped by exercise, with individual downloads, a core all-files ZIP and
separate completed worked projects.

## Exercise order

1. **Half A, planar:** create a Z coordinate field, extract model layers from
   the field, generate model toolpaths and inspect an exported A1 3MF.
2. **Fertility:** train a five-axis collision-aware field and compare it with
   the supplied planar and collision loss disabled fields. Keep collision optimization on,
   the post-training nominal collision check off, and Generate layers on at
   **1.0 mm approximate spacing** for a coarse preview. Inspect the layers and
   record the new result as **Not checked**; stop before supports/toolpaths/export.
3. **Half A, strength:** use one common FEA volume for five-axis strength and
   the 4.5 mm and 8 mm three-axis tool cases. Continue the 8 mm result through
   supports, paired layers, toolpaths and export when following the full exercise.
4. **Optional T:** compare initializers and fixed-axis/five-axis fields.
   Surface interpolation is a supplementary exercise.

Extract `.vtu.zip` or `.vtp.zip` downloads, then import the mesh using **File → Import Mesh**.
Import `.mapproject.zip` files using **File → Import Portable Project** into a
new working folder. Start with the model-only input; completed projects are
optional shortcuts for later stages. Use the pose recorded for each supplied
dataset: the supplied Fertility, half-A and T comparison files are Z-up.

## Fertility: use mesh files in one workspace

1. Download the [planar starting mesh](web/lesson-assets/Fertility_planar_Z_up.vtu.zip), extract the ZIP and import its VTU with **File > Import Mesh**. Train your result using the Fertility lesson settings.
2. Download the [collision loss enabled reference mesh](web/lesson-assets/Fertility_with_collision_Z_up.vtu.zip) and [collision loss disabled reference mesh](web/lesson-assets/Fertility_without_collision_Z_up.vtu.zip). Extract both and import their VTUs into the **same workspace**. Keep the planar mesh already there. Show one model at a time to compare it with your result.
3. **Save your own project** to keep this workspace and its models/results together. Keep the accompanying assets folder beside the project file.

**Collision loss enabled/disabled** describes how the field was trained. It does not mean collisions are present/absent. **Check after training** is a separate geometric check, switched off for this course preview. Existing filenames containing `with_collision` or `without_collision` refer to the training-loss setting.

A **mesh** is a model, which can also carry its calculated field. A **project** is your saved workspace containing the models and results you are using.

<details>
<summary>Optional: supplied saved workspaces</summary>

The [collision loss enabled workspace](web/lesson-assets/Fertility_with_collision_Z_up.mapproject.zip) and [collision loss disabled workspace](web/lesson-assets/Fertility_without_collision_Z_up.mapproject.zip) are optional complete saved workspaces. The mesh-based exercise above does not require them. If you choose to inspect one separately, save your work first and use **File > Import Portable Project** into a new folder.

</details>

## Embossed shape: VTP or OBJ

Download either the [VTP mesh](web/lesson-assets/emnbossed_Shape_z_up.vtp.zip) or the [OBJ copy](web/lesson-assets/emnbossed_Shape_z_up.obj.zip). Both contain the same vertices and faces in the same Z-up pose. Extract the ZIP and use **File > Import Mesh** once, then follow the own-surface interpolation exercise. The OBJ download contains `emnbossed_Shape_z_up.obj`. It is an optional separate format; the existing all-files ZIP contains the VTP.

## Half A: completed worked projects

The [completed 8 mm worked example](COMPLETED_WORKED_EXAMPLES.md)
includes the field, support tree and solid, model/support layers, toolpaths and
linked data. The 8 mm project also includes its matching earlier A1 export.
Download it separately from the core all-files ZIP.

Use **File > Import Portable Project** into a **new folder**, then show the
support, layer and toolpath entries in the model tree. Large collections start
hidden. Keep the saved placement: the completed 8 mm model is already lifted
7.5 mm, so skip the lift step when inspecting it.

The smaller [8 mm field starter](web/lesson-assets/A_half_8mm_complete_practical.mapproject.zip)
is also retained. It contains the model, trained field and settings; use it to
generate supports, layers and toolpaths yourself. Start with the model-only
input when working through the exercise from the beginning.

## FEA and field comparison

Use the supplied common `A_half_FEA.vtu` when comparing the supplied half-A
fields. For a new FEA study, define the loads, constraints, units and material,
solve once and reuse that solved volume for all optimization variants. Different
loading produces a different comparison. Preserve the source geometry and its
stress arrays when exporting field VTUs.

Open **Compare saved fields** in the course HTML, preferably through
**Help → Course Instructions** with the interface running. Alternatively use
**Tools → Compare saved scalar fields…**. Select the common FEA VTU and the
original field VTUs, choose tensile/compressive/all stress and the highest-stress
percentage, and run the comparison. Edit labels and save the comparison JSON.
The service processes files locally in memory and closes with the interface.
Opening the HTML directly still allows reading; VTU computation needs the local
service. The standalone alternative is `python course_compare_fields.py` using
the configured application Python; keep its terminal open and press Ctrl+C to stop.

The comparison automatically includes **Axis-aligned planar** and
**Stress-informed planar** references. The stress-informed reference fits one
flat orientation to the same selected stress cells using the initializer's
quadratic tangency objective. It is recomputed for the current region/top
percentage; it is not the saved training initializer, which may use a different
training split, sampling and network fit. Import that initializer field as an
additional VTU if you want to compare the exact starting field.

Mesh matching checks point count, tetrahedral connectivity/order and point
positions up to a rigid pose; it does not use filenames. This establishes cell
correspondence, not training provenance or identical FEA loads/constraints.
Use the supplied FEA source with supplied fields, or your own solved source
with fields trained from it. A matching shape alone is insufficient.

Every field is evaluated on the same selected source cells. The comparison
reports mean/P95 stress-to-layer-plane angle and a histogram. Rigid pose changes
are accepted; remeshing, scaling and distorted geometry are rejected. There is
no nearest-point stress projection or interpolation. These metrics measure
stress tangency, not physical strength. Use the original model-correspondent
field volumes, rather than remeshed slicing copies. A raw VTU contains geometry
and arrays, but not the full neural job or checkpoints.

### Current half A comparison: alignment and sampled collisions

Use the [current comparison ZIP and instructions](COLLISION_CHECKED_COMPARISON.md)
for the supplied ordered benchmark. Select the FEA source and three fields from
that same ZIP. Both planar references appear automatically. With Tensile, 100%
and +Z, mean errors decrease as **planar +Z 26.54° → stress-informed planar
15.46° → 4.5 mm 11.61° → 8 mm 10.54° → five-axis 7.35°**.
Both fixed-head fields have **0/329,961 colliding sampled poses** for their neural
functions and exported VTUs. Five-axis has zero neural hits and **10/329,961
exported-VTU hits (0.003%)**. The guide records all ten residual poses and their
witnesses; the exported five-axis file is not a zero-hit pass. Physical tools were
kept unchanged during both checks.
The three-axis fields come from full-scale checkpoints evaluated at half scale;
the selected five-axis field is half-trained. See the guide for tool poses and
the limits of the sampled check. This is not a continuous-motion or print proof.

The separate [full-scale transfer audit](FULL_SCALE_TRANSFER_COMPARISON.md)
retains the alternative five-axis field with lower alignment error (6.28°), but
its half-scale check detects collisions. It is not the selected five-axis result
above. Earlier reference downloads, saved projects and the downstream 8 mm
continuation remain available.

## Save projects, reports and observations

Save your project and keep its `_files` folder beside it. Use **Export Portable
Project** to transfer linked dependencies. Use **File → Run reports…** to find
logs and diagnostics or save a run report. Report links in the log open the
corresponding files.

For a course comparison, choose **File → Export Course Result…**, select the
exercise and the actual field/layer/toolpath scene items, and record which
stages you generated or loaded. This writes a separate report and ZIP backup
in your chosen folder. Continue computation from the original full project:
the report snapshot omits linked training and validation jobs.

Load `result.course.json` on the [Reports and plots page](web/index.html) to
compare attempts. **Save comparison** writes the loaded metrics locally;
duplicate result files are deduplicated. Record one observation about what
improved and which constraint remains unsatisfied. No account, participant ID,
online upload or submission is required.

## Supports, paths and export

Follow the settings displayed for the selected half-A variant. The saved 8 mm
continuation project contains its own support pose, tool, field links and layer
schedule. Preserve those dependencies when using it. The regular support and
contact densities are independent: the fine-spacing reference uses 15% regular
support infill and 35% contact infill. Keep the saved schedule and reinforcement
input for that reference. Fresh coarse 0.6 mm layers are a software preview;
they are not the supplied fine-spacing program or a qualified physical print.

For new jobs, review the final collision summary, layer warnings, height report
and support-backing findings before export. Missing checks mean **Not checked**
or **Not recorded**. A height clamp changes extrusion calculation, not the
physical gap; skipped contacts remain unsupported. Review the actual settings
and diagnostics for each new run. See [slicing controls](../COURSE_SLICING.md).

Open a G-code 3MF in **Bambu Studio Preview** to inspect the saved program;
re-slicing it as a normal mesh replaces the generated paths.

## Optional command-line reporting

Use the Python environment configured for the interface. These commands export
or compare saved results without training:

```text
python course_report.py export "my_project.mapproject" --case A_3axis_8mm --output course_results
python course_report.py collect course_results --output local_comparison
```

If several eligible items exist, select their names explicitly:

```text
python course_report.py export "my_project.mapproject" --case A_3axis_8mm --field "My trained field" --layers "My layers" --toolpaths none --output course_results
```

Open `local_comparison/index.html`. Optional stages can be omitted with
`--layers none` or `--toolpaths none`; add `--notes "..."` to retain an observation.

## What the reports establish

Alignment uses the saved tetrahedral scalar gradients and common source data.
Fertility's reference surface metric uses the recorded 132-degree normal-angle
convention and excluded 2 mm base band. It is separate from training settings.
Layer/path geometry counts and recorded height/backing diagnostics are reported
separately from collisions. A reference collision result is reused only for the
matching field and tool and is labelled as reused. The optional T +Z three-axis
reference has 14 recorded residual collision origins; its five-axis references
have no recorded collision check. Finite sampled checks and a completed export
do not establish continuous collision freedom or physical print quality.

The classified downloads include the stressed T input and the embossed-shape
source mesh. Use the mesh download when an older installation lacks it; the
embossed 3MF preview is for program inspection, not an input mesh.
