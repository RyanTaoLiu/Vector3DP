> Historical note: for the current combined release use [START_HERE.md](START_HERE.md) and [VALIDATION.md](VALIDATION.md).

# Field recipes and settings

Field-generation recipes and saved settings for the combined interface.

## Run

Activate your existing combined interface environment, then run `python launch.py` from this folder. `launch_windows.cmd` also works from that activated environment. On a new computer, use the included setup instructions to install dependencies first.

Go to **Slicing â†’ Field generation â†’ Model**, then choose the existing 3-axis or 5-axis field generator. Import your own model as usual. Five-axis generation currently requires a tetrahedral volume; stress alignment additionally requires principal-stress vectors. Three-axis generation also supports a closed surface when stress alignment is off.

Hover over a final command in the Algorithm menu to see a short description of its purpose. The same description is available in the status bar.

The log defaults to a concise progress view: field-fitting stages, optimization milestones every five epochs, sampled quality checks, warnings/errors and saved results. Enable **Show technical details** to inspect the complete output, including earlier messages, individual losses, mining events and diagnostic reports. This only changes the log display; numerical optimization and saved metrics/reports are unchanged.

1. Select a **Preset**: the losses and tested numerical settings update immediately. **Custom / saved settings** preserves the current values. **Reapply selected preset** restores a preset after manual edits.
2. Choose the model's build axis/tool frame and check the tool dimensions. A recipe does not rotate the model or substitute a different machine's geometry.
3. Use the expanded **Loss functions** checklist to select every available optimizer loss independently. Applying a recipe selects its active losses automatically; Custom preserves the current selection for editing. Checked losses with zero weight or an unmet prerequisite are identified in the summary.
4. Adjust epochs and CPU threads as needed. Sampling choices retain their existing defaults. Network structure, weights and schedules remain under **Advanced**, collapsed by default.
5. Use **Prepare job only** to inspect the generated job before starting a long run, or **Train and load field** to execute it.

Any recipe may be edited. The summary reports differences from that recipe; selecting **Custom / saved settings** preserves every current value. The Advanced heading reports changes from factory defaults. Saved projects restore exact values without reapplying a recipe.

## Recipes

| Goal | 3-axis | 5-axis |
| --- | --- | --- |
| Strength | Stress alignment; no support or surface-quality objective | Stress alignment; no support objective |
| Support-friendly | Overhang/support penalty | Overhang penalty, shared 2 mm base band, base alignment 5, anchor 0.001, support excluded in that band |
| Surface quality | Surface direction and selected scalar-consistency formulation | Not offered: this particular surface-quality formulation is not implemented in the five-axis generator |
| Combined | Stress + support + surface quality | Stress + support |
| Custom / saved settings | Choose individual losses | Choose individual losses |

These goals work on compatible inputs generally; there is no filename-based Fertility/FEA/T-bracket behavior. They retain the existing numerical recipes, not a promise of identical quality on every geometry. Combined and Custom selections still need validation on the user's model.

The frozen base recipes are in `MultiAxisPrinting-dev/src/utils/field_recipe_v1.json`. Three-axis retains 50 epochs, LR 1e-5, batch 500, 2.5 mm interior grid, original-point FPS before tensile filtering, and a 2.5 mm initializer stress-selection grid (updated by user request on 13 November). Five-axis retains 70 epochs, LR 4e-6, 50 sampled steps, 500 interior/stress batches, 3 mm grid, FPS, and the existing schedules. Initializer/SDF settings and network settings are preserved. The five-axis Support-friendly base settings derive from the saved 2 mm base-up evaluation, without copying its model pose or checkpoints. No experimental regional twist loss is enabled.

## Loss switches and collision checks

An unchecked loss has zero effective weight even if its configured Advanced weight is nonzero. Re-enabling it restores that configured weight. A checked loss with a zero weight remains inactive; the summary shows active losses. Surface scalar consistency also requires the surface-quality objective.

Stress-off jobs do not export stress samples or require signed stress fields. New initialization then uses the build axis; the summary announces that fallback if Stress-informed planar was still selected. Loading an existing initializer retains that checkpoint.

**Optimize collisions** controls the training loss. **Check after training** controls the nominal geometric checker independently. Turning optimization off skips collision-SDF training; checking can still run. Turning both off means no collision result is claimed. Existing five-axis projects with optimization off retain their previous no-check behavior when opened. Checks remain sampled geometric tests, not physical printer certification or full robot kinematic validation.

Five-axis regularization now requests Hessians only when an active gradient-variation or curvature loss needs them. If all interior regularizers are inactive, that network evaluation is skipped. Shared geometry preparation can still occur for other enabled losses and diagnostics.

## Saving and provenance

Existing linked project saves and bundle exports remain available. Each new field job also contains `objective_selection.json`, recording the recipe version/hash, modified recipe fields, complete configured parameters, effective worker parameters, and generated job hash. Existing numerical runtime reports retain their enabled/disabled loss flags and resolved weights.

Applying a recipe preserves operational choices: input model, output location, device, CPU threads, build axis/tool frame, tool geometry and check/export choices. It resets its numerical training/initialization settings explicitly; checkpoint paths remain available but are not silently selected.
