# General G-code and toolpath point exports

Restart the current presets interface. Select a **toolpath** collection or patch, not the layer surfaces used to generate it. The existing Bambu A1 G-code 3MF export remains available and unchanged.

For **Bambu A1 mini**, use **Algorithm > Post-processing > Printer export > Bambu A1 mini**. This dedicated 3MF action uses the mini's own PLA startup/shutdown reference, X90 Y90 centering and 180 mm build limits. See [machine profile details](machine_profiles/README.md). The general Cartesian JSON loader is separate from these Bambu 3MF presets.

## General Cartesian G-code

Open **Algorithm → Post-processing → Printer export → General Cartesian → General Cartesian G-code**.

1. Choose **FLSUN Q5 · Layer2Gcode** or **Generic Cartesian FFF** from the built-in dropdown and click **Apply preset**, or click **Load machine profile…** to load your own JSON profile. The generic profile is a starting template. The FLSUN preset carries the saved Layer2Gcode tuning; see [preset details](machine_profiles/README.md).
2. Enter your printer's **Start / pre-code** and **End / post-code** in the multiline editors. These are literal G-code. Start code must handle homing, thermal setup, leveling and priming as appropriate. End code handles shutdown/parking. The template deliberately does not guess those operations for your printer.
3. Set filament diameter, flow, bead-area model, width fallback, and print/travel speeds. Stored point widths override the fallback. Heights must already exist and be valid; no nominal-height replacement is made.
4. In **Advanced**, set extrusion positioning, maximum volume rate, retraction, offsets, the machine's axis limits and travel clearance. These controls start collapsed and indicate modified values. There is no implicit centering or scaling. The generic template's 0–250 mm bounds must be changed to your machine where necessary.
5. Click **Save machine profile…** to reuse these settings on other models or computers. All profile values also persist in ordinary project settings and in the export's JSON report.
6. Choose a fresh `.gcode` filename and Apply. The `.gcode.json` report includes the complete profile, path length, deposited volume, filament length, per-role segment totals and actual speed ranges. Existing G-code/report files are not overwritten.

The exporter uses the selected **in-memory toolpath geometry** and current per-point arrays. Geometry/array edits affect this output. Existing linked diagnostics are checked when present; this does not revalidate edited geometry for collisions. This differs from the specialized A1 action, which uses its saved pipeline files.

### Extrusion mathematics

At a point with height `h` and width `w`, **Rounded bead width** uses

```text
A = h (w − h) + π h² / 4, requiring w ≥ h > 0.
```

**Spacing x height** uses `A = s h`, interpreting the width array (or fallback) as centerline spacing `s`. Choose the policy matching the meaning of your input widths. Role speed selection does not change this area formula or apply the specialized A1 slope corrections.

For a segment from points `i` to `i+1`, with 3D length `L`, filament diameter `d` and flow multiplier `f`:

```text
V = L × (A[i] + A[i+1]) / 2 × f
ΔE = V / (π d² / 4)
```

The optional first-layer extrusion scale multiplies `f` once on the configured original main layers. The volume-rate limit uses this effective flow when lowering print speed. Deposited filament totals exclude retract/prime moves and custom start/end code. The report separately records generated retract, prime and net E totals.

### Role speeds, acceleration and saved indices

Set wall, infill, support, support infill and support contact speeds independently. Zero inherits the parent speed shown in the control label. Advanced settings include top surfaces and support platforms. The loader maps saved half-open point-index tag blocks onto extrusion line cells, using each edge's destination point. Travel destinations are excluded. These cell labels survive project saving and preserve the association when point numbering or display names change.

`boundary_loop` selects wall settings; `inner_raster`, `sparse_infill` and `base_layer` select infill settings; `top_boundary_loop`, `top_inner_raster`, `top_layer` and `ironing` select top surface settings. Support contact tags select contact settings; regular support boundary and infill tags select their respective support settings. First-layer overrides use saved `layer_main` relative to `job_first_layer_main`; selecting a later patch does not turn it into the first layer.

Older saved projects may lack detailed cell labels and original layer indices. Reload their processed height job through the toolpath loader to populate them, then save the project again. Without these labels, export uses coarse support labels or the base print setting and records fallback notes. It does not infer roles or first layers from collection order or filenames.

In Advanced, explicit print, travel and retract/prime accelerations emit [Marlin M204 P, T and R](https://marlinfw.org/docs/gcode/M204.html). Zero leaves that firmware setting alone. Set a base print acceleration before adding role acceleration overrides, so the exporter can restore it between roles. Firmware maximum limits still apply. Retract and prime have separate lengths and speeds; prime length `-1` restores the retracted amount. Slow-start settings reduce speed over the beginning of each continuous strand.

### G-code conventions and current limits

The implemented dialect is Cartesian FFF using Marlin/RepRap-style commands. After custom pre-code, the generated body sets millimeters, absolute XYZ, the chosen relative/absolute E mode, non-volumetric filament E, firmware flow 100%, and E origin zero. This applies the profile's flow multiplier once. See the primary documentation for [linear motion and feedrate](https://marlinfw.org/docs/gcode/G000-G001.html), [absolute coordinates](https://marlinfw.org/docs/gcode/G090.html), [relative E](https://marlinfw.org/docs/gcode/M083.html), [volumetric extrusion](https://marlinfw.org/docs/gcode/M200.html), and [firmware flow percentage](https://marlinfw.org/docs/gcode/M221.html).

This version is **single-extruder, fixed-axis, host Z-up**. It does not generate rotary A/B/C commands. Experimental/layer-normal paths retain their machine-export guard. Height findings warn and continue, including unresolved/unverified or excessive-gap reports; unusable numeric heights use nominal fallback. A separate, machine-specific postprocessor is required for five-axis kinematics.

Between disconnected strands, the exporter retracts, lifts above material already printed plus the chosen clearance, moves horizontally, descends and primes by the configured amount. Entire job retains the older final-height strategy. Patch ordering belongs to standard toolpath generation. Enable Order nearby patches there, for model-only or model/support jobs. The planner completes connected patches, preserves scalar/part/main/material and base dependencies, locks repair/hatch anchors and saves one execution rank per patch. The viewer, numeric point export, Cartesian/delta export, bare export, backing audit and A1 assembly follow that saved sequence. Exporters do not reorder patches. Older jobs without a saved sequence retain their original main/sub or selected collection order; regenerate their toolpaths to use the planning optimization. Internal extrusion strands are never reversed or joined. With a saved host Z-up fixed-axis tool box, transfers within the short-distance limit can use a lower local hop. A conservative raster bounds all earlier bead segments across the whole horizontal transfer, including head width and height. This models the supplied box and bead/nozzle-column clearance; unspecified nozzle/shaft parts, vertical approaches and delta arms still require independent checking. No tool box means ordinary printed-height lifts. Bounds include the clearance lift; circular bed checks also include half the bead width. Delta printers receive Cartesian XYZ moves and perform inverse kinematics in firmware. User pre/post-code and the initial physical machine state are not validated. No printer execution occurs when exporting.

## Plain toolpath point files

Open **Algorithm → Post-processing → Toolpath exchange → Toolpath Point Files**.

- **XYZ (3-axis):** `x y z`
- **XYZ + normal (5-axis):** `x y z nx ny nz`
- **Automatic:** uses the normal format for recorded layer-normal / five-axis paths, otherwise XYZ. Explicitly choose the normal format for untagged imported five-axis paths.

Files contain whitespace-separated numeric rows only, with no headers. Positions are millimeters in the current host coordinate frame; no reorientation or centering is applied. Normals retain their sign and are normalized to unit length. Missing/zero normals are rejected rather than guessed.

Each disconnected extrusion strand gets its own `layer_00000_path_00000.txt` file, in stored collection and line order. This avoids a consumer extruding across a travel gap. **There is no universal five-axis machine format implied by this geometry schema.** No travel moves, rotary angles, heights, widths or extrusion amounts are embedded in these minimal files.

The optional `manifest.json` records columns, ordering, source labels, roles and existing diagnostic flags. Leave it enabled when exchanging results; disable it if you need a folder containing numeric files only. Experimental/unresolved results can be exported here for inspection, with no claim of machine readiness. Incomplete exports are marked `INCOMPLETE.txt`.

General G-code/report and point-folder references are registered with linked project saving and portable bundle export. Machine profile values are embedded in project settings; using a profile does not depend on the original JSON file remaining in its original location.

Maximum Z travel speed is independent of Maximum printing Z speed. A travel value of zero inherits the printing limit for compatibility; if both are zero, travel speed applies. A positive value limits only generated non-extruding lifts/approaches, still bounded by Travel speed. It does not raise sloping printing feeds, change extrusion, or change firmware tower limits. Custom start/end code is unchanged. Faster travel requests need physical validation on the selected machine.
