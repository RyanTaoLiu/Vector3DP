# General G-code and toolpath point exports

Restart the current presets interface. Select a **toolpath** collection or patch, not the layer surfaces used to generate it. The existing Bambu A1 G-code 3MF export remains available and unchanged.

## General Cartesian G-code

Open **Algorithm → Post-processing → Printer export → General Cartesian → General Cartesian G-code**.

1. Configure the profile or click **Load machine profile…** to load a JSON profile. The bundled `machine_profiles/generic_cartesian_fff.json` is a starting template, not a tested hardware preset.
2. Enter your printer's **Start / pre-code** and **End / post-code** in the multiline editors. These are literal G-code. Start code must handle homing, thermal setup, leveling and priming as appropriate. End code handles shutdown/parking. The template deliberately does not guess those operations for your printer.
3. Set filament diameter, flow, bead-area model, width fallback, and print/travel speeds. Stored point widths override the fallback. Heights must already exist and be valid; no nominal-height replacement is made.
4. In **Advanced**, set extrusion positioning, maximum volume rate, retraction, offsets, the machine's axis limits and travel clearance. These controls start collapsed and indicate modified values. There is no implicit centering or scaling. The generic template's 0–250 mm bounds must be changed to your machine where necessary.
5. Click **Save machine profile…** to reuse these settings on other models or computers. All profile values also persist in ordinary project settings and in the export's JSON report.
6. Choose a fresh `.gcode` filename and Apply. The `.gcode.json` report includes the complete profile, path length, deposited volume and filament length. Existing G-code/report files are not overwritten.

The exporter uses the selected **in-memory toolpath geometry** and current per-point arrays. Geometry/array edits affect this output. Existing linked diagnostics are checked when present; this does not revalidate edited geometry for collisions. This differs from the specialized A1 action, which uses its saved pipeline files.

### Extrusion mathematics

At a point with height `h` and width `w`, **Rounded bead width** uses

```text
A = h (w − h) + π h² / 4, requiring w ≥ h > 0.
```

**Spacing x height** uses `A = s h`, interpreting the width array (or fallback) as centerline spacing `s`. Choose the policy matching the meaning of your input widths; the exporter does not automatically classify walls versus infill or replace the specialized A1 slope corrections.

For a segment from points `i` to `i+1`, with 3D length `L`, filament diameter `d` and flow multiplier `f`:

```text
V = L × (A[i] + A[i+1]) / 2 × f
ΔE = V / (π d² / 4)
```

The volume-rate limit lowers print speed when needed. Deposited filament totals exclude retraction and custom start/end code. The report is a calculation, not a weighed physical measurement.

### G-code conventions and current limits

The implemented dialect is Cartesian FFF using Marlin/RepRap-style commands. After custom pre-code, the generated body sets millimeters, absolute XYZ, the chosen relative/absolute E mode, non-volumetric filament E, firmware flow 100%, and E origin zero. This applies the profile's flow multiplier once. See the primary documentation for [linear motion and feedrate](https://marlinfw.org/docs/gcode/G000-G001.html), [absolute coordinates](https://marlinfw.org/docs/gcode/G090.html), [relative E](https://marlinfw.org/docs/gcode/M083.html), [volumetric extrusion](https://marlinfw.org/docs/gcode/M200.html), and [firmware flow percentage](https://marlinfw.org/docs/gcode/M221.html).

This version is **single-extruder, fixed-axis, host Z-up**. It does not generate rotary A/B/C commands. Experimental/layer-normal paths and unresolved or excessive support heights remain blocked from machine G-code. A separate, machine-specific postprocessor is required for five-axis kinematics.

Between disconnected strands, the exporter retracts, lifts above the entire job's highest Z plus the chosen clearance, moves horizontally, descends and restores retraction. This conservative strategy can be slow on tall models. Bounds include the clearance lift. It is not a swept-head collision audit, and user pre/post-code and the initial physical machine state are not validated. No printer execution occurs when exporting.

## Plain toolpath point files

Open **Algorithm → Post-processing → Toolpath exchange → Toolpath Point Files**.

- **XYZ (3-axis):** `x y z`
- **XYZ + normal (5-axis):** `x y z nx ny nz`
- **Automatic:** uses the normal format for recorded layer-normal / five-axis paths, otherwise XYZ. Explicitly choose the normal format for untagged imported five-axis paths.

Files contain whitespace-separated numeric rows only, with no headers. Positions are millimeters in the current host coordinate frame; no reorientation or centering is applied. Normals retain their sign and are normalized to unit length. Missing/zero normals are rejected rather than guessed.

Each disconnected extrusion strand gets its own `layer_00000_path_00000.txt` file, in stored collection and line order. This avoids a consumer extruding across a travel gap. **There is no universal five-axis machine format implied by this geometry schema.** No travel moves, rotary angles, heights, widths or extrusion amounts are embedded in these minimal files.

The optional `manifest.json` records columns, ordering, source labels, roles and existing diagnostic flags. Leave it enabled when exchanging results; disable it if you need a folder containing numeric files only. Experimental/unresolved results can be exported here for inspection, with no claim of machine readiness. Incomplete exports are marked `INCOMPLETE.txt`.

General G-code/report and point-folder references are registered with linked project saving and portable bundle export. Machine profile values are embedded in project settings; using a profile does not depend on the original JSON file remaining in its original location.
