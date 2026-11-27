# Machine profiles

Open **General Cartesian G-code**, choose a built-in profile, then click **Apply preset**. Edit settings and use **Save machine profile…** to keep a custom copy. Profiles also persist in saved projects and export reports. Bambu G-code 3MF presets have dedicated printer-export actions, described below.

## Bambu A1 mini

Choose **Post-processing > Printer export > Bambu A1 mini** for a generated fixed-axis toolpath collection. The dedicated 3MF preset shares the A1 extrusion and motion pipeline, and uses the mini's **180 x 180 x 180 mm** build volume, **X90 Y90** plate center, machine identity and own startup/shutdown. The bundled 0.4 mm nozzle / PLA / Textured PEI reference was compiled by Bambu Studio from its installed official profiles. A1 references are rejected by the mini exporter and mini references are rejected by the A1 exporter.

The profile is `standalone_bambu_layer_slicer/a1_single_nozzle/profiles/A1mini.json`. Its source is [Bambu Studio's A1 mini profile](https://github.com/bambulab/BambuStudio/blob/master/resources/profiles/BBL/machine/Bambu%20Lab%20A1%20mini%200.4%20nozzle.json). The built-in 30 mm/s print, 150 mm/s travel and 500 mm/s2 acceleration retain the existing MAP A1 defaults; they are not the printer's advertised maxima. Generated Z travel stays at the existing conservative 20 mm/s cap (the official mini profile lists 30 mm/s). Source bases and model heights are preserved. End moves from the small startup-reference object are raised to clear the actual exported job, within the mini's build height. Inspect the resulting archive in Bambu Studio before printing. This machine profile is separate from a measured nonplanar print-head envelope.

## FLSUN Q5 · Layer2Gcode

`flsun_q5_layer2gcode.json` imports the tuning and start/end code from `external_projected_pipeline/machines/FLSUNQ5.json` and its companion G-code files:

| Setting | Value |
| --- | --- |
| Filament / flow multiplier | 1.75 mm / 1.2 |
| Print / travel speed | 50 / 100 mm/s |
| Print / travel acceleration | 400 / 800 mm/s² |
| Retract/prime acceleration | 2000 mm/s², from the saved startup M204 R |
| Retract / prime amount | 4 / 3.5 mm filament |
| Retract / prime speed | 25 / 25 mm/s |
| First main layer speed / extrusion scale | 8.333333 mm/s / 1.3 |
| Slow-start portion / speed scale | Off (0% / 1.0) |
| Travel clearance | 5 mm above material printed so far |
| Startup nozzle / bed temperature | 220 / 55 °C |

The old JSON did not specify retract/prime speeds. The explicit 25 mm/s values are the user-selected exporter defaults. All role print speeds initially share the legacy 50 mm/s value and can be tuned independently. No volumetric-flow cap was specified in that profile; it remains off in this preset.

The preset uses the nominal centered circular Q5 envelope, radius 100 mm and height 200 mm, described by the [Marlin Q5 reference](https://marlinfw.org/docs/appendix/printers/flsun.html). Adjust limits and placement to the actual machine. The printer is a delta; the firmware converts exported Cartesian XYZ moves to its tower motion.

Geometry comes from the selected in-memory paths. Explicit travel breaks replace the legacy 5 mm interruption-distance heuristic. Travel clearance defaults to the highest material already printed. Nearby-patch ordering is a toolpath-generation control, shared by model-only and model/support planning. Machine profiles preserve the saved sequence and do not have their own ordering control. Supply a saved host Z-up fixed-axis tool box to enable checked short-transfer hops; an empty tool field disables them. The legacy Entire job lift strategy remains available. Saved role tags and original main-layer indices drive overrides; reload older processed height jobs to retain these labels. The start/end code is copied literally, with explicit millimeter/absolute XYZ setup before startup. Export has not been validated by a physical print.

See [general export instructions](../GENERAL_EXPORTS.md) for role mapping, acceleration inheritance, extrusion calculation and reports.

The exporter also limits the nozzle's vertical speed component. The Q5 preset
uses 20 mm/s; the generic Cartesian preset uses 5 mm/s. This limits generated
vertical travel and sloping extrusion moves while retaining the requested XY
travel speed. Set Maximum printing Z speed to zero to disable the printing cap.
The cap does not modify custom start/end code or the delta tower limits in
`M203 X200 Y200 Z200`. Existing G-code files are unchanged; re-export to apply it.

Maximum Z travel speed can override the printing Z cap for non-extruding lifts and approaches. Built-in profiles leave it at zero to preserve their existing behavior. The separate 23 November half-FEA FASTTRAVEL trial uses XY 150 mm/s, Z travel 50 mm/s, travel acceleration 1500 mm/s² and retract/prime 35 mm/s; printing Z remains capped at 20 mm/s. That trial is not a replacement built-in or a measured hardware calibration.

The Q5 built-in profile disables the legacy first-20-percent half-speed override. First-layer speed remains separate. Existing saved profiles retain their explicit values; set Slow start fraction of each strand to zero, or reapply the updated preset, to disable it. Removing this override does not remove flow or printing-Z caps.
