# Machine profiles

Open **General Cartesian G-code**, choose a built-in profile, then click **Apply preset**. Edit settings and use **Save machine profile…** to keep a custom copy. Profiles also persist in saved projects and export reports.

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
| Slow-start portion / speed scale | 20% of each strand / 0.5 |
| Travel clearance | 5 mm above the whole job |
| Startup nozzle / bed temperature | 220 / 55 °C |

The old JSON did not specify retract/prime speeds. The explicit 25 mm/s values are the user-selected exporter defaults. All role print speeds initially share the legacy 50 mm/s value and can be tuned independently. No volumetric-flow cap was specified in that profile; it remains off in this preset.

The preset uses the nominal centered circular Q5 envelope, radius 100 mm and height 200 mm, described by the [Marlin Q5 reference](https://marlinfw.org/docs/appendix/printers/flsun.html). Adjust limits and placement to the actual machine. The printer is a delta; the firmware converts exported Cartesian XYZ moves to its tower motion.

Geometry comes from the selected in-memory paths. Explicit travel breaks replace the legacy 5 mm interruption-distance heuristic. Travel clearance is above the highest point of the whole job, rather than the old local hop. Saved role tags and original main-layer indices drive overrides; reload older processed height jobs to retain these labels. The start/end code is copied literally, with explicit millimeter/absolute XYZ setup before startup. Export has not been validated by a physical print.

See [general export instructions](../GENERAL_EXPORTS.md) for role mapping, acceleration inheritance, extrusion calculation and reports.
