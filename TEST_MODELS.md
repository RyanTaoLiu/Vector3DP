# Included test inputs

All files are under `MultiAxisPrinting-dev/data/mesh/`. The supplied poses use **platform Z-up**, with minimum Z=0. Existing files were copied without retraining, remeshing or recomputing stress. `MODEL_MANIFEST.json` records file hashes and original-source provenance; the table below summarizes the supplied inputs.

| Input | What it contains | Suggested use |
|---|---|---|
| `cube_40mm_surface_2mm.obj` | 40 mm cube; 2,402 vertices / 4,800 triangles | Recommended quick tetrahedralization/field/layer smoke input |
| `cube_40mm.obj`, `cube_40mm.stl` | Same cube; eight vertices / 12 triangles | Import/viewer check; deliberately coarse boundary |
| `emnbossed_Shape_z_up.vtp` | Original embossed surface, rigidly placed Z-up; no remeshing or scaling | Direct own-surface interpolation and planar comparison; no TetGen |
| `fertility_z_up.obj` | 11,490 vertices / 22,992 triangles; surface only | Tetrahedralize, then geometry-only support-friendly five-axis tests |
| `T_bracket_z_up_surface.obj` | 8,788 vertices / 17,584 triangles; surface only | Tetrahedralization or a fresh FEA solve |
| `T_bracket_z_up_stress.vtu` | 17,939 vertices / 85,119 tetrahedra; precomputed principal stresses | Direct three-axis/five-axis strength tests |
| `A_bracket_half_scale_model_only.vtu` | Half-scale A-bracket; 15,000 vertices / 70,505 tetrahedra; boundary-condition masks, no stress solution | Inspect fixed/load regions, configure FEA and solve before strength field generation |
| `A_bracket_full_scale.obj` | Full-scale A-bracket surface; 6,735 vertices / 13,490 triangles | Full-size geometry and volume meshing; no FEA results |

For the T-bracket, select **c:abs_max_principal_stress_vector** for stress field generation. Its original missing-stress mask is preserved: **853 cells lack source stress data**. Do not interpret those as known zero stress. The original Y-up T geometry and stress vectors were rotated together to this Z-up pose; no new FEA was run. Fertility's original Y-up surface was rotated to Z-up without scaling.

The half-scale A-bracket input retains `fix_mask`, `fixed_mask`, `load_mask`, `boundary_condition_role` and `is_boundary_condition` arrays. These help inspect the intended boundary regions; they do not supply a solved stress field or universally appropriate material/load values.

Every supplied surface has zero boundary/nonmanifold edges in the edge-count check, and both VTUs contain only tetrahedral cells. These basic checks do not certify absence of all self-intersections, tetrahedral quality or physical printability.

For the dense cube, start TetGen at maximum volume 1 mm³ with Preserve surface facets **off**. Inspect the actual tetrahedra and maximum/quantile volume report. A short field run checks execution only; use your normal training settings for a meaningful case-study result.

## Embossed-shape OBJ download

A separate [OBJ copy of the course mesh](course_reporting/web/lesson-assets/emnbossed_Shape_z_up.obj.zip) contains `emnbossed_Shape_z_up.obj`. Extract it anywhere and import it with **File > Import Mesh**. It has the same 550,747 vertices, 1,101,490 faces and Z-up pose as the supplied VTP. Choose one format; both follow the same interpolation exercise. The OBJ is a separate download, not an additional bundled input under `data/mesh`.
