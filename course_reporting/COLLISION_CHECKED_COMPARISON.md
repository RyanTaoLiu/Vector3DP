# Current half A comparison

[Download the comparison ZIP](web/lesson-assets/A_HALF_COLLISION_CHECKED_COMPARISON_20261201.zip).

# Half A: stress comparison with sampled collision checks

1. Extract this ZIP.
2. Open **Tools → Compare saved scalar fields** (or **Compare saved fields** in the course).
3. Select **A_half_FEA.vtu** as the common FEA source. Add the other three VTUs as the fields.
4. Choose **Tensile**, **100%**, and planar axis **+Z**. Run the comparison. Both planar references appear automatically.
5. Save the comparison JSON. Use the collision counts below alongside the alignment results; the comparison page itself does not run collision checks.

| Field | Mean stress-alignment error | Colliding sampled poses: neural / exported VTU |
|---|---:|---:|
| Planar +Z | 26.54° | Analytic ideal flat-field case; see below |
| Stress-informed planar | 15.46° | Analytic ideal flat-field case; see below |
| 3-axis, 4.5 mm | 11.61° | 0 / 0, each out of 329,961 |
| 3-axis, 8 mm | 10.54° | 0 / 0, each out of 329,961 |
| 5-axis | 7.35° | 0 / 10, each out of 329,961 |

Lower alignment error is better. These are measured results on the same **38,127 tensile cells**, not a guaranteed ordering for other load cases or evidence of mechanical strength.

The 4.5 mm and 8 mm fields were evaluated from retained **full-scale checkpoints at twice the half-model coordinates**. The selected five-axis field was trained directly at **half scale**. It is deliberately identified as a different training origin. Existing weights and data were preserved; no retraining was done.

The two fixed-head fields have zero detected hits in both representations. The five-axis neural field has zero, while its exported VTU has **10/329,961 colliding sampled poses (0.003%)**. Those ten poses are cell centroids in ten different tetrahedra; their linear-tetrahedral gradients differ from the neural gradients by about 28–89°. Worst-field-drop witnesses lie up to 0.091 mm inside the nominal enclosure. These are recorded residual collisions, not a zero-hit pass or dismissed numerical noise. All ten locations and witnesses are listed in reports/five_axis_exported_residuals.json for inspection before using this VTU for toolpaths.

The alternative full-scale five-axis transfer scores 6.28° but has 1133/329,961 colliding neural poses. It is not the selected five-axis field in this pack. Its independent exported-field count is recorded in reports/fullscale_five_axis_not_selected.json.

## What the collision checks cover

Both the original neural function and the delivered linear-tetrahedral scalar field were checked at physical half scale, with the physical tools unchanged. Every one of **329,961** part samples was used as both a pose root and an obstacle: all volume vertices/cell centroids, surface vertices/face centroids, 25,000 random interior and 25,000 random surface samples (seed 1234), plus a complete 0.5 mm interior grid. No pose subset was used.

The fixed-head checks use each run's saved constant tool frame mapped into the common FEA coordinates. The five-axis check uses the local field gradient. Exported VTU gradients are constant within each tetrahedron; at interfaces the locator selects one containing tetrahedron. Boundary samples were resolved using strict barycentric containment rather than VTK's approximate default cell choice.

The 4.5 mm box has x = −28.5…28.5 mm, transverse z = −61…15.6 mm and axial y = 4.5…100 mm. The 8 mm box has x/z = −25…25 mm and axial y = 8…100 mm. Thus these cases differ in footprint as well as underside clearance. Their strict scalar-order checks use no geometry tolerance or contact exclusion.

The five-axis nominal ABB enclosure combines the supplied cone with a 60° half-angle (maximum radius 7.25 mm), inner cylinder (radius 7.25 mm, axial 4.5…58.5 mm), and outer cylinder (radius 20 mm, axial 18.5…58.5 mm). It is an approximate enclosure, not measured tool CAD. Its checks use the existing 0.0001 mm geometry tolerance, scalar tolerance max(1e−8, 1e−6 × field span), and no contact-radius exclusion. Exact dimensions, frames, tolerances and source hashes are recorded in MANIFEST.json and reports/.

For the ideal planar references, the tool axis must follow the plane normal. Since the nominal enclosure lies on the nonnegative axial side, it cannot occupy strictly earlier scalar material. This analytic statement is separate from the sampled curved-field checks.

**Zero sampled hits is not a proof of continuous clearance.** These checks do not cover extracted layers, support geometry, continuous tool motion, machine limits or physical printing. Use the existing half A continuation project for the downstream exercise; this comparison ZIP does not replace that project. The included common FEA holds the stress/load arrays; the three comparison fields contain geometry and slicer_value.
