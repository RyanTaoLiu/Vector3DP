# Additional alignment comparison

[Download the comparison pack — common half FEA and three transferred fields](web/lesson-assets/A_HALF_FULLSCALE_NEURAL_COMPARISON.zip).

## Full-scale neural fields on the half-scale FEA mesh

These are separate alignment-evaluation copies. They do not replace the half-trained fields, saved continuation project or print workflow.

1. Extract this ZIP.
2. Open **Compare saved scalar fields** in the updated application.
3. Select **A_half_FEA.vtu** as the common FEA source.
4. Add the three files named **A_half_from_full_…vtu** as the saved fields.
5. Use Tensile and highest stress magnitude 100% to reproduce the table below. The updated comparison also adds the two planar references automatically.

The saved full-scale neural checkpoints were queried at corresponding full-scale coordinates for every original half-FEA vertex. The verified map is a factor of two from half coordinates into training coordinates, with only numerical-roundoff rigid terms. The field copies retain the exact point/cell identities and scalar values; all original half-FEA stress/load arrays are retained in the included common source file. No retraining or stress interpolation was performed.

| Field evaluated on the same half FEA | Mean angle | P95 angle |
|---|---:|---:|
| A_half_from_full_3axis_4p5.vtu | 11.61° | 35.23° |
| A_half_from_full_3axis_8.vtu | 10.54° | 35.18° |
| A_half_from_full_5axis.vtu | 6.28° | 22.38° |

All values use the same 38,127 tensile cells. Lower is better for this stress-tangency metric, not a mechanical strength measurement.

**Collision checks added on 1 December 2026.** The original alignment-only ZIP above is preserved. At physical half scale, with physical tool dimensions unchanged, the independent checks found:

| Transferred field | Neural colliding poses | Exported VTU colliding poses |
|---|---:|---:|
| 3-axis 4.5 mm | 0/329,961 | 0/329,961 |
| 3-axis 8 mm | 0/329,961 | 0/329,961 |
| 5-axis | 1,133/329,961 | 1,163/329,961 |

The best alignment score alone does not qualify the transferred five-axis field for clearance. Use the [current comparison pack with collision reports](COLLISION_CHECKED_COMPARISON.md), which keeps the two transferred three-axis fields and clearly identifies a separately checked, half-trained five-axis field (zero neural hits; 10/329,961 exported-VTU residual hits). Reports in that new ZIP specify sampling, tools, poses and tolerances. Zero sampled hits is not proof of continuous motion or physical printing. The saved downstream continuation project remains separate.

## Audit of the supplied half-scale 4.5 mm field

The supplied file was traced to the correct half-scale run, rather than a filename mix-up. Its final neural field has about 16.10° direct-neural mean error, compared with 15.85° for its actual neural initializer. Piecewise-linear VTU errors agree closely, so interpolation is not the main cause of the ranking.

Its configured learning rate was 0.00001 for 125 epochs. Decay was configured for every 250 epochs, so no decay was scheduled during that run. The best logged held-out stress loss was at epoch 11 (0.06812); the final epoch 125 was worse (0.10339). This supports reviewing scheduling and checkpoint selection; it does not establish that decay alone would fix the result.

The half/full recipes also differed in effective scale: the half run used 1,080 FPS stress sources and SIREN frequency 3.082055, while the full run used 7,519 sources and frequency 6.16411. Those differences prevent treating the two runs as a controlled test of learning-rate scheduling alone.

MANIFEST.json records the source checkpoint hashes, verified coordinate mappings and field hashes. Existing inputs, weights and reference packages were preserved.

The comparison field VTUs contain geometry and `slicer_value` only. Select the included `A_half_FEA.vtu` as the source of stress arrays. Full diagnostic exports remain retained separately; this compact pack changes no geometry, scalar values or comparison results.
