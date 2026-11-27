# 3-Axis Layer Collision Detection Design

## Goal

Implement collision detection for slicer-generated layers in the 3-axis case. The nozzle stays aligned to the global Z axis, is placed at sampled points on each current layer, and is checked against layers printed earlier.

## Scope

- Input layers are the `pv.MultiBlock` returned by `Slicer.run()`.
- Each block name may include the slicer convention `*_C<layer>_*`; blocks with the same `C` index belong to the same layer.
- The first implementation is fixed-Z only. It does not rotate the nozzle toward local layer normals.
- The nozzle comes from the secondary mesh input (`mesh1`) and may also be approximated by a generated cone in helper code.

## Algorithm

1. Convert the `MultiBlock` into an ordered mapping from layer index to merged `PolyData`.
2. Accumulate `previous_all_layers` while iterating from lower layer index to higher layer index.
3. For each current layer, sample triangle face centers by default.
4. Place the nozzle at each sample point with a fixed orientation:
   - nozzle local axis defaults to `+Z`
   - translation is `sample + axis * nozzleTipOffset`
   - no local-normal alignment is applied
5. Use FCL to collide the transformed nozzle with the accumulated previous layers.
6. Return a dictionary containing collision layer geometry, collision sample points, placed nozzle meshes, and previous-layer geometry for visualization.

## Parameters

- `sampleMode`: initially `face_centers`
- `sampleStride`: positive integer stride for downsampling samples
- `maxCollisions`: stop collection after this many collisions when greater than zero
- `nozzleTipOffset`: distance from the sampled point to the nozzle reference point along the fixed axis
- `nozzleAxisDirection`: `+Z` or `-Z`
- `useRemesh`: optional pre-processing toggle for the current layer

## Testing

Tests should cover pure geometry preparation without requiring an FCL installation:

- slicer-style `MultiBlock` names are grouped and sorted numerically
- fixed-Z transforms preserve identity rotation for `+Z`
- sample stride returns expected face-center points

Integration with FCL remains in the algorithm path and can be tested in an environment where `python-fcl` is installed.
