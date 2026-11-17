"""Reuse the surface planner's geometry audit for feature-preserving slicing."""
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import numpy as np


@lru_cache(maxsize=1)
def audit_module():
    path = Path(__file__).resolve().parents[3]/'external_projected_pipeline/runtime/surface_remesh.py'
    spec = importlib.util.spec_from_file_location('_slicing_surface_remesh_audit', path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Surface remeshing audit is unavailable: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def remesh_surface(layer, targetlen=.25, *, maximum_deviation_mm=.005, iterations=10, feature_angle_deg=30.):
    from algorithms.utils.remesh import mlRemesh
    original = layer.triangulate()
    vertices = np.asarray(original.points, dtype=float)
    faces = original.faces.reshape(-1, 4)[:, 1:]
    checker = audit_module()
    checker.topology(vertices, faces)
    diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    if diagonal <= 0:
        raise ValueError('Cannot remesh a zero-size layer.')
    # MeshLab limits each local operation. Reserve most of the budget for
    # accumulation, then independently check the complete resulting geometry.
    local_deviation = maximum_deviation_mm/(2*iterations)
    result = mlRemesh(original.copy(deep=True), targetlen=targetlen, iterations=iterations,
        featuredeg=feature_angle_deg, checksurfdist=True,
        maxsurfdist=100*local_deviation/diagonal, reprojectflag=True)
    fallback = None
    try:
        if result is None or not result.n_cells:
            raise ValueError('Remeshing erased the layer.')
        report = checker.audit(vertices, faces, np.asarray(result.points, dtype=float),
                               result.faces.reshape(-1, 4)[:, 1:], maximum_deviation_mm)
    except ValueError as error:
        # Preserve difficult thin features by subdividing the source triangles,
        # with no collapsing, smoothing, edge swaps or vertex reprojection.
        fallback = str(error)
        result = mlRemesh(original.copy(deep=True), targetlen=targetlen, iterations=iterations,
            featuredeg=feature_angle_deg, checksurfdist=True, maxsurfdist=100*local_deviation/diagonal,
            collapseflag=False, swapflag=False, smoothflag=False, reprojectflag=False)
        if result is None or not result.n_cells:
            raise ValueError('Feature-preserving refinement erased a layer.')
        report = checker.audit(vertices, faces, np.asarray(result.points, dtype=float),
                               result.faces.reshape(-1, 4)[:, 1:], maximum_deviation_mm)
        print('[Interpolation remesh] Used source-preserving edge refinement: '+fallback, flush=True)
    report['refinement_only_fallback'] = fallback
    for key in original.field_data:
        result.field_data[key] = original.field_data[key].copy()
    result.field_data['remesh_method'] = ['feature_preserving_audited']
    result.field_data['remesh_target_edge_length'] = [targetlen]
    result.field_data['remesh_maximum_deviation_mm'] = [maximum_deviation_mm]
    result.field_data['remesh_audit'] = [json.dumps(report)]
    return result
