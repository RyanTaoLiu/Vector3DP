"""Fine, audited layer extraction for a two-guide scalar field."""
import numpy as np
import pyvista as pv
from typing import Literal
from pydantic import Field

from algorithms.slicer.slicer import Slicer
from utils.meshType import MESH_INPUT, meshType


class InterpolationSlicer(Slicer):
    class Parameters(Slicer.Parameters):
        sliceThickness: float = Field(default=.8, gt=0, allow_inf_nan=False,
            title='Approx. gap (mm)', description='Estimated layer spacing; local physical heights can vary.')
        sliceOffset: float = Field(default=0., title='Scalar offset (unused)', json_schema_extra={'advanced': True})
        targetEdgeLength: float = Field(default=.25, gt=0, allow_inf_nan=False,
            title='Edge size (mm)',
            description='Fine tessellation of the extracted layers; does not refine the input volume field.',
            json_schema_extra={'advanced': False})
        remeshMethod: Literal['Legacy collapse + remesh', 'Feature-preserving'] = Field(
            default='Feature-preserving', title='Layer remeshing method', json_schema_extra={'advanced': True})
        needRemesh: bool = Field(default=True, title='Remesh layers', json_schema_extra={'advanced': False})
        remeshDeviation: float = Field(default=.005, gt=0, allow_inf_nan=False,
            title='Deviation (mm)', json_schema_extra={'advanced': False},
            description='Sampled surface and boundary displacement limit in millimetres. Topology changes also stop extraction.')
        supportClipMesh: MESH_INPUT | None = Field(default=None, title='Support clipping model',
            json_schema_extra={'mesh_type': meshType.TETRA, 'optional': True, 'advanced': True})
        supportSkeleton: MESH_INPUT | None = Field(default=None, title='Support skeleton',
            json_schema_extra={'mesh_type': meshType.SUPPORT_SKELETON, 'optional': True, 'advanced': True})
        supportRadius: float = Field(default=1.6, ge=0., allow_inf_nan=False, title='Support radius (mm)',
            json_schema_extra={'advanced': True})
        max_layers: int = Field(default=5000, ge=1, le=100000, title='Maximum layers',
            json_schema_extra={'advanced': True})

    def _contour_levels(self, slice_num):
        # Sample at interval centres. Extreme levels can coincide with an
        # entire guide boundary and produce zero-area contour triangles.
        intervals = max(1, slice_num-1)
        if intervals > self._maximum_layers:
            raise ValueError(f'Requested {intervals} layers exceeds Maximum layers ({self._maximum_layers}).')
        return (np.arange(intervals, dtype=float)+.5)/intervals

    def split_polydata_by_scalar(self, *args, **kwargs):
        layers = super().split_polydata_by_scalar(*args, **kwargs)
        for key, layer in list(layers.items()):
            faces = layer.faces.reshape(-1, 4)[:, 1:]
            cross = np.cross(layer.points[faces[:, 1]]-layer.points[faces[:, 0]],
                             layer.points[faces[:, 2]]-layer.points[faces[:, 0]])
            keep = np.any(cross != 0., axis=1)
            if not np.any(keep):
                del layers[key]
                continue
            # A contour through existing volume vertices can emit coincident
            # points and exactly zero-area faces. Remove only these artifacts;
            # there is no positive merge tolerance or small-feature cutoff.
            clean = pv.PolyData(layer.points.copy(),
                np.column_stack((np.full(int(keep.sum()), 3), faces[keep])).ravel())
            for name in layer.point_data:
                clean.point_data[name] = layer.point_data[name].copy()
            clean = clean.clean(tolerance=0., absolute=True, lines_to_points=False,
                                polys_to_lines=False, strips_to_polys=False)
            clean.field_data['contour_zero_area_faces_removed'] = [int((~keep).sum())]
            layers[key] = clean
        return layers

    def run(self, params, **kwargs):
        self._maximum_layers = params.max_layers
        source = kwargs['mesh'].pv_mesh
        scalar_name = kwargs['field_name']
        if scalar_name not in source.point_data:
            raise ValueError('Select a point scalar field generated from the guide surfaces.')
        values = np.asarray(source.point_data[scalar_name], dtype=float)
        if values.shape != (source.n_points,) or not np.isfinite(values).all() or np.ptp(values) <= 1e-12:
            raise ValueError('Select a finite, varying point scalar field.')
        if params.sliceOffset != 0:
            raise ValueError('Scalar offset is not supported for guide interpolation. Keep it at 0 and edit the guide surfaces instead.')
        if set(source.celltypes) != {pv.CellType.TETRA}:
            raise ValueError('Interpolation layer extraction requires first-order tetrahedra.')
        tetrahedra = source.cells_dict[pv.CellType.TETRA]
        positions = np.asarray(source.points, dtype=float)[tetrahedra]
        matrices = positions[:, 1:]-positions[:, :1]
        differences = values[tetrahedra[:, 1:]]-values[tetrahedra[:, :1]]
        try:
            gradients = np.linalg.solve(matrices, differences[..., None])[..., 0]
        except np.linalg.LinAlgError as error:
            raise ValueError('Degenerate tetrahedra prevent field-gradient evaluation. Repair the volume mesh.') from error
        result = super().run(params, **kwargs)
        collections = result.values() if isinstance(result, dict) else (result,)
        for collection in collections:
            collection.field_data['slicing_method'] = ['guide_interpolation']
            for layer in collection:
                faces = layer.faces.reshape(-1, 4)[:, 1:]
                centers = np.asarray(layer.points, dtype=float)[faces].mean(axis=1)
                cell_ids = np.asarray(source.find_closest_cell(centers))
                layer.cell_data['field_gradient'] = gradients[cell_ids]
                if not np.isfinite(layer.cell_data['field_gradient']).all() or np.any(np.linalg.norm(gradients[cell_ids], axis=1) <= 1e-12):
                    raise ValueError('An extracted layer has undefined field normals. Refine the volume or revise the guide surfaces.')
                layer.field_data['slicing_method'] = ['guide_interpolation']
        print('[Interpolation Slicer] Fine layer remeshing does not add missing field detail. '
              'Refine the source tetrahedral mesh when small model or guide features are under-resolved.', flush=True)
        return result

    @classmethod
    def name(cls): return 'InterpolationSlicer'
    @classmethod
    def introduction(cls):
        return 'Extract curved layers from a guide field, with controls for layer edge size and geometric deviation.'
    @classmethod
    def help(cls):
        return ('Generate an interpolated scalar field from bottom/top guides first. Select that volume and point scalar here. '
                'Default layer edge length is 0.25 mm and maximum sampled remesh deviation is 0.005 mm. '
                'Remeshing retains component counts, hole/boundary-loop counts, Euler characteristic and normal orientation, '
                'and checks boundary and surface samples in both directions. Failures stop the run. '
                'These are sampled checks, not a continuous Hausdorff guarantee. '
                'Layer spacing uses the existing extractor estimate and can vary locally; inspect normal heights. '
                'Levels lie at scalar-interval centres inside the guide range, avoiding degenerate extrema. '
                'Refining extracted triangles cannot recover details absent from the input surface or tetrahedral field. '
                'This action does not certify support, collision clearance or machine motion.')
