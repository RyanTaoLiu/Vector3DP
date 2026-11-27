"""A distance-ratio slicing field between two user-selected guide surfaces."""
import numpy as np
import pyvista as pv
from pydantic import BaseModel, ConfigDict, Field

from algorithms.algorithmBase import AlgorithmBase
from utils.fieldProvenance import PROVENANCE_KEYS
from utils.meshType import MESH_INPUT, meshType


def guide_surface(value, label):
    mesh = getattr(value, 'pv_mesh', value)
    if not isinstance(mesh, pv.DataSet) or not mesh.n_cells:
        raise ValueError(f'Select a nonempty {label} guide surface.')
    surface = mesh.extract_surface(algorithm=None).triangulate()
    if not surface.faces.size or not np.isfinite(surface.points).all():
        raise ValueError(f'The {label} guide must contain finite surface triangles.')
    vertices = np.asarray(surface.points, dtype=float)
    faces = surface.faces.reshape(-1, 4)[:, 1:]
    areas = np.linalg.norm(np.cross(vertices[faces[:, 1]]-vertices[faces[:, 0]],
                                    vertices[faces[:, 2]]-vertices[faces[:, 0]]), axis=1)
    if np.any(areas <= 0):
        raise ValueError(f'The {label} guide contains degenerate triangles.')
    return surface


class InterpolationField(AlgorithmBase):
    class Parameters(BaseModel):
        model_config = ConfigDict(allow_inf_nan=False)
        bottom_guide: MESH_INPUT = Field(default='', title='Bottom guide',
            json_schema_extra={'mesh_type': meshType.POLY, 'optional': False},
            description='Open or closed triangle surface assigned scalar 0. Import a separate guide mesh first.')
        top_guide: MESH_INPUT = Field(default='', title='Top guide',
            json_schema_extra={'mesh_type': meshType.POLY, 'optional': False},
            description='Open or closed triangle surface assigned scalar 1. Guides should span the intended slicing region.')
        field_name: str = Field(default='slicer_value', min_length=1, title='Scalar field name')
        guide_tolerance_mm: float = Field(default=.001, gt=0, title='Guide coincidence tolerance (mm)',
            json_schema_extra={'advanced': True},
            description='Reject coincident/intersecting guides and volume vertices close to both guides. This is not a remeshing allowance.')

    def run(self, params, **kwargs):
        mesh = kwargs['mesh'].pv_mesh
        if not isinstance(mesh, pv.UnstructuredGrid) or not mesh.n_cells or set(mesh.celltypes) != {pv.CellType.TETRA}:
            raise ValueError('Select a first-order tetrahedral volume mesh. Generate it with TetGen first.')
        if not np.isfinite(mesh.points).all() or not params.field_name.strip():
            raise ValueError('Volume coordinates must be finite and the field name must be nonempty.')
        bottom = guide_surface(params.bottom_guide, 'bottom')
        top = guide_surface(params.top_guide, 'top')
        tolerance = float(params.guide_tolerance_mm)
        # A vertex test catches shared/near-coincident guides; collision also
        # catches intersections through triangle interiors without shared vertices.
        for source, target in ((bottom, top), (top, bottom)):
            _, closest = target.find_closest_cell(source.points, return_closest_point=True)
            if np.any(np.linalg.norm(source.points-closest, axis=1) <= tolerance):
                raise ValueError('Bottom and top guides coincide, touch or intersect within the guide tolerance.')
        _, contacts = bottom.collision(top, contact_mode=0)
        if contacts:
            raise ValueError('Bottom and top guides intersect. Supply two separated guide surfaces.')
        distances = []
        for surface in (bottom, top):
            _, closest = surface.find_closest_cell(mesh.points, return_closest_point=True)
            distances.append(np.linalg.norm(np.asarray(mesh.points, dtype=float)-closest, axis=1))
        lower, upper = distances
        if np.any((lower <= tolerance) & (upper <= tolerance)):
            raise ValueError('A volume vertex is close to both guides; reduce the tolerance or separate the guides.')
        values = lower/(lower+upper)
        if not np.isfinite(values).all() or np.ptp(values) <= 1e-12:
            raise ValueError('The guides do not define a varying field on this volume.')
        result = mesh.copy(deep=True)
        # This is a newly constructed field, not a continuation of an imported job.
        for key in PROVENANCE_KEYS:
            if key in result.field_data:
                del result.field_data[key]
        result.point_data[params.field_name] = values
        result.set_active_scalars(params.field_name, preference='point')
        result.field_data['slicing_field_method'] = ['two_guide_distance_ratio']
        result.field_data['interpolation_formula'] = ['distance(bottom) / (distance(bottom) + distance(top))']
        result.field_data['interpolation_guide_tolerance_mm'] = [tolerance]
        print('[Interpolation] Field generated. Extract interpolation-field layers next. '
              'Scalar increments are not uniform physical layer heights; inspect the layers and their spacing.', flush=True)
        return result

    @classmethod
    def name(cls): return 'InterpolationField'
    @classmethod
    def introduction(cls):
        return 'Generate a curved slicing field between bottom (0) and top (1) guide surfaces, without neural training.'
    @classmethod
    def help(cls):
        return ('Import the model and two separate guide surfaces in the same coordinates. '
                'Generate a tetrahedral model if needed, then select the bottom and top guides here. '
                'The field is d_bottom/(d_bottom+d_top), using unsigned Euclidean distances to triangles. '
                'Open guides are supported; extend them across the intended region to avoid edge effects. '
                'The tetrahedral mesh samples this field, so refine the volume near small features as needed. '
                'Next use Extract interpolation-field layers. Its approximate spacing is not a guaranteed local height. '
                'This geometric construction does not optimize support, stress, collision or tool motion.')
    @classmethod
    def inputMeshTypes(cls): return meshType.TETRA
    @classmethod
    def inputFieldTypes(cls): return None
