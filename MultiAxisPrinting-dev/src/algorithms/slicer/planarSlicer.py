"""Exact-spaced parallel sections of a closed surface or tetrahedral volume."""
from typing import Literal
import numpy as np
import pyvista as pv
from pydantic import BaseModel, ConfigDict, Field
from vtkmodules.vtkFiltersGeneral import vtkContourTriangulator

from algorithms.algorithmBase import AlgorithmBase
from utils.meshType import meshType


class PlanarSlicer(AlgorithmBase):
    class Parameters(BaseModel):
        model_config = ConfigDict(allow_inf_nan=False)
        layer_height_mm: float = Field(default=.4, gt=0, title='Layer spacing (mm)')
        first_layer_mm: float = Field(default=.2, gt=0, title='First offset (mm)',
            description='Measured along the chosen plane normal from the minimum model projection. No automatic platform placement.')
        axis: Literal['Z', 'X', 'Y', 'Custom'] = Field(default='Z', title='Plane normal')
        direction_x: float = Field(default=0., title='Custom normal X')
        direction_y: float = Field(default=0., title='Custom normal Y')
        direction_z: float = Field(default=1., title='Custom normal Z')
        max_layers: int = Field(default=5000, ge=1, le=100000, title='Maximum layers',
            json_schema_extra={'advanced': True})

    @classmethod
    def configure_dialog(cls, widget):
        def refresh(*_):
            custom = widget.param_root.child('axis').value() == 'Custom'
            for key in ('direction_x', 'direction_y', 'direction_z'):
                widget.param_root.child(key).setOpts(enabled=custom)
        widget.param_root.child('axis').sigValueChanged.connect(refresh)
        refresh()

    def run(self, params, **kwargs):
        source = kwargs['mesh'].pv_mesh
        if not isinstance(source, pv.DataSet) or not source.n_cells or not np.isfinite(source.points).all():
            raise ValueError('Select a finite, nonempty closed surface or volume.')
        surface = source.extract_surface(algorithm=None).triangulate().clean(tolerance=0., absolute=True)
        bad_edges = surface.extract_feature_edges(boundary_edges=True, non_manifold_edges=True,
                                                 feature_edges=False, manifold_edges=False)
        if not surface.faces.size or bad_edges.n_cells:
            raise ValueError('Planar slicing requires a closed manifold surface. Repair holes/non-manifold edges first.')
        if params.axis == 'Custom':
            normal = np.asarray([params.direction_x, params.direction_y, params.direction_z], dtype=float)
            scale = np.max(np.abs(normal))
            if scale == 0:
                raise ValueError('Custom plane normal must be nonzero.')
            normal /= scale
            normal /= np.linalg.norm(normal)
        else:
            normal = np.eye(3)[{'X': 0, 'Y': 1, 'Z': 2}[params.axis]]
        projection = np.asarray(surface.points, dtype=float) @ normal
        low, high = float(projection.min()), float(projection.max())
        first = low+params.first_layer_mm
        # Exclude the maximum face: it has no remaining volume above it and
        # a tangential surface cut does not define a regular material section.
        count = max(0, int(np.ceil((high-first)/params.layer_height_mm-1e-10)))
        if count == 0:
            raise ValueError('The first plane is outside the model. Reduce the first-plane offset.')
        if count > params.max_layers:
            raise ValueError(f'Requested {count} layers exceeds Maximum layers ({params.max_layers}).')
        # Consistent winding is needed for contours with holes.
        surface = surface.compute_normals(cell_normals=True, point_normals=False,
                                          consistent_normals=True, auto_orient_normals=True, inplace=False)
        tetrahedral = bool(isinstance(source, pv.UnstructuredGrid) and np.all(source.celltypes == pv.CellType.TETRA))
        result = pv.MultiBlock()
        levels = first+np.arange(count, dtype=float)*params.layer_height_mm
        for index, level in enumerate(levels):
            self.progress_changed.emit(int(100*index/count))
            section = (source if tetrahedral else surface).slice(
                normal=normal, origin=normal*level, generate_triangles=tetrahedral)
            if not section.n_cells:
                continue  # A gap between disconnected solids retains its index.
            if tetrahedral:
                # Volume cuts already contain the material polygons, including
                # holes. Avoid reconstructing these from many boundary loops.
                layer = section.triangulate().copy(deep=True)
            else:
                triangulator = vtkContourTriangulator()
                triangulator.SetInputData(section)
                triangulator.Update()
                if triangulator.GetTriangulationError():
                    raise ValueError(f'Could not fill planar contours on layer {index}; inspect the model at this height.')
                layer = pv.wrap(triangulator.GetOutput()).copy(deep=True)
            if not layer.faces.size:
                raise ValueError(f'No material triangles generated on layer {index}.')
            layer.clear_data()
            faces = layer.faces.reshape(-1, 4)[:, 1:].copy()
            cross = np.cross(layer.points[faces[:, 1]]-layer.points[faces[:, 0]],
                             layer.points[faces[:, 2]]-layer.points[faces[:, 0]])
            flip = cross @ normal < 0
            faces[flip] = faces[flip][:, [0, 2, 1]]
            layer.faces = np.column_stack((np.full(len(faces), 3), faces)).ravel()
            layer.cell_data['field_gradient'] = np.tile(normal, (layer.n_cells, 1))
            layer.field_data['layer_scalar'] = [level]
            layer.field_data['layer_height_mm'] = [params.layer_height_mm]
            layer.field_data['slicing_method'] = ['planar']
            result[f'{index}_C{index}_M_0'] = layer
        if not len(result):
            raise ValueError('No nonempty material sections were found.')
        result.field_data['slicing_method'] = ['planar']
        result.field_data['plane_normal'] = normal
        result.field_data['layer_height_mm'] = [params.layer_height_mm]
        result.field_data['first_plane_projection_mm'] = [first]
        from utils.layerHeight import stamp_layer_height
        stamp_layer_height(result, params.layer_height_mm, 'Exact planar spacing; first-plane offset is separate')
        # Automatic fixed-axis planning currently assumes Z-up.
        if np.allclose(normal, [0., 0., 1.], atol=1e-12, rtol=0):
            result.field_data['generator_axes'] = [3]
            for layer in result:
                layer.field_data['generator_axes'] = [3]
        self.progress_changed.emit(100)
        print(f'[Planar Slicer] {len(result)} sections; spacing={params.layer_height_mm:g} mm, '
              f'first projection={first:g} mm. Source surface retained without remeshing.', flush=True)
        return result

    @classmethod
    def name(cls): return 'PlanarSlicer'
    @classmethod
    def introduction(cls): return 'Slice a closed model into parallel planar layers at explicit physical spacing, without training or tetrahedral meshing.'
    @classmethod
    def help(cls):
        return ('Choose Z, X, Y or a custom plane normal. Planes start at the minimum model projection plus First plane above model minimum, '
                'then advance by exactly Layer spacing. The maximum tangent face is excluded. '
                'Sections are filled while retaining holes and separate material islands. The input surface is not remeshed or smoothed. '
                'The offset is relative to the model, not the printer platform. Non-Z normals need an explicitly chosen compatible downstream planning frame. '
                'No collision, support or machine-motion checks run here.')
    @classmethod
    def inputMeshTypes(cls): return [meshType.POLY, meshType.TETRA, meshType.MIXED]
    @classmethod
    def inputFieldTypes(cls): return None
