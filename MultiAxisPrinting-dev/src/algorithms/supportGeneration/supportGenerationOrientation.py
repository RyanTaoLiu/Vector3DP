from __future__ import annotations

from typing import TYPE_CHECKING

from algorithms.algorithmBase import AlgorithmBase
from pydantic import BaseModel, Field
from utils.lazyImports import require
from utils.meshType import meshType

if TYPE_CHECKING:
    import numpy as np
    import pyvista as pv


class SupportGenerationOrientation(AlgorithmBase):
    class Parameters(BaseModel):
        zOffsetRatio: float = Field(
            title="ZOffsetRatio",
            default=0.15,
            ge=0.0,
            le=1.0,
        )

    def lazyimport(self):
        require(globals(), np="numpy")
        require(globals(), pv="pyvista")
        require(globals(), tetraOperator="algorithms.tools.tetraOperator:tetraOperator")

    def _validate_tetrahedral_mesh(self, mesh):
        if not isinstance(mesh, pv.UnstructuredGrid):
            raise TypeError(
                "Support Generation Orientation expects a tetrahedral UnstructuredGrid."
            )
        if mesh.n_cells == 0:
            raise ValueError("The tetrahedral mesh is empty.")

        celltypes = np.asarray(mesh.celltypes)
        if not np.all(celltypes == pv.CellType.TETRA):
            raise ValueError("Support Generation Orientation only supports tetrahedral cells.")

    def _resolve_point_scalar(self, mesh, field_name):
        if field_name not in mesh.point_data:
            raise KeyError(f"Point scalar field '{field_name}' not found on mesh.")

        scalar = np.asarray(mesh.point_data[field_name], dtype=float)
        if scalar.ndim != 1:
            raise ValueError(f"Point scalar field '{field_name}' must be one-dimensional.")
        if scalar.shape[0] != mesh.n_points:
            raise ValueError("Point scalar field length does not match mesh points.")
        if not np.all(np.isfinite(scalar)):
            raise ValueError("Point scalar field contains non-finite values.")
        return scalar

    def _ensure_finite_array(self, value, message):
        array = np.asarray(value, dtype=float)
        if not np.all(np.isfinite(array)):
            raise ValueError(message)
        return array

    def _build_boundary_face_owner_map(self, mesh, boundary_surface):
        cells = np.asarray(mesh.cells).reshape(-1, 5)[:, 1:]
        face_counts: dict[tuple[int, int, int], int] = {}
        face_owner_map: dict[tuple[int, int, int], int] = {}

        for cell_id, tet in enumerate(cells):
            faces = (
                (tet[0], tet[1], tet[2]),
                (tet[0], tet[1], tet[3]),
                (tet[0], tet[2], tet[3]),
                (tet[1], tet[2], tet[3]),
            )
            for face in faces:
                key = tuple(sorted(int(idx) for idx in face))
                face_counts[key] = face_counts.get(key, 0) + 1
                face_owner_map.setdefault(key, cell_id)

        if not hasattr(boundary_surface, "faces"):
            raise TypeError("Boundary surface must provide triangle faces.")

        mesh_points = self._ensure_finite_array(
            mesh.points,
            "Mesh points contain non-finite values.",
        )
        boundary_points = self._ensure_finite_array(
            boundary_surface.points,
            "Boundary surface contains non-finite coordinates.",
        )
        coordinate_to_mesh_ids: dict[tuple[float, float, float], list[int]] = {}
        for point_id, point in enumerate(mesh_points):
            coordinate_to_mesh_ids.setdefault(tuple(np.round(point, 12)), []).append(point_id)

        boundary_point_ids = np.full(boundary_points.shape[0], -1, dtype=np.int64)
        for boundary_point_id, point in enumerate(boundary_points):
            key = tuple(np.round(point, 12))
            matching_ids = coordinate_to_mesh_ids.get(key, [])
            if len(matching_ids) != 1:
                raise ValueError(
                    "Boundary surface point does not map to exactly one tetra mesh point."
                )
            boundary_point_ids[boundary_point_id] = matching_ids[0]

        boundary_faces = np.asarray(boundary_surface.faces, dtype=np.int64).reshape(-1, 4)[:, 1:]
        boundary_owner_map: dict[tuple[int, int, int], int] = {}

        for face in boundary_faces:
            key = tuple(sorted(int(idx) for idx in boundary_point_ids[face]))
            if face_counts.get(key, 0) != 1 or key not in face_owner_map:
                raise ValueError(
                    "Boundary triangle does not map to exactly one owning tetrahedron."
                )
            boundary_owner_map[key] = face_owner_map[key]

        return boundary_owner_map

    def _classify_inward_gradients(self, normals, gradients):
        normals = self._ensure_finite_array(normals, "Boundary normals contain non-finite values.")
        gradients = self._ensure_finite_array(
            gradients,
            "Boundary gradients contain non-finite values.",
        )
        if normals.shape != gradients.shape:
            raise ValueError("Normals and gradients must have matching shapes.")

        dot = np.einsum("ij,ij->i", normals, gradients)
        if not np.all(np.isfinite(dot)):
            raise ValueError("Boundary normal/gradient classification produced non-finite values.")
        return dot < 0.0

    def _average_inward_direction(self, inward_gradients):
        inward_gradients = self._ensure_finite_array(
            inward_gradients,
            "Inward gradients contain non-finite values.",
        )
        if inward_gradients.ndim != 2 or inward_gradients.shape[1] != 3:
            raise ValueError("Inward gradients must have shape (N, 3).")
        if inward_gradients.shape[0] == 0:
            raise ValueError("At least one inward gradient is required.")

        lengths = np.linalg.norm(inward_gradients, axis=1)
        nonzero = lengths > 1e-12
        if not np.any(nonzero):
            raise ValueError("At least one inward gradient must have non-zero magnitude.")
        # This is a directional placement estimate.  Normalize each tetrahedral
        # gradient before averaging so a steep scalar region cannot outweigh
        # many equally relevant boundary directions.
        unit_gradients = inward_gradients[nonzero] / lengths[nonzero, None]
        averaged = unit_gradients.mean(axis=0)
        if not np.all(np.isfinite(averaged)):
            raise ValueError("Inward average direction contains non-finite values.")
        averaged_norm = np.linalg.norm(averaged)
        if averaged_norm < 1e-12:
            raise ValueError("Unable to determine a stable inward average direction.")
        direction = averaged / averaged_norm
        if not np.all(np.isfinite(direction)):
            raise ValueError("Normalized inward average direction contains non-finite values.")
        return direction

    def _rotation_to_positive_z(self, direction):
        direction = self._ensure_finite_array(
            direction,
            "Inward average direction contains non-finite values.",
        )
        norm = np.linalg.norm(direction)
        if norm < 1e-12:
            raise ValueError("Direction vector must be non-zero.")

        unit = direction / norm
        z_axis = np.asarray([0.0, 0.0, 1.0], dtype=float)
        dot = float(np.clip(np.dot(unit, z_axis), -1.0, 1.0))
        if not np.isfinite(dot):
            raise ValueError("Rotation alignment produced a non-finite dot product.")

        if np.isclose(dot, 1.0):
            return np.asarray([1.0, 0.0, 0.0], dtype=float), 0.0
        if np.isclose(dot, -1.0):
            return np.asarray([1.0, 0.0, 0.0], dtype=float), 180.0

        axis = np.cross(unit, z_axis)
        axis_norm = np.linalg.norm(axis)
        if axis_norm < 1e-12:
            return np.asarray([1.0, 0.0, 0.0], dtype=float), 0.0

        axis = axis / axis_norm
        angle = float(np.degrees(np.arccos(dot)))
        if not np.all(np.isfinite(axis)):
            raise ValueError("Rotation axis contains non-finite values.")
        if not np.isfinite(angle):
            raise ValueError("Rotation angle contains non-finite values.")
        return axis, angle

    def _rotate_vector_about_axis(self, vector, axis, angle_deg):
        vector = np.asarray(vector, dtype=float)
        axis = np.asarray(axis, dtype=float)
        axis_norm = np.linalg.norm(axis)
        if axis_norm < 1e-12:
            return vector.copy()

        axis = axis / axis_norm
        angle = np.deg2rad(angle_deg)
        cos_theta = np.cos(angle)
        sin_theta = np.sin(angle)

        return (
            vector * cos_theta
            + np.cross(axis, vector) * sin_theta
            + axis * np.dot(axis, vector) * (1.0 - cos_theta)
        )

    def rotate_vector(self, vector, axis, angle_deg):
        return self._rotate_vector_about_axis(vector, axis, angle_deg)

    def _rotate_mesh_about_center(self, mesh, axis, angle_deg):
        rotated = mesh.copy(deep=True)
        center = np.asarray(rotated.center, dtype=float)
        rotated.translate(-center, inplace=True)
        rotated.rotate_vector(axis, angle_deg, point=(0.0, 0.0, 0.0), inplace=True)
        rotated.translate(center, inplace=True)
        if not np.all(np.isfinite(rotated.points)):
            raise ValueError("Rotated mesh contains non-finite coordinates.")
        return rotated

    def _rotate_and_offset_mesh(self, mesh, axis, angle_deg=None):
        if angle_deg is None:
            axis, angle_deg = self._rotation_to_positive_z(axis)
        rotated = self._rotate_mesh_about_center(mesh, axis, angle_deg)

        z_height = float(rotated.bounds[5] - rotated.bounds[4])
        z_offset = z_height * float(self.params.zOffsetRatio)
        if not np.isfinite(z_offset):
            raise ValueError("Computed z offset contains non-finite values.")
        if abs(z_offset) > 0.0:
            rotated.translate([0.0, 0.0, z_offset], inplace=True)

        if not np.all(np.isfinite(rotated.points)):
            raise ValueError("Offset mesh contains non-finite coordinates.")
        return rotated

    def run(self, params: Parameters, **kwargs):
        self.params = params
        mesh_item = kwargs["mesh"]
        mesh = mesh_item.pv_mesh
        field_name = kwargs["field_name"]

        self._validate_tetrahedral_mesh(mesh)
        self._resolve_point_scalar(mesh, field_name)

        gradient = tetraOperator.compute_cell_gradient(mesh, field_name)
        if not np.all(np.isfinite(gradient)):
            raise ValueError("Tetrahedral gradients contain non-finite values.")
        boundary_surface = mesh.extract_surface(algorithm=None, pass_pointid=False, pass_cellid=False)
        if not np.all(np.isfinite(np.asarray(boundary_surface.points, dtype=float))):
            raise ValueError("Boundary surface contains non-finite coordinates.")
        boundary_face_owner_map = self._build_boundary_face_owner_map(
            mesh,
            boundary_surface,
        )

        cells = np.asarray(mesh.cells).reshape(-1, 5)[:, 1:]
        points = np.asarray(mesh.points, dtype=float)

        boundary_normals = []
        boundary_gradients = []
        for face, cell_id in boundary_face_owner_map.items():
            face_idx = np.asarray(face, dtype=int)
            face_points = points[face_idx]
            face_center = face_points.mean(axis=0)
            cell_points = points[cells[cell_id]]
            cell_center = cell_points.mean(axis=0)

            normal = np.cross(face_points[1] - face_points[0], face_points[2] - face_points[0])
            normal_norm = np.linalg.norm(normal)
            if normal_norm < 1e-12:
                continue
            normal = normal / normal_norm
            if not np.all(np.isfinite(normal)):
                raise ValueError("Boundary normal contains non-finite values.")
            if np.dot(normal, cell_center - face_center) > 0.0:
                normal = -normal

            boundary_normals.append(normal)
            boundary_gradients.append(gradient[cell_id])

        if boundary_gradients:
            boundary_normals = self._ensure_finite_array(
                boundary_normals,
                "Boundary normals contain non-finite values.",
            )
            boundary_gradients = self._ensure_finite_array(
                boundary_gradients,
                "Boundary gradients contain non-finite values.",
            )
            inward_mask = self._classify_inward_gradients(boundary_normals, boundary_gradients)
            inward_gradients = boundary_gradients[inward_mask]
        else:
            raise ValueError("No boundary gradients were collected from the boundary surface.")

        if inward_gradients.shape[0] == 0:
            raise ValueError("No inward-pointing boundary gradients were found.")

        inward_average = self._average_inward_direction(inward_gradients)
        rotation_axis, rotation_angle = self._rotation_to_positive_z(inward_average)
        if not np.all(np.isfinite(rotation_axis)):
            raise ValueError("Rotation axis contains non-finite values.")
        if not np.isfinite(rotation_angle):
            raise ValueError("Rotation angle contains non-finite values.")
        oriented_mesh = self._rotate_and_offset_mesh(mesh, rotation_axis, rotation_angle)
        rotated_gradient = tetraOperator.compute_cell_gradient(
            oriented_mesh,
            field_name,
            useCache=False,
            saveCache=True,
        )
        z_offset = float(oriented_mesh.bounds[5] - oriented_mesh.bounds[4]) * float(params.zOffsetRatio)
        if not np.isfinite(z_offset):
            raise ValueError("Orientation z offset contains non-finite values.")
        if not np.all(np.isfinite(oriented_mesh.points)):
            raise ValueError("Oriented mesh contains non-finite coordinates.")
        if not np.all(np.isfinite(rotated_gradient)):
            raise ValueError("Recomputed oriented gradients contain non-finite values.")

        result = oriented_mesh.copy(deep=True)
        result.cell_data[f"_gradient_{field_name}"] = rotated_gradient
        result.field_data["orientation_inward_average"] = np.asarray(inward_average, dtype=float)
        result.field_data["orientation_rotation_axis"] = np.asarray(rotation_axis, dtype=float)
        result.field_data["orientation_rotation_angle_deg"] = np.asarray([rotation_angle], dtype=float)
        result.field_data["orientation_z_offset"] = np.asarray([z_offset], dtype=float)
        result.field_data["orientation_source_scalar"] = np.asarray([field_name], dtype="U")
        if not np.all(np.isfinite(result.field_data["orientation_inward_average"])):
            raise ValueError("Stored inward average metadata contains non-finite values.")
        if not np.all(np.isfinite(result.field_data["orientation_rotation_axis"])):
            raise ValueError("Stored rotation axis metadata contains non-finite values.")
        if not np.all(np.isfinite(result.field_data["orientation_rotation_angle_deg"])):
            raise ValueError("Stored rotation angle metadata contains non-finite values.")
        if not np.all(np.isfinite(result.field_data["orientation_z_offset"])):
            raise ValueError("Stored z offset metadata contains non-finite values.")
        return result

    @classmethod
    def name(cls):
        return "Support Generation Orientation"

    @classmethod
    def introduction(cls):
        return "Infer and apply a preferred support-generation orientation."

    @classmethod
    def help(cls):
        return ("Post-process the generated tetrahedral model field: select that model and its slicer_value point scalar. "
                "The estimate aligns the average inward-facing field-gradient direction with platform +Z. "
                "Generate support fields, trees and layers from the resulting pose; previously generated outputs do not move with it. "
                "Changing a validated fixed-axis pose requires renewed collision checks. This estimate is not a collision-placement optimizer.")

    @classmethod
    def inputMeshTypes(cls):
        return meshType.TETRA

    @classmethod
    def inputFieldTypes(cls):
        return "point_scalar"
