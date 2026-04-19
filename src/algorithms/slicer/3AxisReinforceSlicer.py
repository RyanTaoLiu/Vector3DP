from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from algorithms.algorithmBase import AlgorithmBase
from algorithms.tools.tetraOperator import tetraOperator
from utils.lazyImports import require
from utils.meshType import meshType

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import numpy as np
    import pyvista as pv


class threeAxisReinforceSlicer(AlgorithmBase):
    class Parameters(BaseModel):
        directionMode: Literal["Auto", "Specified"] = Field(
            default="Auto",
            title="DirectionMode",
            description="Choose Auto to optimize from stress, or Specified to reconstruct from a user direction.",
        )
        nozzleDirectionX: float = Field(
            default=0.0,
            title="NozzleDirectionX",
            description="X component of the user-specified nozzle direction when DirectionMode is Specified.",
        )
        nozzleDirectionY: float = Field(
            default=0.0,
            title="NozzleDirectionY",
            description="Y component of the user-specified nozzle direction when DirectionMode is Specified.",
        )
        nozzleDirectionZ: float = Field(
            default=1.0,
            title="NozzleDirectionZ",
            description="Z component of the user-specified nozzle direction when DirectionMode is Specified.",
        )
        nozzleApexAngleDeg: float = Field(
            default=30.0,
            ge=1.0,
            le=89.0,
            title="NozzleApexAngleDeg",
            description="Maximum allowed angle between the layer normal and +Z.",
        )
        maxStressClipPercent: float = Field(
            default=10.0,
            ge=1.0,
            le=100.0,
            title="MaxStressClipPercent",
            description="Clip stress magnitude at this percentage of the global maximum before weighting.",
        )
        globalSmoothWeight: float = Field(
            default=0.35,
            ge=0.0,
            le=1.0,
            title="GlobalSmoothWeight",
            description="Blend weight for a global printable reference direction in Auto mode.",
        )
        iterationCount: int = Field(
            default=20,
            ge=1,
            le=200,
            title="IterationCount",
            description="Number of progressive optimization iterations.",
        )
        iterationStepAngleDeg: float = Field(
            default=5.0,
            ge=0.1,
            le=45.0,
            title="IterationStepAngleDeg",
            description="Maximum rotation angle per iteration.",
        )
        smoothingWeight: float = Field(
            default=0.15,
            ge=0.0,
            le=1.0,
            title="SmoothingWeight",
            description="Neighbor smoothing weight applied to the direction field each iteration.",
        )
        minActiveStressWeight: float = Field(
            default=0.05,
            ge=0.0,
            le=1.0,
            title="MinActiveStressWeight",
            description="Ignore very small normalized stress weights below this value.",
        )

    def lazyimport(self):
        require(globals(), np='numpy')
        require(globals(), pv='pyvista')

    def __init__(self, parent=None):
        super().__init__(parent)

    def _normalize_vectors(self, vectors, fallback=None):
        vectors = np.asarray(vectors, dtype=float)
        normalized = vectors.copy()
        norms = np.linalg.norm(normalized, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-12
        normalized[valid] /= norms[valid]

        if fallback is None:
            fallback = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=float), (vectors.shape[0], 1))
        else:
            fallback = np.asarray(fallback, dtype=float)
            if fallback.ndim == 1:
                fallback = np.tile(fallback[None, :], (vectors.shape[0], 1))
            fallback = fallback.copy()
            fallback_norm = np.linalg.norm(fallback, axis=1, keepdims=True)
            valid_fallback = fallback_norm[:, 0] > 1e-12
            fallback[valid_fallback] /= fallback_norm[valid_fallback]
            fallback[~valid_fallback] = np.array([0.0, 0.0, 1.0], dtype=float)

        normalized[~valid] = fallback[~valid]
        return normalized

    def _validate_non_degenerate_vectors(self, vectors, field_name: str, tolerance: float = 1e-12):
        vectors = np.asarray(vectors, dtype=float)
        if not np.all(np.isfinite(vectors)):
            raise ValueError(f"{field_name} contains non-finite values.")

        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms <= tolerance):
            raise ValueError(f"{field_name} contains degenerate zero or near-zero vectors.")

    def _prepare_point_stress_field(self, mesh, field_name: str):
        if field_name in mesh.point_data:
            vectors = np.asarray(mesh.point_data[field_name], dtype=float)
        elif field_name in mesh.cell_data:
            point_mesh = mesh.cell_data_to_point_data()
            vectors = np.asarray(point_mesh.point_data[field_name], dtype=float)
        else:
            available = list(mesh.point_data.keys()) + list(mesh.cell_data.keys())
            raise KeyError(f"Field '{field_name}' not found on mesh. Available fields: {available}")

        if vectors.ndim != 2 or vectors.shape[1] != 3:
            raise ValueError(
                f"3-Axis Reinforce Scalar Field expects a 3-component principal stress direction field, got shape {vectors.shape}."
            )
        if vectors.shape[0] != mesh.n_points:
            raise ValueError(
                f"Converted stress field has {vectors.shape[0]} entries, expected {mesh.n_points} point vectors."
            )
        if not np.all(np.isfinite(vectors)):
            raise ValueError("Selected stress field must contain only finite values.")
        return vectors

    def _compute_stress_direction_and_weight(self, stress_vectors, clip_percent: float):
        stress_norm = np.linalg.norm(stress_vectors, axis=1)
        stress_max = float(stress_norm.max()) if stress_norm.size else 0.0
        if stress_max <= 1e-12:
            zero = np.zeros_like(stress_vectors)
            return zero, np.zeros(stress_vectors.shape[0], dtype=float), 0.0

        clip_value = max(stress_max * clip_percent / 100.0, 1e-12)
        clipped_norm = np.minimum(stress_norm, clip_value)
        stress_weight = clipped_norm / clip_value

        stress_direction = np.zeros_like(stress_vectors)
        valid = stress_norm > 1e-12
        stress_direction[valid] = stress_vectors[valid] / stress_norm[valid, None]
        return stress_direction, stress_weight, clip_value

    def _normalize_single_vector(self, vector, fallback=None):
        vector = np.asarray(vector, dtype=float).reshape(1, 3)
        if fallback is None:
            normalized = self._normalize_vectors(vector)
        else:
            fallback = np.asarray(fallback, dtype=float).reshape(1, 3)
            normalized = self._normalize_vectors(vector, fallback=fallback)
        return normalized[0]

    def _estimate_stress_guided_global_direction(self, stress_direction, stress_weight, fallback_direction=None):
        stress_direction = np.asarray(stress_direction, dtype=float)
        stress_weight = np.asarray(stress_weight, dtype=float)
        active = stress_weight > 1e-12
        if not np.any(active):
            raise ValueError("Auto direction estimation requires at least one active stress vector.")

        active_direction = stress_direction[active]
        active_weight = stress_weight[active]
        covariance = np.einsum("i,ij,ik->jk", active_weight, active_direction, active_direction)
        eigvals, eigvecs = np.linalg.eigh(covariance)
        direction = self._normalize_single_vector(eigvecs[:, int(np.argmin(eigvals))], fallback=fallback_direction)
        if fallback_direction is not None and float(np.dot(direction, fallback_direction)) < 0.0:
            direction = -direction
        return direction

    def _compute_mean_direction(self, point_vectors, fallback_direction=None):
        point_vectors = np.asarray(point_vectors, dtype=float)
        if point_vectors.ndim != 2 or point_vectors.shape[1] != 3:
            raise ValueError("Mean direction expects an (N, 3) vector field.")
        return self._normalize_single_vector(point_vectors.mean(axis=0), fallback=fallback_direction)

    def _compute_global_target_direction(self, global_print_direction, count: int):
        global_print_direction = self._normalize_single_vector(global_print_direction)
        return np.tile(global_print_direction[None, :], (count, 1))

    def _update_global_print_direction_joint(
        self,
        current_direction,
        stress_direction,
        stress_weight,
        global_smooth_weight: float,
        fallback_direction,
    ):
        stress_axis = self._estimate_stress_guided_global_direction(
            stress_direction,
            stress_weight,
            fallback_direction=fallback_direction,
        )
        field_axis = self._compute_mean_direction(
            current_direction,
            fallback_direction=stress_axis,
        )
        return self._normalize_single_vector(
            (1.0 - global_smooth_weight) * stress_axis + global_smooth_weight * field_axis,
            fallback=stress_axis,
        )

    def _blend_auto_targets(self, local_target, global_target, global_smooth_weight: float):
        local_target = self._normalize_vectors(local_target)
        global_target = self._normalize_vectors(global_target, fallback=local_target)
        blended = (1.0 - global_smooth_weight) * local_target + global_smooth_weight * global_target
        return self._normalize_vectors(blended, fallback=local_target)

    def _build_edge_list(self, mesh):
        edges = mesh.extract_all_edges()
        if edges.n_cells == 0:
            return np.empty((0, 2), dtype=np.int64)
        return edges.lines.reshape(-1, 3)[:, 1:].astype(np.int64)

    def _arbitrary_perpendicular(self, vectors):
        vectors = self._normalize_vectors(vectors)
        ref_x = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=float), (vectors.shape[0], 1))
        ref_y = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=float), (vectors.shape[0], 1))
        perp = np.cross(vectors, ref_x)
        perp_norm = np.linalg.norm(perp, axis=1)
        use_y = perp_norm <= 1e-12
        if np.any(use_y):
            perp[use_y] = np.cross(vectors[use_y], ref_y[use_y])
        return self._normalize_vectors(perp)

    def _clamp_to_cone_axis(self, vectors, cone_axis, nozzle_angle_rad: float, fallback_vectors=None):
        vectors = np.asarray(vectors, dtype=float)
        cone_axis = self._normalize_single_vector(cone_axis)
        if fallback_vectors is None:
            fallback_vectors = np.tile(cone_axis[None, :], (vectors.shape[0], 1))
        vectors = self._normalize_vectors(vectors, fallback=fallback_vectors)
        clamped = vectors.copy()

        cos_alpha = float(np.cos(nozzle_angle_rad))
        sin_alpha = float(np.sin(nozzle_angle_rad))
        dot = np.sum(clamped * cone_axis[None, :], axis=1)
        need_clamp = dot < cos_alpha
        if not np.any(need_clamp):
            return clamped

        horizontal = clamped - dot[:, None] * cone_axis[None, :]
        horizontal_norm = np.linalg.norm(horizontal, axis=1, keepdims=True)
        horizontal_dir = np.zeros_like(horizontal)
        valid_horizontal = horizontal_norm[:, 0] > 1e-12
        horizontal_dir[valid_horizontal] = horizontal[valid_horizontal] / horizontal_norm[valid_horizontal]

        if np.any(~valid_horizontal):
            if fallback_vectors is None:
                fallback_vectors = np.tile(cone_axis[None, :], (clamped.shape[0], 1))
            else:
                fallback_vectors = np.asarray(fallback_vectors, dtype=float)
                if fallback_vectors.ndim == 1:
                    fallback_vectors = np.tile(fallback_vectors[None, :], (clamped.shape[0], 1))
            fallback_horizontal = (
                fallback_vectors
                - np.sum(fallback_vectors * cone_axis[None, :], axis=1, keepdims=True) * cone_axis[None, :]
            )
            fallback_horizontal_norm = np.linalg.norm(fallback_horizontal, axis=1, keepdims=True)
            valid_fallback = fallback_horizontal_norm[:, 0] > 1e-12

            use_fallback = (~valid_horizontal) & valid_fallback
            horizontal_dir[use_fallback] = (
                fallback_horizontal[use_fallback] / fallback_horizontal_norm[use_fallback]
            )

            need_arbitrary = (~valid_horizontal) & (~valid_fallback)
            if np.any(need_arbitrary):
                horizontal_dir[need_arbitrary] = self._arbitrary_perpendicular(
                    np.tile(cone_axis[None, :], (np.sum(need_arbitrary), 1))
                )

        clamped[need_clamp] = cos_alpha * cone_axis[None, :] + sin_alpha * horizontal_dir[need_clamp]
        return self._normalize_vectors(clamped)

    def _project_current_to_stress_orthogonal(self, current_direction, stress_direction):
        projected = current_direction - np.sum(current_direction * stress_direction, axis=1, keepdims=True) * stress_direction
        projected = self._normalize_vectors(projected, fallback=np.tile(np.array([[0.0, 0.0, 1.0]]), (projected.shape[0], 1)))

        degenerate = np.linalg.norm(
            current_direction - np.sum(current_direction * stress_direction, axis=1, keepdims=True) * stress_direction,
            axis=1,
        ) <= 1e-12
        if np.any(degenerate):
            vertical = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=float), (np.sum(degenerate), 1))
            fallback = vertical - np.sum(vertical * stress_direction[degenerate], axis=1, keepdims=True) * stress_direction[degenerate]
            fallback_norm = np.linalg.norm(fallback, axis=1)
            use_arbitrary = fallback_norm <= 1e-12
            if np.any(use_arbitrary):
                fallback[use_arbitrary] = self._arbitrary_perpendicular(stress_direction[degenerate][use_arbitrary])
            projected[degenerate] = self._normalize_vectors(fallback)
        return projected

    def _validate_and_clamp_specified_direction(self, params, nozzle_angle_rad: float):
        original_direction = np.asarray(
            [params.nozzleDirectionX, params.nozzleDirectionY, params.nozzleDirectionZ],
            dtype=float,
        )
        if not np.all(np.isfinite(original_direction)):
            raise ValueError("Specified nozzle direction must contain only finite values.")

        direction_norm = float(np.linalg.norm(original_direction))
        if direction_norm <= 1e-12:
            raise ValueError("Specified nozzle direction cannot be the zero vector.")

        normalized_direction = original_direction / direction_norm
        return original_direction, normalized_direction, False

    def _validate_final_direction_field(self, direction_field, cone_axis, nozzle_angle_rad: float, tolerance: float = 1e-6):
        direction_field = np.asarray(direction_field, dtype=float)
        if not np.all(np.isfinite(direction_field)):
            raise ValueError("Final reconstructed direction field contains non-finite values.")
        if np.any(np.linalg.norm(direction_field, axis=1) <= 1e-12):
            raise ValueError("Final reconstructed direction field contains degenerate zero or near-zero vectors.")

        cos_alpha = float(np.cos(nozzle_angle_rad))
        cone_axis = self._normalize_single_vector(cone_axis)
        if np.any(np.sum(direction_field * cone_axis[None, :], axis=1) < (cos_alpha - tolerance)):
            raise ValueError("Final reconstructed direction field violates nozzleApexAngleDeg.")

    def _validate_exported_cell_gradient_field(self, cell_gradient, cone_axis, nozzle_angle_rad: float, tolerance: float = 1e-6):
        cell_gradient = np.asarray(cell_gradient, dtype=float)
        if not np.all(np.isfinite(cell_gradient)):
            raise ValueError("Exported cell gradient field contains non-finite values.")

        cos_alpha = float(np.cos(nozzle_angle_rad))
        cone_axis = self._normalize_single_vector(cone_axis)
        if np.any(np.sum(cell_gradient * cone_axis[None, :], axis=1) < (cos_alpha - tolerance)):
            raise ValueError("Exported cell gradient field violates nozzleApexAngleDeg.")

    def _finalize_point_direction_field(self, direction_field, cone_axis, nozzle_angle_rad: float, fallback_vectors=None):
        direction_field = np.asarray(direction_field, dtype=float)
        if not np.all(np.isfinite(direction_field)):
            raise ValueError("Final reconstructed direction field contains non-finite values.")
        self._validate_non_degenerate_vectors(direction_field, "Final reconstructed direction field")
        direction_field = self._normalize_vectors(direction_field, fallback=fallback_vectors)
        direction_field = self._clamp_to_cone_axis(
            direction_field,
            cone_axis,
            nozzle_angle_rad,
            fallback_vectors=fallback_vectors,
        )
        self._validate_non_degenerate_vectors(direction_field, "Final reconstructed direction field")
        self._validate_final_direction_field(direction_field, cone_axis, nozzle_angle_rad)
        return direction_field

    def _finalize_cell_gradient_field(self, cell_gradient, cone_axis, nozzle_angle_rad: float, fallback_vectors=None):
        cell_gradient = np.asarray(cell_gradient, dtype=float)
        if not np.all(np.isfinite(cell_gradient)):
            raise ValueError("Exported cell gradient field contains non-finite values.")
        self._validate_non_degenerate_vectors(cell_gradient, "Exported cell gradient field")
        cell_gradient = self._normalize_vectors(cell_gradient, fallback=fallback_vectors)
        cell_gradient = self._clamp_to_cone_axis(
            cell_gradient,
            cone_axis,
            nozzle_angle_rad,
            fallback_vectors=fallback_vectors,
        )
        self._validate_non_degenerate_vectors(cell_gradient, "Exported cell gradient field")
        self._validate_exported_cell_gradient_field(cell_gradient, cone_axis, nozzle_angle_rad)
        return cell_gradient

    def _compute_target_direction(self, current_direction, stress_direction, stress_weight, cone_axis, nozzle_angle_rad):
        vertical = np.tile(self._normalize_single_vector(cone_axis)[None, :], (current_direction.shape[0], 1))
        orthogonal_direction = self._project_current_to_stress_orthogonal(current_direction, stress_direction)
        feasible_direction = self._clamp_to_cone_axis(
            orthogonal_direction,
            cone_axis,
            nozzle_angle_rad,
            fallback_vectors=current_direction,
        )
        target_direction = (1.0 - stress_weight[:, None]) * vertical + stress_weight[:, None] * feasible_direction
        return self._normalize_vectors(target_direction, fallback=vertical)

    def _rotate_towards(self, current_direction, target_direction, max_step_angles):
        current_direction = self._normalize_vectors(current_direction)
        target_direction = self._normalize_vectors(target_direction, fallback=current_direction)
        max_step_angles = np.asarray(max_step_angles, dtype=float)

        cos_angle = np.clip(np.sum(current_direction * target_direction, axis=1), -1.0, 1.0)
        total_angle = np.arccos(cos_angle)
        step_angle = np.minimum(total_angle, max_step_angles)
        sin_total = np.sin(total_angle)

        rotated = current_direction.copy()
        use_slerp = sin_total > 1e-8
        if np.any(use_slerp):
            coeff_current = np.sin(total_angle[use_slerp] - step_angle[use_slerp]) / sin_total[use_slerp]
            coeff_target = np.sin(step_angle[use_slerp]) / sin_total[use_slerp]
            rotated[use_slerp] = (
                coeff_current[:, None] * current_direction[use_slerp]
                + coeff_target[:, None] * target_direction[use_slerp]
            )

        if np.any(~use_slerp):
            rotated[~use_slerp] = target_direction[~use_slerp]
        return self._normalize_vectors(rotated, fallback=current_direction)

    def _smooth_point_vectors(self, point_vectors, edges, smoothing_weight: float):
        if smoothing_weight <= 1e-12 or edges.size == 0:
            return self._normalize_vectors(point_vectors)

        neighbor_sum = np.zeros_like(point_vectors)
        neighbor_count = np.zeros(point_vectors.shape[0], dtype=float)

        np.add.at(neighbor_sum, edges[:, 0], point_vectors[edges[:, 1]])
        np.add.at(neighbor_sum, edges[:, 1], point_vectors[edges[:, 0]])
        np.add.at(neighbor_count, edges[:, 0], 1.0)
        np.add.at(neighbor_count, edges[:, 1], 1.0)

        neighbor_mean = point_vectors.copy()
        valid = neighbor_count > 0
        neighbor_mean[valid] = neighbor_sum[valid] / neighbor_count[valid, None]

        smoothed = (1.0 - smoothing_weight) * point_vectors + smoothing_weight * neighbor_mean
        return self._normalize_vectors(smoothed, fallback=point_vectors)

    def _point_vectors_from_cell_vectors(self, mesh, cell_vectors, reference_vectors):
        work_mesh = mesh.copy(deep=True)
        work_mesh.cell_data['_iter_cell_vector'] = cell_vectors
        point_mesh = work_mesh.cell_data_to_point_data()
        point_vectors = np.asarray(point_mesh.point_data['_iter_cell_vector'], dtype=float)
        self._validate_non_degenerate_vectors(point_vectors, "Realized reconstructed direction field")
        point_vectors = self._normalize_vectors(point_vectors, fallback=reference_vectors)

        flip_mask = np.sum(point_vectors * reference_vectors, axis=1) < 0.0
        point_vectors[flip_mask] *= -1.0
        return self._normalize_vectors(point_vectors, fallback=reference_vectors)

    def _reconstruct_scalar_from_direction(self, mesh, point_direction):
        mesh.point_data['_iter_direction'] = point_direction
        scalar_field = tetraOperator.solve_scalar_from_gradient_lsq(
            mesh,
            '_iter_direction',
            useCache=False,
            saveCache=False,
        )
        scalar_field = np.asarray(scalar_field, dtype=float)
        scalar_field -= float(scalar_field.min())
        scalar_max = float(scalar_field.max())
        if scalar_max > 1e-12:
            scalar_field /= scalar_max
        else:
            scalar_field[:] = 0.0

        mesh.point_data['_iter_scalar'] = scalar_field
        cell_gradient = tetraOperator.compute_cell_gradient(
            mesh,
            '_iter_scalar',
            useCache=False,
            saveCache=False,
        )
        point_gradient = self._point_vectors_from_cell_vectors(mesh, cell_gradient, point_direction)
        return scalar_field, cell_gradient, point_gradient

    def _cleanup_temp_fields(self, mesh):
        for container_name, keys in (
            ('point_data', ['_iter_direction', '_iter_scalar']),
            ('cell_data', ['_iter_cell_vector']),
        ):
            container = getattr(mesh, container_name)
            for key in keys:
                if key in container:
                    del container[key]

    def _rotation_to_positive_z(self, direction):
        direction = np.asarray(direction, dtype=float)
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-12:
            raise ValueError("Global print direction must be non-zero before rotation to +Z.")

        unit = direction / norm
        z_axis = np.asarray([0.0, 0.0, 1.0], dtype=float)
        dot = float(np.clip(np.dot(unit, z_axis), -1.0, 1.0))
        if np.isclose(dot, 1.0):
            return np.asarray([1.0, 0.0, 0.0], dtype=float), 0.0
        if np.isclose(dot, -1.0):
            return np.asarray([1.0, 0.0, 0.0], dtype=float), 180.0

        axis = np.cross(unit, z_axis)
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm <= 1e-12:
            return np.asarray([1.0, 0.0, 0.0], dtype=float), 0.0
        axis = axis / axis_norm
        angle_deg = float(np.degrees(np.arccos(dot)))
        return axis, angle_deg

    def _rotate_vectors_about_axis(self, vectors, axis, angle_deg):
        vectors = np.asarray(vectors, dtype=float)
        axis = np.asarray(axis, dtype=float)
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm <= 1e-12 or abs(angle_deg) <= 1e-12:
            return vectors.copy()

        axis = axis / axis_norm
        angle_rad = float(np.deg2rad(angle_deg))
        cos_theta = float(np.cos(angle_rad))
        sin_theta = float(np.sin(angle_rad))
        cross_term = np.cross(np.tile(axis[None, :], (vectors.shape[0], 1)), vectors)
        dot_term = np.sum(vectors * axis[None, :], axis=1, keepdims=True)
        return (
            vectors * cos_theta
            + cross_term * sin_theta
            + dot_term * axis[None, :] * (1.0 - cos_theta)
        )

    def _rotate_mesh_about_center_and_fields(self, mesh, axis, angle_deg):
        rotated = mesh.copy(deep=True)
        center = np.asarray(rotated.center, dtype=float)
        rotated.points = self._rotate_vectors_about_axis(rotated.points - center, axis, angle_deg) + center

        for container_name, expected_length in (('point_data', rotated.n_points), ('cell_data', rotated.n_cells)):
            container = getattr(rotated, container_name)
            for key in list(container.keys()):
                values = np.asarray(container[key])
                if (
                    values.ndim == 2
                    and values.shape == (expected_length, 3)
                    and np.issubdtype(values.dtype, np.number)
                ):
                    container[key] = self._rotate_vectors_about_axis(values, axis, angle_deg)

        if not np.all(np.isfinite(rotated.points)):
            raise ValueError("Rotated reinforce slicer mesh contains non-finite coordinates.")
        return rotated

    def _rotate_output_to_positive_z(self, mesh, global_print_direction):
        rotation_axis, rotation_angle_deg = self._rotation_to_positive_z(global_print_direction)
        rotated_mesh = self._rotate_mesh_about_center_and_fields(mesh, rotation_axis, rotation_angle_deg)
        rotated_mesh.field_data['rotation_to_positive_z_axis'] = np.asarray(rotation_axis, dtype=float)
        rotated_mesh.field_data['rotation_to_positive_z_angle_deg'] = np.asarray([rotation_angle_deg], dtype=float)
        rotated_mesh.field_data['output_global_axis'] = np.asarray([[0.0, 0.0, 1.0]], dtype=float)
        return rotated_mesh

    def _validate_tetrahedral_mesh(self, mesh):
        if not isinstance(mesh, pv.UnstructuredGrid):
            raise TypeError("3-Axis Reinforce Scalar Field expects a tetrahedral UnstructuredGrid.")

        celltypes = np.asarray(mesh.celltypes)
        if celltypes.size == 0 or np.any(celltypes != pv.CellType.TETRA):
            raise ValueError("3-Axis Reinforce Scalar Field only supports tetrahedral meshes.")

    def run(self, params: Parameters, **kwargs):
        source_mesh = kwargs['mesh'].pv_mesh
        field_name = kwargs['field_name']
        mesh = source_mesh.copy(deep=True)

        self._validate_tetrahedral_mesh(mesh)

        stress_vectors = self._prepare_point_stress_field(mesh, field_name)
        stress_direction, stress_weight, clip_value = self._compute_stress_direction_and_weight(
            stress_vectors,
            params.maxStressClipPercent,
        )
        stress_weight = np.where(stress_weight >= params.minActiveStressWeight, stress_weight, 0.0)
        active_ratio = float(np.mean(stress_weight > 0.0))
        saturation_ratio = float(np.mean(np.isclose(stress_weight, 1.0)))

        n_points = mesh.n_points
        edges = self._build_edge_list(mesh)
        nozzle_angle_rad = float(np.deg2rad(params.nozzleApexAngleDeg))
        step_angle_rad = float(np.deg2rad(params.iterationStepAngleDeg))

        scalar_field = np.zeros(n_points, dtype=float)
        cell_gradient = np.zeros((mesh.n_cells, 3), dtype=float)
        nan_direction = np.full((1, 3), np.nan, dtype=float)

        if params.directionMode == "Specified":
            original_specified_direction, used_specified_direction, specified_direction_clamped = (
                self._validate_and_clamp_specified_direction(params, nozzle_angle_rad)
            )
            global_print_direction_original = used_specified_direction.copy()
            global_print_direction = used_specified_direction.copy()
            print(
                "[3AxisReinforceSlicer] start: "
                f"mode=Specified, active_ratio={active_ratio:.4f}, saturation_ratio={saturation_ratio:.4f}, "
                f"global_axis={np.array2string(global_print_direction, precision=4)}"
            )
            reconstruction_direction = np.tile(global_print_direction[None, :], (n_points, 1))
            scalar_field, cell_gradient, final_direction = self._reconstruct_scalar_from_direction(
                mesh,
                reconstruction_direction,
            )
        else:
            global_print_direction = self._estimate_stress_guided_global_direction(
                stress_direction,
                stress_weight,
                fallback_direction=np.asarray([0.0, 0.0, 1.0], dtype=float),
            )
            global_print_direction_original = global_print_direction.copy()
            print(
                "[3AxisReinforceSlicer] start: "
                f"mode=Auto, active_ratio={active_ratio:.4f}, saturation_ratio={saturation_ratio:.4f}, "
                f"global_axis0={np.array2string(global_print_direction, precision=4)}"
            )
            current_direction = np.tile(global_print_direction[None, :], (n_points, 1))
            for iteration_idx in range(params.iterationCount):
                global_print_direction = self._update_global_print_direction_joint(
                    current_direction,
                    stress_direction,
                    stress_weight,
                    params.globalSmoothWeight,
                    global_print_direction,
                )
                print(
                    "[3AxisReinforceSlicer] iter="
                    f"{iteration_idx}: global_axis={np.array2string(global_print_direction, precision=4)}"
                )
                local_target_direction = self._compute_target_direction(
                    current_direction,
                    stress_direction,
                    stress_weight,
                    global_print_direction,
                    nozzle_angle_rad,
                )
                global_target_direction = self._compute_global_target_direction(global_print_direction, n_points)
                target_direction = self._blend_auto_targets(
                    local_target_direction,
                    global_target_direction,
                    params.globalSmoothWeight,
                )
                updated_direction = self._rotate_towards(
                    current_direction,
                    target_direction,
                    step_angle_rad * stress_weight,
                )
                updated_direction = self._smooth_point_vectors(
                    updated_direction,
                    edges,
                    params.smoothingWeight,
                )
                updated_direction = self._clamp_to_cone_axis(
                    updated_direction,
                    global_print_direction,
                    nozzle_angle_rad,
                    fallback_vectors=current_direction,
                )

                scalar_field, cell_gradient, reconstructed_direction = self._reconstruct_scalar_from_direction(
                    mesh,
                    updated_direction,
                )
                current_direction = self._finalize_point_direction_field(
                    reconstructed_direction,
                    global_print_direction,
                    nozzle_angle_rad,
                    fallback_vectors=updated_direction,
                )
            global_print_direction = self._update_global_print_direction_joint(
                current_direction,
                stress_direction,
                stress_weight,
                params.globalSmoothWeight,
                global_print_direction,
            )
            reconstruction_direction = current_direction
            scalar_field, cell_gradient, final_direction = self._reconstruct_scalar_from_direction(
                mesh,
                reconstruction_direction,
            )
            final_direction = self._finalize_point_direction_field(
                final_direction,
                global_print_direction,
                nozzle_angle_rad,
                fallback_vectors=reconstruction_direction,
            )
            original_specified_direction = nan_direction[0]
            used_specified_direction = nan_direction[0]
            specified_direction_clamped = False

        final_direction = self._finalize_point_direction_field(
            final_direction,
            global_print_direction,
            nozzle_angle_rad,
            fallback_vectors=reconstruction_direction,
        )
        scalar_field, cell_gradient, final_direction = self._reconstruct_scalar_from_direction(
            mesh,
            final_direction,
        )
        final_direction = self._finalize_point_direction_field(
            final_direction,
            global_print_direction,
            nozzle_angle_rad,
        )

        if not np.all(np.isfinite(final_direction)):
            raise ValueError("Final reconstructed direction field contains non-finite values.")
        if not np.all(np.isfinite(cell_gradient)):
            raise ValueError("Exported cell gradient field contains non-finite values.")

        cell_reference = np.mean(final_direction[mesh.cells.reshape(-1, 5)[:, 1:]], axis=1)
        flip_cell = np.sum(cell_gradient * cell_reference, axis=1) < 0.0
        cell_gradient[flip_cell] *= -1.0
        cell_gradient = self._finalize_cell_gradient_field(
            cell_gradient,
            global_print_direction,
            nozzle_angle_rad,
        )

        if params.directionMode == "Specified":
            final_target_direction = reconstruction_direction.copy()
        else:
            final_target_direction = self._blend_auto_targets(
                self._compute_target_direction(
                    final_direction,
                    stress_direction,
                    stress_weight,
                    global_print_direction,
                    nozzle_angle_rad,
                ),
                self._compute_global_target_direction(global_print_direction, n_points),
                params.globalSmoothWeight,
            )

        stress_alignment = np.sum(final_direction * stress_direction, axis=1)
        stress_alignment = np.clip(np.abs(stress_alignment), 0.0, 1.0)
        orthogonality_error_deg = np.degrees(np.arcsin(stress_alignment))
        nozzle_tilt_deg = np.degrees(
            np.arccos(
                np.clip(
                    np.sum(final_direction * global_print_direction[None, :], axis=1),
                    -1.0,
                    1.0,
                )
            )
        )

        mesh.point_data['slicer_value'] = scalar_field
        mesh.point_data['stress_direction'] = stress_direction
        mesh.point_data['stress_weight'] = stress_weight
        mesh.point_data['target_direction'] = final_target_direction
        mesh.point_data['gradient_point'] = final_direction
        mesh.point_data['orthogonality_error_deg'] = orthogonality_error_deg
        mesh.point_data['nozzle_tilt_deg'] = nozzle_tilt_deg
        mesh.cell_data['gradient'] = cell_gradient
        mesh.set_active_scalars('slicer_value')
        mesh.field_data['direction_mode'] = np.asarray([params.directionMode])
        mesh.field_data['specified_nozzle_direction_original'] = original_specified_direction[None, :]
        mesh.field_data['specified_nozzle_direction_used'] = used_specified_direction[None, :]
        mesh.field_data['specified_direction_clamped'] = np.array([int(specified_direction_clamped)], dtype=np.int64)
        mesh.field_data['global_print_direction_original'] = global_print_direction_original[None, :]
        mesh.field_data['global_print_direction_used'] = global_print_direction[None, :]
        mesh.field_data['max_stress_clip_value'] = np.array([clip_value], dtype=float)
        mesh.field_data['stress_weight_active_ratio'] = np.array([active_ratio], dtype=float)
        mesh.field_data['stress_weight_saturation_ratio'] = np.array([saturation_ratio], dtype=float)
        mesh.field_data['global_smooth_weight'] = np.array([params.globalSmoothWeight], dtype=float)
        mesh.field_data['nozzle_apex_angle_deg'] = np.array([params.nozzleApexAngleDeg], dtype=float)
        mesh.field_data['iteration_count'] = np.array([params.iterationCount], dtype=np.int64)
        mesh.field_data['iteration_step_angle_deg'] = np.array([params.iterationStepAngleDeg], dtype=float)

        self._cleanup_temp_fields(mesh)
        output_mesh = self._rotate_output_to_positive_z(mesh, global_print_direction)
        print(
            "[3AxisReinforceSlicer] end: "
            f"global_axis={np.array2string(global_print_direction, precision=4)}, "
            f"rotation_angle_deg={float(output_mesh.field_data['rotation_to_positive_z_angle_deg'][0]):.4f}"
        )
        return output_mesh

    @classmethod
    def name(cls) -> str:
        return '3-Axis Reinforce Scalar Field'

    @classmethod
    def introduction(cls) -> str:
        return 'Generate a reinforce-oriented scalar field whose gradient stays within the nozzle cone while tending to remain perpendicular to the maximum principal stress.'

    @classmethod
    def help(cls) -> str:
        return (
            "Auto mode jointly updates a global print axis from both the stress field and the current local "
            "direction field, then optimizes a local reinforce direction field inside the nozzle cone around that "
            "axis. Specified mode reconstructs directly from the user direction and treats it as the cone axis. "
            "After reconstruction, the output mesh and related vector fields are rotated so the final global axis "
            "lands on +Z. The final reinforce scalar field is written to point_data['slicer_value']."
        )

    @classmethod
    def inputMeshTypes(cls) -> list[meshType] | meshType | None:
        return meshType.TETRA

    @classmethod
    def inputFieldTypes(cls) -> list[str] | str | None:
        return ["point_vector", "cell_vector"]


threeAxisReinforceSlicer.Parameters.model_rebuild(_types_namespace={"Literal": Literal})
