from __future__ import annotations

from pydantic import BaseModel, Field

from algorithms.algorithmBase import AlgorithmBase
from utils.lazyImports import require
from utils.meshType import meshType

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import numpy as np
    import pyvista as pv
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    import tetgen
    from scipy.spatial import cKDTree


class SimplePrincipalStressField(AlgorithmBase):
    DEFAULT_TETGEN_CMD = "pq1.2/10a10"
    DEFAULT_LOAD_MAGNITUDE = 1.0
    DEFAULT_LOAD_DIRECTION = (0.0, 0.0, -1.0)
    DEFAULT_FIXED_FIELD_NAME = "fix_mask"
    DEFAULT_LOAD_FIELD_NAME = "load_mask"
    DEFAULT_SELECTION_THRESHOLD = 0.5
    DEFAULT_FIXED_BAND_RATIO = 0.05
    DEFAULT_LOAD_BAND_RATIO = 0.05

    class Parameters(BaseModel):
        youngsModulus: float = Field(
            default=1.0,
            gt=0.0,
            title="YoungsModulus",
            description="Young's modulus for the isotropic linear elastic solve.",
        )
        poissonsRatio: float = Field(
            default=0.30,
            ge=0.0,
            lt=0.50,
            title="PoissonsRatio",
            description="Poisson's ratio for the isotropic linear elastic solve.",
        )

    def lazyimport(self):
        require(globals(), np="numpy")
        require(globals(), pv="pyvista")
        require(globals(), sp="scipy.sparse")
        require(globals(), spla="scipy.sparse.linalg")
        require(globals(), tetgen="tetgen")
        require(globals(), cKDTree="scipy.spatial:cKDTree")

    def __init__(self, parent=None):
        super().__init__(parent)

    def _normalize_vector(self, vector, fallback=(0.0, 0.0, -1.0)):
        vector = np.asarray(vector, dtype=float)
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12:
            fallback = np.asarray(fallback, dtype=float)
            fallback_norm = float(np.linalg.norm(fallback))
            if fallback_norm <= 1e-12:
                return np.array([0.0, 0.0, -1.0], dtype=float)
            return fallback / fallback_norm
        return vector / norm

    def _resolve_load_direction(self, source_mesh, tetra_mesh):
        for mesh in (source_mesh, tetra_mesh):
            if not hasattr(mesh, "field_data") or "load_direction" not in mesh.field_data:
                continue
            load_direction = np.asarray(mesh.field_data["load_direction"], dtype=float).reshape(-1)
            if load_direction.size >= 3 and float(np.linalg.norm(load_direction[:3])) > 1e-12:
                return self._normalize_vector(load_direction[:3])

        return self._normalize_vector(np.asarray(self.DEFAULT_LOAD_DIRECTION, dtype=float))

    def _as_surface_mesh(self, mesh):
        if isinstance(mesh, pv.PolyData):
            return mesh.triangulate().clean()
        return mesh.extract_surface(algorithm="dataset_surface").triangulate().clean()

    def _ensure_tetra_mesh(self, mesh, tetgen_cmd: str):
        from utils.tetraQuality import quality_report,record_quality
        original_quality=None
        if isinstance(mesh, pv.UnstructuredGrid) and mesh.n_cells > 0:
            if np.all(np.asarray(mesh.celltypes) == pv.CellType.TETRA):
                original_quality=quality_report(mesh)
                if not original_quality['severely_thin_tetrahedra'] and not original_quality['degenerate_tetrahedra']:
                    result=record_quality(mesh.copy(deep=True),original_quality)
                    result.field_data['fea_input_remeshed']=[0]
                    return result
                print(f"[FEA] Preparing a quality volume before solving: {original_quality['severely_thin_tetrahedra']} severely thin tetrahedra in the input.",flush=True)

        surface_mesh = self._as_surface_mesh(mesh)
        tet = tetgen.TetGen(surface_mesh)
        tet.tetrahedralize(switches=tetgen_cmd)
        tetra_mesh = tet.grid
        if not isinstance(tetra_mesh, pv.UnstructuredGrid) or tetra_mesh.n_cells == 0:
            raise RuntimeError("TetGen did not return a valid tetrahedral mesh.")
        if not np.all(np.asarray(tetra_mesh.celltypes) == pv.CellType.TETRA):
            raise ValueError("TetGen output contains non-tetrahedral cells.")
        report=quality_report(tetra_mesh)
        if report['degenerate_tetrahedra']:raise ValueError('TetGen returned degenerate tetrahedra; correct the input surface before FEA.')
        if original_quality is not None:report['replaced_input_quality']=original_quality
        result=tetra_mesh.copy(deep=True)
        for name,value in mesh.field_data.items():result.field_data[name]=value.copy()
        record_quality(result,report)
        result.field_data['tetgen_switches']=[tetgen_cmd]
        result.field_data['fea_input_remeshed']=[1]
        if report['severely_thin_tetrahedra']:
            print(f"[FEA] Warning: {report['severely_thin_tetrahedra']} severely thin elements remain after quality refinement.",flush=True)
        return result

    def _extract_tets(self, mesh):
        if not isinstance(mesh, pv.UnstructuredGrid):
            raise TypeError("Simple Principal Stress Field expects a tetrahedral UnstructuredGrid after tetrahedralization.")
        if mesh.n_cells == 0:
            raise ValueError("The tetrahedral mesh is empty.")
        if not np.all(np.asarray(mesh.celltypes) == pv.CellType.TETRA):
            raise ValueError("Simple Principal Stress Field only supports tetrahedral cells.")
        cells = mesh.cells.reshape(-1, 5)
        if not np.all(cells[:, 0] == 4):
            raise ValueError("Unexpected VTK cell layout while reading tetrahedra.")
        return cells[:, 1:].astype(np.int64)

    def _resolve_scalar_field(self, mesh, field_name: str):
        if field_name in mesh.point_data:
            values = np.asarray(mesh.point_data[field_name], dtype=float)
        elif field_name in mesh.cell_data:
            point_mesh = mesh.cell_data_to_point_data()
            values = np.asarray(point_mesh.point_data[field_name], dtype=float)
        else:
            raise KeyError(field_name)

        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.ndim != 1:
            raise ValueError(
                f"Selection field '{field_name}' must be scalar after point conversion, got shape {values.shape}."
            )
        return values

    def _map_source_selection_to_tetra(self, source_mesh, tetra_mesh, field_name: str, threshold: float):
        source_values = self._resolve_scalar_field(source_mesh, field_name)
        if source_values.shape[0] != source_mesh.n_points:
            raise ValueError(
                f"Selection field '{field_name}' has {source_values.shape[0]} values, expected {source_mesh.n_points} source points."
            )

        selected_source = np.flatnonzero(source_values > threshold)
        mask = np.zeros(tetra_mesh.n_points, dtype=bool)
        if selected_source.size == 0:
            return mask

        if (
            source_mesh.n_points == tetra_mesh.n_points
            and np.allclose(source_mesh.points, tetra_mesh.points)
        ):
            mask[selected_source] = True
            return mask

        tree = cKDTree(tetra_mesh.points)
        _, mapped_indices = tree.query(source_mesh.points[selected_source], k=1)
        mask[np.unique(np.asarray(mapped_indices, dtype=np.int64))] = True
        return mask

    def _resolve_selection_mask(self, source_mesh, tetra_mesh, field_name: str, threshold: float):
        if not field_name:
            return None

        if field_name in tetra_mesh.point_data or field_name in tetra_mesh.cell_data:
            tetra_values = self._resolve_scalar_field(tetra_mesh, field_name)
            if tetra_values.shape[0] != tetra_mesh.n_points:
                raise ValueError(
                    f"Selection field '{field_name}' has {tetra_values.shape[0]} values, expected {tetra_mesh.n_points} tetra points."
                )
            return tetra_values > threshold

        if field_name in source_mesh.point_data or field_name in source_mesh.cell_data:
            return self._map_source_selection_to_tetra(source_mesh, tetra_mesh, field_name, threshold)

        available = list(source_mesh.point_data.keys()) + list(source_mesh.cell_data.keys())
        available += list(tetra_mesh.point_data.keys()) + list(tetra_mesh.cell_data.keys())
        raise KeyError(
            f"Selection field '{field_name}' not found on source or tetra mesh. Available fields: {sorted(set(available))}"
        )

    def _resolve_default_selection_mask(self, source_mesh, tetra_mesh, field_name: str):
        if (
            field_name in tetra_mesh.point_data
            or field_name in tetra_mesh.cell_data
            or field_name in source_mesh.point_data
            or field_name in source_mesh.cell_data
        ):
            return self._resolve_selection_mask(
                source_mesh,
                tetra_mesh,
                field_name,
                self.DEFAULT_SELECTION_THRESHOLD,
            )
        return None

    def _require_boundary_condition_fields(self, source_mesh, tetra_mesh):
        missing_fields = []
        for field_name in (self.DEFAULT_FIXED_FIELD_NAME, self.DEFAULT_LOAD_FIELD_NAME):
            if self._resolve_default_selection_mask(source_mesh, tetra_mesh, field_name) is None:
                missing_fields.append(field_name)

        if missing_fields:
            raise ValueError(
                "Simple Principal Stress Field requires boundary-condition attributes "
                f"'{self.DEFAULT_FIXED_FIELD_NAME}' and '{self.DEFAULT_LOAD_FIELD_NAME}' on the input mesh. "
                f"Missing: {', '.join(missing_fields)}."
            )

    def _auto_band_mask(self, points, axis_values, ratio: float, pick_max: bool):
        axis_min = float(axis_values.min())
        axis_max = float(axis_values.max())
        axis_span = axis_max - axis_min
        if axis_span <= 1e-12:
            mask = np.zeros(points.shape[0], dtype=bool)
            mask[int(np.argmax(axis_values) if pick_max else np.argmin(axis_values))] = True
            return mask

        band_size = max(axis_span * ratio, axis_span * 1e-3)
        if pick_max:
            threshold = axis_max - band_size
            return axis_values >= threshold
        threshold = axis_min + band_size
        return axis_values <= threshold

    def _resolve_boundary_conditions(self, source_mesh, tetra_mesh):
        self._require_boundary_condition_fields(source_mesh, tetra_mesh)
        points = tetra_mesh.points
        axis_values = points[:, 2]

        fixed_mask = self._resolve_default_selection_mask(
            source_mesh,
            tetra_mesh,
            self.DEFAULT_FIXED_FIELD_NAME,
        )

        load_mask = self._resolve_default_selection_mask(
            source_mesh,
            tetra_mesh,
            self.DEFAULT_LOAD_FIELD_NAME,
        )

        fixed_mask = np.asarray(fixed_mask, dtype=bool)
        load_mask = np.asarray(load_mask, dtype=bool)

        if not np.any(fixed_mask):
            fixed_mask[int(np.argmin(axis_values))] = True
        load_mask &= ~fixed_mask
        if not np.any(load_mask):
            candidate = int(np.argmax(axis_values))
            if not fixed_mask[candidate]:
                load_mask[candidate] = True

        if not np.any(load_mask):
            raise ValueError("No load nodes are available after removing fixed nodes.")

        return fixed_mask, load_mask

    def _elasticity_matrix(self, youngs_modulus: float, poissons_ratio: float):
        lam = youngs_modulus * poissons_ratio / ((1.0 + poissons_ratio) * (1.0 - 2.0 * poissons_ratio))
        mu = youngs_modulus / (2.0 * (1.0 + poissons_ratio))
        return np.array(
            [
                [lam + 2.0 * mu, lam, lam, 0.0, 0.0, 0.0],
                [lam, lam + 2.0 * mu, lam, 0.0, 0.0, 0.0],
                [lam, lam, lam + 2.0 * mu, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, mu, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, mu, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, mu],
            ],
            dtype=float,
        )

    def _tetra_shape_function_gradients(self, tetra_points):
        x = tetra_points[:, 0]
        y = tetra_points[:, 1]
        z = tetra_points[:, 2]
        d_matrix = np.array(
            [
                [1.0, x[0], y[0], z[0]],
                [1.0, x[1], y[1], z[1]],
                [1.0, x[2], y[2], z[2]],
                [1.0, x[3], y[3], z[3]],
            ],
            dtype=float,
        )
        det_d = float(np.linalg.det(d_matrix))
        volume = abs(det_d) / 6.0
        if volume <= 1e-14:
            raise ValueError("Encountered a degenerate tetrahedron with near-zero volume.")

        inv_d = np.linalg.inv(d_matrix)
        gradients = inv_d[1:, :].T
        return gradients, volume

    def _tetra_B_matrix(self, gradients):
        b_matrix = np.zeros((6, 12), dtype=float)
        for node_id, gradient in enumerate(gradients):
            gx, gy, gz = gradient
            col = node_id * 3
            b_matrix[0, col] = gx
            b_matrix[1, col + 1] = gy
            b_matrix[2, col + 2] = gz
            b_matrix[3, col] = gy
            b_matrix[3, col + 1] = gx
            b_matrix[4, col + 1] = gz
            b_matrix[4, col + 2] = gy
            b_matrix[5, col] = gz
            b_matrix[5, col + 2] = gx
        return b_matrix

    def _assemble_global_stiffness(self, points, tets, elasticity_matrix):
        n_points = points.shape[0]
        n_cells = tets.shape[0]
        row_blocks = np.empty((n_cells, 144), dtype=np.int64)
        col_blocks = np.empty((n_cells, 144), dtype=np.int64)
        data_blocks = np.empty((n_cells, 144), dtype=float)
        b_matrices = np.empty((n_cells, 6, 12), dtype=float)
        volumes = np.empty(n_cells, dtype=float)

        for cell_id, tet in enumerate(tets):
            gradients, volume = self._tetra_shape_function_gradients(points[tet])
            b_matrix = self._tetra_B_matrix(gradients)
            stiffness = volume * (b_matrix.T @ elasticity_matrix @ b_matrix)
            cell_dofs = np.column_stack((3 * tet, 3 * tet + 1, 3 * tet + 2)).reshape(-1)

            row_blocks[cell_id] = np.repeat(cell_dofs, 12)
            col_blocks[cell_id] = np.tile(cell_dofs, 12)
            data_blocks[cell_id] = stiffness.reshape(-1)
            b_matrices[cell_id] = b_matrix
            volumes[cell_id] = volume

        stiffness_matrix = sp.coo_matrix(
            (data_blocks.reshape(-1), (row_blocks.reshape(-1), col_blocks.reshape(-1))),
            shape=(n_points * 3, n_points * 3),
        ).tocsr()

        return stiffness_matrix, b_matrices, volumes

    def _build_force_vector(self, n_points: int, load_mask, load_direction, load_magnitude: float):
        force = np.zeros(n_points * 3, dtype=float)
        load_nodes = np.flatnonzero(load_mask)
        if load_nodes.size == 0:
            raise ValueError("At least one load node is required.")

        nodal_force = load_direction * (load_magnitude / float(load_nodes.size))
        for node_id in load_nodes:
            base = int(node_id) * 3
            force[base:base + 3] += nodal_force
        return force

    def _solve_displacement(self, stiffness_matrix, force_vector, fixed_mask):
        fixed_nodes = np.flatnonzero(fixed_mask)
        n_points = fixed_mask.shape[0]
        fixed_dofs = np.column_stack((3 * fixed_nodes, 3 * fixed_nodes + 1, 3 * fixed_nodes + 2)).reshape(-1)
        all_dofs = np.arange(n_points * 3, dtype=np.int64)
        free_mask = np.ones(n_points * 3, dtype=bool)
        free_mask[fixed_dofs] = False
        free_dofs = all_dofs[free_mask]

        if free_dofs.size == 0:
            raise ValueError("All degrees of freedom are fixed; nothing remains to solve.")

        lhs = stiffness_matrix[free_dofs][:, free_dofs].tocsr()
        diag_scale = float(np.mean(np.abs(lhs.diagonal()))) if lhs.nnz else 1.0
        lhs = lhs + sp.eye(lhs.shape[0], format="csr") * max(diag_scale * 1e-12, 1e-12)
        rhs = force_vector[free_dofs]

        displacement = np.zeros(n_points * 3, dtype=float)
        displacement[free_dofs] = spla.spsolve(lhs, rhs)
        return displacement.reshape(-1, 3)

    def _voigt_to_tensor(self, stress_voigt):
        return np.array(
            [
                [stress_voigt[0], stress_voigt[3], stress_voigt[5]],
                [stress_voigt[3], stress_voigt[1], stress_voigt[4]],
                [stress_voigt[5], stress_voigt[4], stress_voigt[2]],
            ],
            dtype=float,
        )

    def _absolute_max_principal_fields(self, stress_tensors, load_direction):
        tensors = np.asarray(stress_tensors, dtype=float).reshape(-1, 3, 3)
        values, directions = np.linalg.eigh(tensors)
        # Prefer the algebraically larger value in an exact absolute-magnitude tie.
        indices = 2 - np.argmax(np.abs(values[:, ::-1]), axis=1)
        rows = np.arange(len(values))
        signed_values = values[rows, indices]
        direction = directions[rows, :, indices].copy()
        direction[np.sum(direction * self._normalize_vector(load_direction), axis=1) < 0.0] *= -1.0
        magnitude = np.abs(signed_values)
        return {
            "abs_max_principal_stress": magnitude,
            "abs_max_principal_stress_signed": signed_values,
            "abs_max_principal_stress_direction": direction,
            "abs_max_principal_stress_vector": direction * magnitude[:, None],
        }

    def _recover_stress_fields(self, points, tets, displacement, elasticity_matrix, b_matrices, load_direction):
        n_cells = tets.shape[0]
        stress_voigt = np.empty((n_cells, 6), dtype=float)
        stress_tensor = np.empty((n_cells, 9), dtype=float)
        principal_values = np.empty((n_cells, 3), dtype=float)
        max_principal_stress = np.empty(n_cells, dtype=float)
        principal_direction = np.empty((n_cells, 3), dtype=float)
        principal_vector = np.empty((n_cells, 3), dtype=float)

        load_direction = self._normalize_vector(load_direction)

        for cell_id, tet in enumerate(tets):
            cell_dofs = np.column_stack((3 * tet, 3 * tet + 1, 3 * tet + 2)).reshape(-1)
            cell_displacement = displacement.reshape(-1)[cell_dofs]
            strain = b_matrices[cell_id] @ cell_displacement
            cell_stress = elasticity_matrix @ strain
            stress_voigt[cell_id] = cell_stress

            tensor = self._voigt_to_tensor(cell_stress)
            stress_tensor[cell_id] = tensor.reshape(-1)
            eigvals, eigvecs = np.linalg.eigh(tensor)
            order = np.argsort(eigvals)
            eigvals = eigvals[order]
            eigvecs = eigvecs[:, order]

            direction = eigvecs[:, -1]
            if float(np.dot(direction, load_direction)) < 0.0:
                direction = -direction

            principal_values[cell_id] = eigvals
            max_principal_stress[cell_id] = eigvals[-1]
            principal_direction[cell_id] = direction
            principal_vector[cell_id] = direction * abs(eigvals[-1])

        return {
            "stress_voigt": stress_voigt,
            "stress_tensor": stress_tensor,
            "principal_values": principal_values,
            "max_principal_stress": max_principal_stress,
            "principal_direction": principal_direction,
            "principal_vector": principal_vector,
        }

    def _attach_point_fields(self, mesh, field_name: str):
        work_mesh = mesh.copy(deep=True)
        work_mesh = work_mesh.cell_data_to_point_data()
        return np.asarray(work_mesh.point_data[field_name], dtype=float)

    def run(self, params: Parameters, **kwargs):
        source_mesh = kwargs["mesh"].pv_mesh
        tetra_mesh = self._ensure_tetra_mesh(source_mesh, self.DEFAULT_TETGEN_CMD)
        tets = self._extract_tets(tetra_mesh)

        load_direction = self._resolve_load_direction(source_mesh, tetra_mesh)
        fixed_mask, load_mask = self._resolve_boundary_conditions(source_mesh, tetra_mesh)

        elasticity_matrix = self._elasticity_matrix(params.youngsModulus, params.poissonsRatio)
        stiffness_matrix, b_matrices, volumes = self._assemble_global_stiffness(
            tetra_mesh.points,
            tets,
            elasticity_matrix,
        )
        force_vector = self._build_force_vector(
            tetra_mesh.n_points,
            load_mask,
            load_direction,
            self.DEFAULT_LOAD_MAGNITUDE,
        )
        displacement = self._solve_displacement(stiffness_matrix, force_vector, fixed_mask)
        stress_fields = self._recover_stress_fields(
            tetra_mesh.points,
            tets,
            displacement,
            elasticity_matrix,
            b_matrices,
            load_direction,
        )

        output_mesh = tetra_mesh.copy(deep=True)
        output_mesh.point_data["displacement"] = displacement
        output_mesh.point_data["fixed_mask"] = fixed_mask.astype(np.uint8)
        output_mesh.point_data[self.DEFAULT_FIXED_FIELD_NAME] = fixed_mask.astype(np.uint8)
        output_mesh.point_data["load_mask"] = load_mask.astype(np.uint8)

        output_mesh.cell_data["stress_voigt"] = stress_fields["stress_voigt"]
        output_mesh.cell_data["stress_tensor"] = stress_fields["stress_tensor"]
        output_mesh.cell_data["principal_stress_values"] = stress_fields["principal_values"]
        output_mesh.cell_data["max_principal_stress"] = stress_fields["max_principal_stress"]
        output_mesh.cell_data["principal_stress_direction"] = stress_fields["principal_direction"]
        output_mesh.cell_data["principal_stress"] = stress_fields["principal_vector"]
        output_mesh.cell_data["tetra_volume"] = volumes
        absolute_fields = self._absolute_max_principal_fields(stress_fields["stress_tensor"], load_direction)
        for name, values in absolute_fields.items():
            output_mesh.cell_data[name] = values

        # Recover nodal directions from averaged tensors, avoiding cancellation
        # when equivalent neighboring eigenvectors have opposite signs.
        point_tensors = self._attach_point_fields(output_mesh, "stress_tensor")
        for name, values in self._absolute_max_principal_fields(point_tensors, load_direction).items():
            output_mesh.point_data[name] = values

        output_mesh.point_data["principal_stress"] = self._attach_point_fields(output_mesh, "principal_stress")
        output_mesh.point_data["principal_stress_direction"] = self._attach_point_fields(
            output_mesh,
            "principal_stress_direction",
        )
        output_mesh.point_data["max_principal_stress"] = self._attach_point_fields(
            output_mesh,
            "max_principal_stress",
        )

        output_mesh.set_active_vectors("principal_stress")
        output_mesh.field_data["youngs_modulus"] = np.array([params.youngsModulus], dtype=float)
        output_mesh.field_data["poissons_ratio"] = np.array([params.poissonsRatio], dtype=float)
        output_mesh.field_data["load_magnitude"] = np.array([self.DEFAULT_LOAD_MAGNITUDE], dtype=float)
        output_mesh.field_data["load_direction"] = np.asarray(load_direction, dtype=float)[None, :]
        output_mesh.field_data["fixed_node_count"] = np.array([int(np.sum(fixed_mask))], dtype=np.int64)
        output_mesh.field_data["load_node_count"] = np.array([int(np.sum(load_mask))], dtype=np.int64)
        output_mesh.field_data["tetgen_used"] = np.array(
            [int(tetra_mesh.field_data.get('fea_input_remeshed',[0])[0])],
            dtype=np.int64,
        )
        return output_mesh

    @classmethod
    def name(cls) -> str:
        return "Simple Principal Stress Field"

    @classmethod
    def introduction(cls) -> str:
        return "Tetrahedralize the input if needed, run a simple linear elastic FEM solve, and output a principal stress direction field."

    @classmethod
    def help(cls) -> str:
        return (
            "Require fix/load masks on the input mesh, solve a basic isotropic tetrahedral elasticity system, "
            "and prepare a quality mesh before solving when the input contains severely thin tetrahedra. Good tetrahedral inputs are reused; boundary selections are mapped when the mesh changes. "
            "then export point and cell principal stress vectors. If field_data['load_direction'] exists on the "
            f"input mesh, it is reused automatically; otherwise the solve defaults to {cls.DEFAULT_LOAD_DIRECTION}. "
            "principal_stress uses the signed maximum eigenvalue. abs_max_principal_stress displays "
            "max(abs(sigma1), abs(sigma2), abs(sigma3)); abs_max_principal_stress_signed preserves its sign. "
            "Select abs_max_principal_stress_vector for the corresponding arrows or as input to "
            "3-Axis Reinforce Scalar Field. Point absolute-maximum fields are recovered from averaged stress tensors."
        )

    @classmethod
    def suffix(cls) -> str:
        return "SimplePrincipalStressField"

    @classmethod
    def inputMeshTypes(cls):
        return [meshType.POLY, meshType.TETRA, meshType.MIXED]

    @classmethod
    def inputFieldTypes(cls):
        return None
