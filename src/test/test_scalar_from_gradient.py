import numpy as np
import pyvista as pv
import sys
import os
import scipy.sparse as sp

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from algorithms.tools.tetraOperator import tetraOperator


def _build_two_tetra_mesh() -> pv.UnstructuredGrid:
    points = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    cells = np.asarray(
        [
            4, 0, 1, 2, 3,
            4, 1, 2, 3, 4,
        ],
        dtype=np.int64,
    )
    celltypes = np.asarray([pv.CellType.TETRA, pv.CellType.TETRA], dtype=np.uint8)
    return pv.UnstructuredGrid(cells, celltypes, points)


def _build_cell_gradient_operator_loop(mesh_elem, volume_matrix, n_cells, n_points):
    rows = []
    cols = []
    data = []
    for cell_idx in range(n_cells):
        cell_vertices = mesh_elem[cell_idx]
        grad_op = volume_matrix[cell_idx]
        for vertex_idx in range(4):
            vertex_id = cell_vertices[vertex_idx]
            for comp in range(3):
                rows.append(cell_idx * 3 + comp)
                cols.append(vertex_id)
                data.append(grad_op[vertex_idx, comp])

    return sp.coo_matrix((data, (rows, cols)), shape=(n_cells * 3, n_points)).tocsr()

def test_scalar_from_gradient():
    """
    Test the scalar field reconstruction from a given vector field.
    This demonstrates the inverse of hodge_decompose.
    """
    
    mesh = _build_two_tetra_mesh()
    
    # Create a known scalar field (for testing)
    points = mesh.points
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    
    # Create a scalar field: φ = x² + y² + z²
    scalar_field = x**2 + y**2 + z**2
    
    # Compute its gradient analytically: ∇φ = [2x, 2y, 2z]
    vector_field = np.column_stack([2*x, 2*y, 2*z])
    
    # Add the vector field to the mesh
    mesh.point_data['test_vector'] = vector_field
    mesh.point_data['true_scalar'] = scalar_field
    mesh.cell_data['test_vector'] = np.mean(vector_field[mesh.cells.reshape(-1, 5)[:, 1:]], axis=1)
    
    print("Testing scalar field reconstruction...")
    print(f"Mesh has {mesh.n_points} points and {mesh.n_cells} cells")
    
    # Method 1: Using Poisson equation approach
    print("\nMethod 1: Poisson equation approach")
    reconstructed_scalar_1 = tetraOperator.solve_scalar_from_gradient(
        mesh, 'test_vector', useCache=False, saveCache=False
    )
    
    # Method 2: Using direct least squares approach
    print("Method 2: Direct least squares approach")
    reconstructed_scalar_2 = tetraOperator.solve_scalar_from_gradient_lsq(
        mesh, 'test_vector', useCache=False, saveCache=False
    )
    
    # Method 3: Using combined approach
    print("Method 3: Combined approach")
    reconstructed_scalar_3, method_used = tetraOperator.solve_scalar_from_gradient_combined(
        mesh, 'test_vector', useCache=False, saveCache=False
    )
    
    # Compare with true scalar field
    error_1 = np.linalg.norm(reconstructed_scalar_1 - scalar_field) / np.linalg.norm(scalar_field)
    error_2 = np.linalg.norm(reconstructed_scalar_2 - scalar_field) / np.linalg.norm(scalar_field)
    error_3 = np.linalg.norm(reconstructed_scalar_3 - scalar_field) / np.linalg.norm(scalar_field)
    
    print(f"\nResults:")
    print(f"Poisson method relative error: {error_1:.6f}")
    print(f"Least squares method relative error: {error_2:.6f}")
    print(f"Combined method relative error: {error_3:.6f} (used: {method_used})")
    
    # Test gradient computation
    print("\nTesting gradient computation...")
    computed_gradient = tetraOperator.compute_cell_gradient(mesh, 'true_scalar')
    print(f"Computed gradient shape: {computed_gradient.shape}")
    
    # Verify that the gradient of the reconstructed scalar field matches the original vector field
    mesh.point_data['reconstructed_scalar_1'] = reconstructed_scalar_1
    mesh.point_data['reconstructed_scalar_2'] = reconstructed_scalar_2
    mesh.point_data['reconstructed_scalar_3'] = reconstructed_scalar_3
    
    grad_1 = tetraOperator.compute_cell_gradient(mesh, 'reconstructed_scalar_1')
    grad_2 = tetraOperator.compute_cell_gradient(mesh, 'reconstructed_scalar_2')
    grad_3 = tetraOperator.compute_cell_gradient(mesh, 'reconstructed_scalar_3')
    
    # Compare gradients at cell centers
    cell_vectors = np.mean(vector_field[mesh.cells.reshape(-1, 5)[:, 1:]], axis=1)
    
    grad_error_1 = np.linalg.norm(grad_1 - cell_vectors) / np.linalg.norm(cell_vectors)
    grad_error_2 = np.linalg.norm(grad_2 - cell_vectors) / np.linalg.norm(cell_vectors)
    grad_error_3 = np.linalg.norm(grad_3 - cell_vectors) / np.linalg.norm(cell_vectors)
    
    print(f"Gradient reconstruction error (Poisson): {grad_error_1:.6f}")
    print(f"Gradient reconstruction error (LSQ): {grad_error_2:.6f}")
    print(f"Gradient reconstruction error (Combined): {grad_error_3:.6f}")
    

def test_vectorized_cell_gradient_operator_matches_loop_assembly():
    mesh = _build_two_tetra_mesh()
    mesh.point_data["dummy_vector"] = np.asarray(mesh.points, dtype=float)
    mesh_elem = mesh.cells.reshape(-1, 5)[:, 1:]
    volume_matrix = tetraOperator.hodge_decompose(
        mesh,
        "dummy_vector",
        useCache=False,
        saveCache=False,
    )

    loop_matrix = _build_cell_gradient_operator_loop(
        mesh_elem,
        volume_matrix,
        mesh.n_cells,
        mesh.n_points,
    )
    vectorized_matrix = tetraOperator._build_cell_gradient_operator(
        mesh_elem,
        volume_matrix,
        mesh.n_cells,
        mesh.n_points,
    )

    diff = loop_matrix - vectorized_matrix
    diff.eliminate_zeros()
    assert loop_matrix.shape == vectorized_matrix.shape
    assert loop_matrix.nnz == vectorized_matrix.nnz
    assert diff.nnz == 0
    np.testing.assert_allclose(loop_matrix.toarray(), vectorized_matrix.toarray(), atol=0.0)


def test_laplacian_and_mass_cache_preserves_return_order():
    mesh = _build_two_tetra_mesh()

    uncached_laplacian, uncached_mass = tetraOperator.build_laplacian_and_mass(
        mesh,
        useCache=False,
        saveCache=True,
    )
    cached_laplacian, cached_mass = tetraOperator.build_laplacian_and_mass(
        mesh,
        useCache=True,
        saveCache=True,
    )

    np.testing.assert_allclose(cached_laplacian.toarray(), uncached_laplacian.toarray())
    np.testing.assert_allclose(cached_mass.toarray(), uncached_mass.toarray())


def test_laplacian_and_mass_wrappers_return_named_matrix():
    mesh = _build_two_tetra_mesh()
    laplacian, mass = tetraOperator.build_laplacian_and_mass(
        mesh,
        useCache=False,
        saveCache=False,
    )

    wrapper_mass = tetraOperator.build_mass_matrix(mesh, useCache=False, saveCache=False)
    wrapper_laplacian = tetraOperator.build_laplacian_matrix(mesh, useCache=False, saveCache=False)

    np.testing.assert_allclose(wrapper_mass.toarray(), mass.toarray())
    np.testing.assert_allclose(wrapper_laplacian.toarray(), laplacian.toarray())


def test_scalar_from_cell_gradient_lsq():
    points = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    cells = np.asarray([4, 0, 1, 2, 3], dtype=np.int64)
    celltypes = np.asarray([pv.CellType.TETRA], dtype=np.uint8)
    cube = pv.UnstructuredGrid(cells, celltypes, points)
    true_scalar = 2.0 * points[:, 0] - points[:, 1] + 0.5 * points[:, 2]
    cube.point_data["linear_scalar"] = true_scalar
    target_gradient = tetraOperator.compute_cell_gradient(
        cube,
        "linear_scalar",
        useCache=False,
        saveCache=False,
    )
    cube.cell_data["linear_cell_gradient"] = target_gradient

    reconstructed_scalar = tetraOperator.solve_scalar_from_cell_gradient_lsq(
        cube,
        "linear_cell_gradient",
        useCache=False,
        saveCache=False,
    )

    cube.point_data["reconstructed_from_cell_gradient"] = reconstructed_scalar
    reconstructed_gradient = tetraOperator.compute_cell_gradient(
        cube,
        "reconstructed_from_cell_gradient",
        useCache=False,
        saveCache=False,
    )

    np.testing.assert_allclose(reconstructed_gradient, target_gradient, atol=1e-6)


def test_scalar_from_point_gradient_lsq_reconstructs_linear_gradient():
    points = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    cells = np.asarray([4, 0, 1, 2, 3], dtype=np.int64)
    celltypes = np.asarray([pv.CellType.TETRA], dtype=np.uint8)
    mesh = pv.UnstructuredGrid(cells, celltypes, points)
    target_gradient = np.asarray([2.0, -1.0, 0.5], dtype=float)
    mesh.point_data["linear_point_gradient"] = np.tile(target_gradient, (mesh.n_points, 1))

    reconstructed_scalar = tetraOperator.solve_scalar_from_gradient_lsq(
        mesh,
        "linear_point_gradient",
        useCache=False,
        saveCache=False,
    )

    mesh.point_data["reconstructed_from_point_gradient"] = reconstructed_scalar
    reconstructed_gradient = tetraOperator.compute_cell_gradient(
        mesh,
        "reconstructed_from_point_gradient",
        useCache=False,
        saveCache=False,
    )

    np.testing.assert_allclose(reconstructed_gradient[0], target_gradient, atol=1e-6)

if __name__ == "__main__":
    test_scalar_from_gradient()
    test_scalar_from_cell_gradient_lsq()
    print("\nTest completed successfully!") 
