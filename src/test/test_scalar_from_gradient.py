import numpy as np
import pyvista as pv
import sys
import os

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from algorithms.tools.tetraOperator import tetraOperator

def test_scalar_from_gradient():
    """
    Test the scalar field reconstruction from a given vector field.
    This demonstrates the inverse of hodge_decompose.
    """
    
    # Create a simple tetrahedral mesh
    # We'll create a cube and tetrahedralize it
    cube = pv.Cube()
    mesh = cube.tetrahedralize()
    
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
    
    print("Testing scalar field reconstruction...")
    print(f"Mesh has {mesh.n_points} points and {mesh.n_cells} cells")
    
    # Method 1: Using Poisson equation approach
    print("\nMethod 1: Poisson equation approach")
    reconstructed_scalar_1 = tetraOperator.solve_scalar_from_gradient(
        mesh, 'test_vector', useCache=True, saveCache=True
    )
    
    # Method 2: Using direct least squares approach
    print("Method 2: Direct least squares approach")
    reconstructed_scalar_2 = tetraOperator.solve_scalar_from_gradient_lsq(
        mesh, 'test_vector', useCache=True, saveCache=True
    )
    
    # Method 3: Using combined approach
    print("Method 3: Combined approach")
    reconstructed_scalar_3, method_used = tetraOperator.solve_scalar_from_gradient_combined(
        mesh, 'test_vector', useCache=True, saveCache=True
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
    
    return mesh, reconstructed_scalar_1, reconstructed_scalar_2, reconstructed_scalar_3

if __name__ == "__main__":
    mesh, scalar_1, scalar_2, scalar_3 = test_scalar_from_gradient()
    print("\nTest completed successfully!") 