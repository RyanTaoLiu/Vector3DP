"""
Example: Scalar Field Reconstruction from Vector Field

This example demonstrates how to reconstruct a scalar field from a given vector field
using the inverse of hodge_decompose. This is useful in various applications like:
- Potential field reconstruction
- Pressure field computation from velocity
- Temperature field from heat flux
"""

import numpy as np
import pyvista as pv
import sys
import os

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from algorithms.tools.tetraOperator import tetraOperator

def example_potential_field():
    """
    Example: Reconstruct a potential field from a conservative vector field.
    """
    print("=== Potential Field Reconstruction Example ===")
    
    # Create a mesh (sphere for this example)
    sphere = pv.Sphere(radius=1.0, center=(0, 0, 0))
    mesh = sphere.tetrahedralize()
    
    # Create a conservative vector field (gradient of a potential)
    points = mesh.points
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    
    # Define a potential function: φ = exp(-(x² + y² + z²))
    potential = np.exp(-(x**2 + y**2 + z**2))
    
    # Compute its gradient: ∇φ = -2 * [x, y, z] * exp(-(x² + y² + z²))
    gradient_x = -2 * x * potential
    gradient_y = -2 * y * potential
    gradient_z = -2 * z * potential
    vector_field = np.column_stack([gradient_x, gradient_y, gradient_z])
    
    # Add to mesh
    mesh.point_data['potential'] = potential
    mesh.point_data['vector_field'] = vector_field
    
    print(f"Mesh: {mesh.n_points} points, {mesh.n_cells} cells")
    
    # Reconstruct the potential from the vector field
    reconstructed_potential, method = tetraOperator.solve_scalar_from_gradient_combined(
        mesh, 'vector_field'
    )
    
    # Compare results
    error = np.linalg.norm(reconstructed_potential - potential) / np.linalg.norm(potential)
    print(f"Reconstruction error: {error:.6f}")
    print(f"Method used: {method}")
    
    # Add reconstructed potential to mesh
    mesh.point_data['reconstructed_potential'] = reconstructed_potential
    
    return mesh

def example_heat_flux_to_temperature():
    """
    Example: Reconstruct temperature field from heat flux vector field.
    """
    print("\n=== Heat Flux to Temperature Example ===")
    
    # Create a cube mesh
    cube = pv.Cube()
    mesh = cube.tetrahedralize()
    
    # Create a heat flux field (simulating heat flow from center)
    points = mesh.points
    center = np.array([0.0, 0.0, 0.0])
    
    # Heat flux: q = -k * ∇T, where k is thermal conductivity
    # For this example, we'll create a heat flux field and reconstruct temperature
    distances = np.linalg.norm(points - center, axis=1)
    
    # Create a heat flux field pointing outward from center
    heat_flux = np.zeros_like(points)
    for i in range(len(points)):
        if distances[i] > 1e-6:  # Avoid division by zero
            direction = (points[i] - center) / distances[i]
            # Heat flux magnitude decreases with distance
            magnitude = 1.0 / (1.0 + distances[i]**2)
            heat_flux[i] = magnitude * direction
    
    # Add to mesh
    mesh.point_data['heat_flux'] = heat_flux
    
    print(f"Mesh: {mesh.n_points} points, {mesh.n_cells} cells")
    
    # Reconstruct temperature field from heat flux
    # Note: In real applications, you'd need to account for thermal conductivity
    reconstructed_temperature, method = tetraOperator.solve_scalar_from_gradient_combined(
        mesh, 'heat_flux'
    )
    
    print(f"Temperature reconstruction completed using {method} method")
    
    # Add reconstructed temperature to mesh
    mesh.point_data['reconstructed_temperature'] = reconstructed_temperature
    
    return mesh

def visualize_results(mesh, field_name):
    """
    Visualize the results using PyVista.
    """
    print(f"\nVisualizing {field_name}...")
    
    # Create a plotter
    plotter = pv.Plotter()
    
    # Add the mesh with the scalar field
    plotter.add_mesh(mesh, scalars=field_name, show_edges=True)
    
    # Add vector field if available
    if 'vector_field' in mesh.point_data:
        plotter.add_arrows(mesh.points, mesh.point_data['vector_field'], 
                          mag=0.1, color='red')
    
    plotter.show()

if __name__ == "__main__":
    # Run examples
    mesh1 = example_potential_field()
    mesh2 = example_heat_flux_to_temperature()
    
    print("\nExamples completed successfully!")
    print("You can visualize the results by calling visualize_results(mesh, 'field_name')") 