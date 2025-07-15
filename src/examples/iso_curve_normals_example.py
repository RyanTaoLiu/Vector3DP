"""
Example: Computing Surface Normals for Iso-Curves

This example demonstrates how to generate iso-curves on a surface and compute
their surface normals, tangents, and binormals.
"""

import numpy as np
import pyvista as pv
import sys
import os

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from algorithms.toolpathGeneration.ContourToolpathGerneration import ContourToolpathGerneration

def example_iso_curve_normals():
    """
    Example: Generate iso-curves and compute their surface normals.
    """
    print("=== Iso-Curve Normals Example ===")
    
    # Create a simple surface (sphere)
    sphere = pv.Sphere(radius=1.0, center=(0, 0, 0))
    
    # Create the toolpath generator
    generator = ContourToolpathGerneration()
    generator.toolpath_width = 0.2
    generator.need_remesh = False
    
    # Generate toolpath with normals
    toolpath_with_normals = generator.generate_toolpath(sphere)
    
    print(f"Generated {len(toolpath_with_normals)} iso-curves")
    
    # Analyze each iso-curve
    for layer_idx, iso_curve in toolpath_with_normals.items():
        print(f"\nIso-curve {layer_idx}:")
        print(f"  Points: {iso_curve.n_points}")
        print(f"  Cells: {iso_curve.n_cells}")
        
        # Get normals at specific points
        if iso_curve.n_points > 0:
            # Get normal at first point
            normal = generator.get_iso_curve_normal_at_point(iso_curve, 0)
            tangent = generator.get_iso_curve_tangent_at_point(iso_curve, 0)
            binormal = generator.get_iso_curve_binormal_at_point(iso_curve, 0)
            
            print(f"  First point normal: {normal}")
            print(f"  First point tangent: {tangent}")
            print(f"  First point binormal: {binormal}")
            
            # Verify orthogonality
            dot_n_t = np.dot(normal, tangent)
            dot_n_b = np.dot(normal, binormal)
            dot_t_b = np.dot(tangent, binormal)
            
            print(f"  Normal-Tangent dot product: {dot_n_t:.6f} (should be ~0)")
            print(f"  Normal-Binormal dot product: {dot_n_b:.6f} (should be ~0)")
            print(f"  Tangent-Binormal dot product: {dot_t_b:.6f} (should be ~0)")
    
    return toolpath_with_normals

def visualize_iso_curves_with_normals(toolpath_dict):
    """
    Visualize iso-curves with their surface normals.
    """
    print("\nVisualizing iso-curves with normals...")
    
    # Create a plotter
    plotter = pv.Plotter()
    
    # Add the original surface
    sphere = pv.Sphere(radius=1.0, center=(0, 0, 0))
    plotter.add_mesh(sphere, color='lightblue', opacity=0.3, show_edges=True)
    
    # Add iso-curves with normals
    colors = ['red', 'green', 'blue', 'yellow', 'purple', 'orange']
    for i, (layer_idx, iso_curve) in enumerate(toolpath_dict.items()):
        if iso_curve.n_points > 0:
            color = colors[i % len(colors)]
            
            # Add the iso-curve
            plotter.add_mesh(iso_curve, color=color, line_width=3)
            
            # Add normal vectors at sample points
            if 'SurfaceNormals' in iso_curve.point_data:
                sample_indices = np.linspace(0, iso_curve.n_points-1, 
                                           min(10, iso_curve.n_points), dtype=int)
                
                for idx in sample_indices:
                    point = iso_curve.points[idx]
                    normal = iso_curve.point_data['SurfaceNormals'][idx]
                    
                    # Scale normal for visualization
                    normal_scaled = normal * 0.1
                    end_point = point + normal_scaled
                    
                    # Add arrow for normal
                    plotter.add_arrows([point], [normal_scaled], color='black', 
                                     mag=1.0, line_width=2)
    
    plotter.show()

def example_custom_surface():
    """
    Example with a custom surface (torus).
    """
    print("\n=== Custom Surface Example ===")
    
    # Create a torus
    torus = pv.ParametricTorus(r_res=50, R_res=50)
    
    # Create the toolpath generator
    generator = ContourToolpathGerneration()
    generator.toolpath_width = 0.3
    generator.need_remesh = False
    
    # Generate toolpath with normals
    toolpath_with_normals = generator.generate_toolpath(torus)
    
    print(f"Generated {len(toolpath_with_normals)} iso-curves on torus")
    
    # Show statistics
    total_points = sum(iso_curve.n_points for iso_curve in toolpath_with_normals.values())
    print(f"Total points across all iso-curves: {total_points}")
    
    return toolpath_with_normals

if __name__ == "__main__":
    # Run examples
    toolpath1 = example_iso_curve_normals()
    toolpath2 = example_custom_surface()
    
    print("\nExamples completed successfully!")
    print("You can visualize the results by calling visualize_iso_curves_with_normals(toolpath_dict)") 