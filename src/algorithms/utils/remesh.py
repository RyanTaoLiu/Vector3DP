import pymeshlab
import pyvista as pv
import numpy as np

def mlMergeVertices(mesh: pv.PolyData, threshold: float = 1.0):
    """
    Merge vertices of a mesh that are closer than a threshold distance.
    
    Parameters:
    - mesh: PyVista PolyData mesh to process
    - threshold: Merging distance as pure value (default 1.0)
    Returns:
    - PyVista PolyData: Mesh with merged vertices
    """
    # Create a new MeshSet
    ms = pymeshlab.MeshSet()
    
    # Convert PyVista mesh to PyMeshLab format
    faces = mesh.faces
    if len(faces) > 0 and faces[0] == 3:  # Triangular faces
        # Remove the vertex count and reshape to (n_faces, 3)
        faces_ml = faces.reshape(-1, 4)[:, 1:4]
    
    # Create PyMeshLab mesh from vertices and faces
    ml_mesh = pymeshlab.Mesh(vertex_matrix=mesh.points, face_matrix=faces_ml)
    
    # Add mesh to MeshSet
    ms.add_mesh(ml_mesh, "mesh")
    
    # Apply merge close vertices filter
    ms.meshing_merge_close_vertices(threshold=pymeshlab.PureValue(threshold))
    
    # Get the processed mesh
    processed_mesh = ms.current_mesh()
    
    # Convert back to PyVista format
    vertices = processed_mesh.vertex_matrix()
    faces_ml = processed_mesh.face_matrix()
    
    # Convert faces back to PyVista format (add vertex count)
    n_faces = faces_ml.shape[0]
    faces_pv = np.column_stack([np.full(n_faces, 3), faces_ml]).flatten()
    
    # Create PyVista PolyData
    return pv.PolyData(vertices, faces_pv)

def mlTurbinSmooth(mesh: pv.PolyData, iterations: int = 10, lambda_: float = 0.5, mu: float = -0.53):
    """
    Smooth a mesh using PyMeshLab's Taubin smoothing filter.

    Parameters:
    - mesh: PyVista PolyData mesh to process
    - iterations: Number of smoothing steps (default 10)
    - lambda_: Lambda parameter for smoothing (default 0.5)
    - mu: Mu parameter for smoothing (default -0.53)

    Returns:
    - PyVista PolyData: Smoothed mesh
    """
    # Convert PyVista mesh to PyMeshLab format
    faces = mesh.faces
    if len(faces) > 0 and faces[0] == 3:  # Triangular faces
        faces_ml = faces.reshape(-1, 4)[:, 1:4]
    ml_mesh = pymeshlab.Mesh(vertex_matrix=mesh.points, face_matrix=faces_ml)

    # Create a new MeshSet and add mesh
    ms = pymeshlab.MeshSet()
    ms.add_mesh(ml_mesh, "mesh")

    # Apply Taubin smoothing
    ms.apply_coord_taubin_smoothing(lambda_=lambda_, mu=mu, stepsmoothnum=iterations)

    # Get the smoothed mesh
    smoothed_mesh = ms.current_mesh()
    vertices = smoothed_mesh.vertex_matrix()
    faces_ml = smoothed_mesh.face_matrix()
    n_faces = faces_ml.shape[0]
    faces_pv = np.column_stack([np.full(n_faces, 3), faces_ml]).flatten()
    return pv.PolyData(vertices, faces_pv)

def mlRemesh(
    mesh: pv.PolyData,
    targetlen: float = 1.0,  
    iterations: int = 10,
    adaptive: bool = False,
    selectedonly: bool = False,
    featuredeg: float = 30,
    checksurfdist: bool = False,
    maxsurfdist: float = 1.0, 
    splitflag: bool = True,
    collapseflag: bool = True,
    swapflag: bool = True,
    smoothflag: bool = True,
    reprojectflag: bool = True,
):
    """
    Remesh a mesh using PyMeshLab's isotropic explicit remeshing filter.
    
    Parameters:
    - targetlen: Target length as PureValue (default 1)
    - iterations: Number of remeshing iterations (default 10)
    - adaptive: Toggle adaptive isotropic remeshing (default False)
    - selectedonly: Remesh only selected faces (default False)
    - featuredeg: Crease angle for feature preservation (default 30)
    - checksurfdist: Check surface distance (default False)
    - maxsurfdist: Max surface deviation as percentage (default 1.0%)
    - splitflag: Include refine step (default True)
    - collapseflag: Include collapse step (default True)
    - swapflag: Include edge-swap step (default True)
    - smoothflag: Include smoothing step (default True)
    - reprojectflag: Include reproject step (default True)
    
    See: https://pymeshlab.readthedocs.io/en/0.1.8/filter_list.html#remeshing_isotropic_explicit_remeshing
    """

    # Create a new MeshSet
    ms = pymeshlab.MeshSet()
    
    # Convert PyVista mesh to PyMeshLab format
    # PyVista faces include the number of vertices per face as the first element
    # PyMeshLab expects faces without this count
    faces = mesh.faces
    if len(faces) > 0 and faces[0] == 3:  # Triangular faces
        # Remove the vertex count and reshape to (n_faces, 3)
        faces_ml = faces.reshape(-1, 4)[:, 1:4]
    else:
        print("Mesh is not triangular, return original mesh")
        print(f"Mesh faces: {faces}")
        return None
    
    # Create PyMeshLab mesh from vertices and faces
    ml_mesh = pymeshlab.Mesh(vertex_matrix=mesh.points, face_matrix=faces_ml)
    
    # Add mesh to MeshSet
    ms.add_mesh(ml_mesh, "mesh")
    
    # Apply remeshing filter using the correct method
    ms.meshing_isotropic_explicit_remeshing(
        targetlen=pymeshlab.PureValue(targetlen),
        iterations=iterations,
        adaptive=adaptive,
        selectedonly=selectedonly,
        featuredeg=featuredeg,
        checksurfdist=checksurfdist,
        maxsurfdist=pymeshlab.PercentageValue(maxsurfdist),
        splitflag=splitflag,
        collapseflag=collapseflag,
        swapflag=swapflag,
        smoothflag=smoothflag,
        reprojectflag=reprojectflag,
    )
    
    # Get the remeshed mesh
    remeshed_mesh = ms.current_mesh()
    
    # Convert back to PyVista format
    vertices = remeshed_mesh.vertex_matrix()
    faces_ml = remeshed_mesh.face_matrix()
    
    # Convert faces back to PyVista format (add vertex count)
    n_faces = faces_ml.shape[0]
    faces_pv = np.column_stack([np.full(n_faces, 3), faces_ml]).flatten()
    
    # Create PyVista PolyData
    return pv.PolyData(vertices, faces_pv)


def test_remesh():
    """
    Test function to demonstrate usage of mlRemesh.
    Creates a simple sphere mesh, remeshes it, and returns both original and remeshed.
    """
    # Create a simple test mesh (sphere)
    original_mesh = pv.Sphere(radius=1.0, center=(0, 0, 0), theta_resolution=20, phi_resolution=20)
    
    print(f"Original mesh: {original_mesh.n_points} points, {original_mesh.n_cells} cells")
    
    # Remesh with default parameters
    remeshed_mesh = mlRemesh(original_mesh, iterations=5)
    
    print(f"Remeshed mesh: {remeshed_mesh.n_points} points, {remeshed_mesh.n_cells} cells")
    
    return original_mesh, remeshed_mesh


def test_merge_vertices():
    """
    Test function to demonstrate usage of mlMergeVertices.
    Creates a simple sphere mesh with duplicate vertices, merges them, and returns both original and processed.
    """
    # Create a simple test mesh (sphere)
    original_mesh = pv.Sphere(radius=1.0, center=(0, 0, 0), theta_resolution=20, phi_resolution=20)
    
    print(f"Original mesh: {original_mesh.n_points} points, {original_mesh.n_cells} cells")
    
    # Merge vertices with default parameters
    merged_mesh = mlMergeVertices(original_mesh, threshold=1.0)
    
    print(f"Merged mesh: {merged_mesh.n_points} points, {merged_mesh.n_cells} cells")
    
    return original_mesh, merged_mesh


if __name__ == "__main__":
    # Run tests if file is executed directly
    print("Testing remeshing...")
    original, remeshed = test_remesh()
    print("Remeshing test completed successfully!")
    
    print("\nTesting vertex merging...")
    original2, merged = test_merge_vertices()
    print("Vertex merging test completed successfully!")




