from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pymeshlab
import pyvista as pv


def _tri_polydata(mesh: pv.DataSet) -> pv.PolyData:
    if isinstance(mesh, pv.MultiBlock):
        blocks = [block.extract_surface(algorithm="dataset_surface").triangulate() for block in mesh if block is not None]
        mesh = blocks[0]
        for block in blocks[1:]:
            mesh = mesh.merge(block)
    elif not isinstance(mesh, pv.PolyData):
        mesh = mesh.extract_surface(algorithm="dataset_surface")
    return mesh.triangulate()


def _to_meshlab_mesh(mesh: pv.PolyData) -> pymeshlab.Mesh:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if faces.size == 0:
        raise ValueError("Input mesh has no faces.")
    faces = faces.reshape(-1, 4)
    if not np.all(faces[:, 0] == 3):
        raise ValueError("Input mesh must be triangular.")
    return pymeshlab.Mesh(
        vertex_matrix=np.asarray(mesh.points, dtype=np.float64),
        face_matrix=faces[:, 1:4],
    )


def _from_meshlab_current(ms: pymeshlab.MeshSet) -> pv.PolyData:
    mesh = ms.current_mesh()
    vertices = mesh.vertex_matrix()
    faces = mesh.face_matrix()
    if faces.size == 0:
        return pv.PolyData(vertices)
    faces_pv = np.column_stack([np.full(faces.shape[0], 3), faces]).reshape(-1)
    return pv.PolyData(vertices, faces_pv).triangulate()


def simplify_marching_cube(mesh: pv.PolyData) -> pv.PolyData:
    ms = pymeshlab.MeshSet()
    ms.add_mesh(_to_meshlab_mesh(mesh), "mesh")
    ms.meshing_decimation_edge_collapse_for_marching_cube_meshes()
    return _from_meshlab_current(ms)


def isotropic_remesh(mesh: pv.PolyData, targetlen: float, iterations: int) -> pv.PolyData:
    ms = pymeshlab.MeshSet()
    ms.add_mesh(_to_meshlab_mesh(mesh), "mesh")
    ms.meshing_isotropic_explicit_remeshing(
        targetlen=pymeshlab.PureValue(targetlen),
        iterations=int(iterations),
        adaptive=False,
        selectedonly=False,
        checksurfdist=False,
        splitflag=True,
        collapseflag=True,
        swapflag=True,
        smoothflag=True,
        reprojectflag=True,
    )
    return _from_meshlab_current(ms)


def _triangle_edge_lengths(mesh: pv.PolyData) -> np.ndarray:
    faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 4)[:, 1:4]
    points = np.asarray(mesh.points, dtype=float)
    if faces.size == 0:
        return np.empty((0,), dtype=float)
    a = np.linalg.norm(points[faces[:, 0]] - points[faces[:, 1]], axis=1)
    b = np.linalg.norm(points[faces[:, 1]] - points[faces[:, 2]], axis=1)
    c = np.linalg.norm(points[faces[:, 2]] - points[faces[:, 0]], axis=1)
    return np.column_stack([a, b, c]).reshape(-1)


def _triangle_aspect_ratio(mesh: pv.PolyData) -> np.ndarray:
    faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 4)[:, 1:4]
    points = np.asarray(mesh.points, dtype=float)
    if faces.size == 0:
        return np.empty((0,), dtype=float)
    p0, p1, p2 = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    a = np.linalg.norm(p1 - p0, axis=1)
    b = np.linalg.norm(p2 - p1, axis=1)
    c = np.linalg.norm(p0 - p2, axis=1)
    area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    longest = np.maximum.reduce([a, b, c])
    altitude = 2.0 * area / np.maximum(longest, 1e-12)
    return longest / np.maximum(altitude, 1e-12)


def print_stats(name: str, mesh: pv.PolyData) -> None:
    edge_lengths = _triangle_edge_lengths(mesh)
    aspect = _triangle_aspect_ratio(mesh)
    print(f"\n[{name}]")
    print(f"points={mesh.n_points}, cells={mesh.n_cells}")
    if edge_lengths.size:
        print(
            "edge_length: "
            f"min={edge_lengths.min():.6g}, mean={edge_lengths.mean():.6g}, "
            f"p95={np.percentile(edge_lengths, 95):.6g}, max={edge_lengths.max():.6g}"
        )
    if aspect.size:
        print(
            "aspect_ratio(longest_edge/altitude): "
            f"mean={aspect.mean():.6g}, p95={np.percentile(aspect, 95):.6g}, "
            f"max={aspect.max():.6g}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare MeshLab marching-cube simplification and isotropic remeshing on a layer mesh."
    )
    parser.add_argument("input", type=Path, help="Input PolyData/MultiBlock file, e.g. .vtk/.vtp/.vtm")
    parser.add_argument("--targetlen", type=float, required=True, help="Isotropic remesh target edge length.")
    parser.add_argument("--iterations", type=int, default=10, help="Isotropic remesh iterations.")
    parser.add_argument("--outdir", type=Path, default=Path("tmp/remesh_eval"), help="Output directory.")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    original = _tri_polydata(pv.read(args.input))

    collapsed = simplify_marching_cube(original)
    remeshed = isotropic_remesh(original, args.targetlen, args.iterations)
    collapsed_remeshed = isotropic_remesh(collapsed, args.targetlen, args.iterations)

    outputs = {
        "original": original,
        "marching_cube_collapse": collapsed,
        "isotropic_remesh": remeshed,
        "collapse_then_remesh": collapsed_remeshed,
    }

    for name, mesh in outputs.items():
        print_stats(name, mesh)
        mesh.save(args.outdir / f"{name}.vtp")

    print(f"\nSaved outputs to: {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
