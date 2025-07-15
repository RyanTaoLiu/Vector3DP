import pyvista as pv
import numpy as np
import potpourri3d as pp3d
import tetgen

# === Step 1: 加载四面体网格 ===
sph = pv.Sphere()
tet = tetgen.TetGen(sph)
tet.tetrahedralize(order=1, mindihedral=20, minratio=1.5)
mesh = tet.grid

# === Step 2: 提取节点与四面体 ===
points = mesh.points  # (N, 3)
tets = mesh.cells_dict[pv.CellType.TETRA].reshape(-1, 4)

# === Step 3: 将四面体转成三角面 ===
face_list = []
for tet in tets:
    v0, v1, v2, v3 = tet
    face_list.extend([
        [v0, v1, v2],
        [v0, v1, v3],
        [v0, v2, v3],
        [v1, v2, v3],
    ])
faces = np.array(face_list)

# 去重面（推荐）
faces = np.unique(np.sort(faces, axis=1), axis=0)

# === Step 4: 调用 potpourri3d 的 heat method solver ===
solver = pp3d.MeshHeatMethodDistanceSolver(points, faces)

source_index = 0  # 你可以替换成其他节点索引
dists = solver.compute_distance(source_index)  # 返回所有点到 source 的 geodesic 距离

# === Step 5: 构建 surface mesh 用于可视化 ===
poly_faces = np.hstack([[3] * len(faces), faces.flatten()])  # PyVista 面格式：[3, i0, i1, i2, 3, i0, i1, i2, ...]
plot_mesh = pv.PolyData(points, poly_faces)
plot_mesh["geodesic_dist"] = dists

# === Step 6: 可视化 ===
plot_mesh.plot(cmap="plasma", scalars="geodesic_dist", show_edges=True)