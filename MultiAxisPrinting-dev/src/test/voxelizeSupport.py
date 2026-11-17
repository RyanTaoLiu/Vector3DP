import numpy as np
import pyvista as pv
import open3d as o3d
from pathlib import Path
from scipy.spatial import KDTree
import PIL.Image as Image
# -----------------------------
# 输入路径
# -----------------------------
path_mesh = r'E:\2025\MultiAxisPrinting\MultiAxisPrinting\src\test\fertility_wi_support\fertility.xyz'
path_support = r'E:\2025\MultiAxisPrinting\MultiAxisPrinting\src\test\fertility_wi_support\fertility_support.xyz'
out_vtk = 'E:\2025\MultiAxisPrinting\MultiAxisPrinting\src\test\fertility_wi_support\voxel_grid.vtk'

mesh_points = np.loadtxt(path_mesh)
mesh_support_points = np.loadtxt(path_support)

mesh = pv.PolyData(mesh_points)
mesh_support = pv.PolyData(mesh_support_points)
mesh_all = mesh + mesh_support

AABB = np.array(mesh_all.bounds).reshape(3,2).T 
mesh.points -= AABB[0] 
mesh_support.points -= AABB[0] 
mesh_all.points -= AABB[0] 

dim = np.asarray(AABB[1]-AABB[0]).astype(int) + 1 
voxel_grid = pv.ImageData(dimensions=dim)
voxel_grid.point_data['status'] = np.zeros(voxel_grid.n_points)
points = voxel_grid.points 


points = voxel_grid.points  # (N,3) 体素“点位”，N=voxel_grid.n_points

# 1) 支撑的邻域命中（半径 r）
r = 0.75  # 单位要和 points / mesh 同单位一致
tree_sup = KDTree(mesh_support.points)
idxs_sup = tree_sup.query_ball_point(points, r=r)

# 列表 -> 布尔掩码：有命中就 True
support_mask = np.fromiter((len(ix) > 0 for ix in idxs_sup), dtype=bool, count=points.shape[0])
support_mask = np.where(support_mask)[0]

# 2) 主体网格的邻域命中
tree_mesh = KDTree(mesh.points)
idxs_mesh = tree_mesh.query_ball_point(points, r=r)
mesh_mask = np.fromiter((len(ix) > 0 for ix in idxs_mesh), dtype=bool, count=points.shape[0])
mesh_mask = np.where(mesh_mask)[0]

# 3) 写 status（先支撑=2；主体=1 但不覆盖支撑）
status = np.zeros(points.shape[0], dtype=np.int8)
status[support_mask] = 2
status[mesh_mask] = 1  


voxel_grid.point_data['status'] = status

nx, ny, nz = voxel_grid.dimensions  # 点数维度
status = voxel_grid.point_data['status'].astype(np.int8)
assert status.size == nx*ny*nz
S = status.reshape((nx, ny, nz), order='F')

S1 = (S == 1)
S2 = (S == 2)

def forward_exists(A, axis):
    """当前位置之后(严格更远)是否存在 True"""
    # 后缀累计 any：当前位置及之后
    suffix_any = np.flip(np.cumsum(np.flip(A, axis=axis), axis=axis) > 0, axis=axis)
    # 去掉当前位置，保证严格在之后
    out = np.roll(suffix_any, -1, axis=axis)
    # 最后一层清 False（因为没有更远）
    sl = [slice(None)]*3; sl[axis] = -1
    out[tuple(sl)] = False
    return out

def backward_exists(A, axis):
    """当前位置之前(严格更近)是否存在 True"""
    prefix_any = (np.cumsum(A, axis=axis) > 0)  # 当前及之前
    out = np.roll(prefix_any, 1, axis=axis)     # 去掉当前位置
    # 第一层清 False（因为没有更近）
    sl = [slice(None)]*3; sl[axis] = 0
    out[tuple(sl)] = False
    return out

# 六个方向是否存在 status==1
Xp = forward_exists(S1, axis=0)
Xm = backward_exists(S1, axis=0)
Yp = forward_exists(S1, axis=1)
Ym = backward_exists(S1, axis=1)
Zp = forward_exists(S1, axis=2)
Zm = backward_exists(S1, axis=2)

# 条件：必须是 status==2，且六个方向都能“看到”至少一个 1
meet = S2 & Xp & Xm & Yp & Ym & Zp & Zm
# meet = S2 & Xp & Xm

# 取出这些点（索引、坐标、保存）
ijk = np.argwhere(meet)
if ijk.size:
    flat = np.ravel_multi_index((ijk[:,0], ijk[:,1], ijk[:,2]), (nx, ny, nz), order='F')
    pts = voxel_grid.points[flat]
    sel = pv.PolyData(pts)
    sel["status"] = voxel_grid.point_data['status'][flat]  # 都是 2
    sel.save("status2_with_ray_hits_6dirs.vtp")
    sel.plot()
    print(f"找到 {len(flat)} 个满足“六个射线方向均存在 status==1”的点。")
    voxel_grid.point_data['status'][flat] = 3
else:
    print("没有满足条件的点。")

flat_idx = np.flatnonzero(meet.ravel())
pts = voxel_grid.points[flat_idx]


#p = pv.Plotter()
# p.add_mesh(voxel_grid, opacity=0.05, color="lightgray", show_edges=False)  # 整个体素网格淡显
# p.add_mesh(sel, color="red", point_size=10, render_points_as_spheres=True) # 满足条件的点
#p.show()

voxel_grid.save('voxel_grid.vtk')

