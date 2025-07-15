import pyvista as pv
import numpy as np
import tetgen

def is_multiblock(obj):
    """
    检查对象是否是 pyvista.MultiBlock 类型
    """
    if isinstance(obj, pv.MultiBlock):
        print(f"[INFO] Result is MultiBlock with {len(obj)} blocks.")
        return True
    else:
        print(f"[INFO] Result is a single {type(obj)}.")
        return False

mesh = pv.Sphere()

# tetrahedralize
tet = tetgen.TetGen(mesh)
tet.tetrahedralize(order=1, mindihedral=20, minratio=1.5)
tetMesh = tet.grid
# add scalar
tetMesh.point_data['slicer_value'] = tetMesh.points[:, 2]
layerIsoValue = np.linspace(0, 1, 30, dtype=np.float32)
layers = tetMesh.contour(layerIsoValue, scalars='slicer_value')

# 测试是否 MultiBlock
if is_multiblock(layers):
    layersDict = {i: layers[i] for i in range(len(layers))}
else:
    layersDict = {0: layers}

plt = pv.Plotter()
plt.add_mesh(layers)
plt.add_mesh(mesh, style='wireframe')
plt.show()