import pyvista as pv
from collections import defaultdict
from utils.meshType import coerce_mesh_type

class MeshItem:
    """Represents a single mesh in the tree."""
    def __init__(self, pv_mesh, mesh_name, mesh_type, parent=None):
        self.pv_mesh = pv_mesh if pv_mesh is not None else pv.PolyData()
        self.pv_actor = None  # Set by viewer
        self.pv_vector_actor = None  # Optional overlay actor for vector glyphs
        self.mesh_name = mesh_name # unique name
        self.mesh_type = coerce_mesh_type(mesh_type)
        self.visible = True
        self.display_mode = 'surface'  # 'surface', 'wireframe', 'points'
        self.info = self._extract_info()
        self.parent = parent
        self.children = []
        self.active_scalars_name = self.set_active_scalars_name()

    def set_active_scalars_name(self, name=None):
        if isinstance(self.pv_mesh, pv.PolyData) or isinstance(self.pv_mesh, pv.UnstructuredGrid):
            if name is None:
                return self.pv_mesh.active_scalars_name
            else:
                self.pv_mesh.set_active_scalars(name)
                return name
        return None

    def field_components(self, name=None):
        mesh = self.pv_mesh
        if name is None:
            name = self.active_scalars_name
        if name is None or mesh is None or isinstance(mesh, pv.MultiBlock):
            return 0
        if name in mesh.point_data:
            return mesh.point_data[name].GetNumberOfComponents()
        if name in mesh.cell_data:
            return mesh.cell_data[name].GetNumberOfComponents()
        return 0

    def is_vector_field(self, name=None):
        return self.field_components(name) == 3

    def _extract_info(self):
        if isinstance(self.pv_mesh, pv.PolyData) or isinstance(self.pv_mesh, pv.UnstructuredGrid):
            return {
                'n_points': self.pv_mesh.n_points,
                'n_cells': self.pv_mesh.n_cells,
            }
        elif isinstance(self.pv_mesh, pv.MultiBlock):
            return {'n_blocks': len(self.pv_mesh)}
        return {}

    def child_count(self):
        return len(self.children)

    def child(self, row):
        return self.children[row]

    def row(self):
        if self.parent:
            return self.parent.children.index(self)
        return 0

    def add_child(self, item):
        self.children.append(item)
        item.parent = self

    def list_field_names(self) -> dict[str, list[str]]:
        mesh = self.pv_mesh
        if mesh is None:
            return {}
        container = mesh.point_data
        groups = defaultdict(list)
        for name, arr in container.items():
            n_comp = arr.GetNumberOfComponents()  # 等价于 vtkDataArray.GetNumberOfComponents()
            if n_comp == 1:
                groups["point_scalar"].append(name)
            elif n_comp == 3:
                groups["point_vector"].append(name)
            elif n_comp in (6, 9):
                groups["point_tensor"].append(name)
            else:
                groups[f"point_{n_comp}-comp"].append(name)  # 其它分量数
        
        container = mesh.cell_data
        for name, arr in container.items():
            n_comp = arr.GetNumberOfComponents()  # 等价于 vtkDataArray.GetNumberOfComponents()
            if n_comp == 1:
                groups["cell_scalar"].append(name)
            elif n_comp == 3:
                groups["cell_vector"].append(name)
            elif n_comp in (6, 9):
                groups["cell_tensor"].append(name)
            else:
                groups[f"cell_{n_comp}-comp"].append(name)  # 其它分量数
        return groups
