from collections import defaultdict

import pyvista as pv

from utils.meshType import coerce_mesh_type


class MeshItem:
    """Represents a single mesh in the tree."""

    POINT_FIELD_PREFIX = "p:"
    CELL_FIELD_PREFIX = "c:"
    LEGACY_POINT_FIELD_PREFIX = "point_based:"
    LEGACY_CELL_FIELD_PREFIX = "cell_based:"

    def __init__(self, pv_mesh, mesh_name, mesh_type, parent=None):
        self.pv_mesh = pv_mesh if pv_mesh is not None else pv.PolyData()
        self.pv_actor = None
        self.pv_vector_actor = None
        self.mesh_name = mesh_name
        self.mesh_type = coerce_mesh_type(mesh_type)
        self.visible = True
        self.display_mode = "surface"
        self.layer_display_stride = 1
        self.info = self._extract_info()
        self.parent = parent
        self.children = []
        self.active_scalars_name = self.set_active_scalars_name()

    def display_mesh(self):
        """Return a sparse view without modifying the algorithm/export input."""
        mesh = self.pv_mesh
        if not isinstance(mesh, pv.MultiBlock):
            return mesh
        if self.active_scalars_name in mesh.keys():
            return mesh[self.active_scalars_name]
        stride = max(1, self.layer_display_stride)
        if stride == 1:
            return mesh
        preview = pv.MultiBlock()
        for i in range(0, len(mesh), stride):
            preview.append(mesh[i], name=mesh.get_block_name(i))
        return preview

    @classmethod
    def encode_field_reference(cls, association, name):
        if association == "point":
            return f"{cls.POINT_FIELD_PREFIX}{name}"
        if association == "cell":
            return f"{cls.CELL_FIELD_PREFIX}{name}"
        return name

    @classmethod
    def decode_field_reference(cls, name):
        if not name or name == "None":
            return None, None
        if name.startswith(cls.POINT_FIELD_PREFIX):
            return "point", name[len(cls.POINT_FIELD_PREFIX) :]
        if name.startswith(cls.CELL_FIELD_PREFIX):
            return "cell", name[len(cls.CELL_FIELD_PREFIX) :]
        if name.startswith(cls.LEGACY_POINT_FIELD_PREFIX):
            return "point", name[len(cls.LEGACY_POINT_FIELD_PREFIX) :]
        if name.startswith(cls.LEGACY_CELL_FIELD_PREFIX):
            return "cell", name[len(cls.LEGACY_CELL_FIELD_PREFIX) :]
        return None, name

    def resolve_field_reference(self, name=None):
        mesh = self.pv_mesh
        if name is None:
            name = self.active_scalars_name
        if name is None or mesh is None or isinstance(mesh, pv.MultiBlock):
            return None, None

        association, raw_name = self.decode_field_reference(name)
        if association == "point":
            return ("point", raw_name) if raw_name in mesh.point_data else (None, None)
        if association == "cell":
            return ("cell", raw_name) if raw_name in mesh.cell_data else (None, None)
        if raw_name in mesh.point_data:
            return "point", raw_name
        if raw_name in mesh.cell_data:
            return "cell", raw_name
        return None, None

    def set_active_scalars_name(self, name=None):
        if isinstance(self.pv_mesh, (pv.PolyData, pv.UnstructuredGrid)):
            if name is None:
                active_name = self.pv_mesh.active_scalars_name
                if active_name in self.pv_mesh.point_data:
                    return self.encode_field_reference("point", active_name)
                if active_name in self.pv_mesh.cell_data:
                    return self.encode_field_reference("cell", active_name)
                return active_name

            association, raw_name = self.decode_field_reference(name)
            if association is None and raw_name is not None:
                self.pv_mesh.set_active_scalars(raw_name)
            return name
        return None

    def field_components(self, name=None):
        mesh = self.pv_mesh
        if mesh is None or isinstance(mesh, pv.MultiBlock):
            return 0

        association, raw_name = self.resolve_field_reference(name)
        if association == "point":
            return mesh.point_data[raw_name].GetNumberOfComponents()
        if association == "cell":
            return mesh.cell_data[raw_name].GetNumberOfComponents()
        return 0

    def is_vector_field(self, name=None):
        return self.field_components(name) == 3

    def _extract_info(self):
        if isinstance(self.pv_mesh, (pv.PolyData, pv.UnstructuredGrid)):
            return {
                "n_points": self.pv_mesh.n_points,
                "n_cells": self.pv_mesh.n_cells,
            }
        if isinstance(self.pv_mesh, pv.MultiBlock):
            return {"n_blocks": len(self.pv_mesh)}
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
        if mesh is None or isinstance(mesh, pv.MultiBlock):
            return {}
        container = mesh.point_data
        groups = defaultdict(list)
        for name, arr in container.items():
            n_comp = arr.GetNumberOfComponents()
            if n_comp == 1:
                groups["point_scalar"].append(name)
            elif n_comp == 3:
                groups["point_vector"].append(name)
            elif n_comp in (6, 9):
                groups["point_tensor"].append(name)
            else:
                groups[f"point_{n_comp}-comp"].append(name)

        container = mesh.cell_data
        for name, arr in container.items():
            n_comp = arr.GetNumberOfComponents()
            if n_comp == 1:
                groups["cell_scalar"].append(name)
            elif n_comp == 3:
                groups["cell_vector"].append(name)
            elif n_comp in (6, 9):
                groups["cell_tensor"].append(name)
            else:
                groups[f"cell_{n_comp}-comp"].append(name)
        return groups

    def list_field_references(self) -> list[str]:
        mesh = self.pv_mesh
        if mesh is None or isinstance(mesh, pv.MultiBlock):
            return []

        field_names = []
        for name in mesh.point_data.keys():
            field_names.append(self.encode_field_reference("point", name))
        for name in mesh.cell_data.keys():
            field_names.append(self.encode_field_reference("cell", name))
        return field_names
