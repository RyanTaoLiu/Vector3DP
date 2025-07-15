from typing import get_origin, get_args, Literal, Annotated
from pathlib import Path
from enum import Enum
from meshio import Mesh
import pyvista as pv
from pyqtgraph.parametertree import ParameterTree, Parameter
from pydantic import BaseModel
from utils.meshType import meshType, MESH_INPUT

def safe_issubclass(tp, cls) -> bool:
    if isinstance(cls, Annotated):
        cls = cls.__origin__
    try:
        return isinstance(tp, type) and issubclass(tp, cls)
    except TypeError:
        return False

class ParameterHandler:
    def match(self, annotation, metadata): pass
    def build(self, name, default, info, model): pass
    def post_process(self, param, widget): pass

class LiteralHandler(ParameterHandler):
    def match(self, annotation, metadata):
        return get_origin(annotation) is Literal
    def build(self, name, default, info, model):
        annotation, metadata = info.annotation, info.metadata
        values = list(get_args(annotation))
        return {"name": name, 
                "type": "list", 
                "value": default or values[0], 
                "limits": values}

class EnumHandler(ParameterHandler):
    def match(self, annotation, metadata):
        return safe_issubclass(annotation, Enum)
    def build(self, name, default, info, model):
        annotation, metadata = info.annotation, info.metadata
        values = [m.value for m in annotation]
        return {"name": name, 
                "type": "list", 
                "value": default or values[0], 
                "limits": values}

class PathHandler(ParameterHandler):
    def match(self, annotation, metadata):
        return safe_issubclass(annotation, Path)
    def build(self, name, default, info, model):
        annotation, metadata = info.annotation, info.metadata
        extra = info.json_schema_extra or {}

        default_dict = {"name": name, 
                        "type": "file", 
                        "value": str(default) if default else ""}
        default_dict.update(extra)

        if metadata is None:
            return default_dict
        else:
            path_type = metadata[0].path_type
            if path_type == 'savepath':
                default_dict['type'] = 'file'
                default_dict['fileMode'] = 'AnyFile'
                default_dict['acceptMode'] = 'AcceptSave'
            if default_dict['type'] == 'new':
                default_dict['type'] = 'file'
            return default_dict

class MeshHandler(ParameterHandler):
    def match(self, annotation, metadata):
        return safe_issubclass(annotation, MESH_INPUT)

    def build(self, name, default, info, model):
        annotation, metadata = info.annotation, info.metadata
        if isinstance(default, list):
            default = [it.name for it in default]
        else:
            default = default.name
            
        if model:
            meshes = model.get_meshes_by_mesh_type(default)
            mesh_names = [it.mesh_name for it in meshes]
            return {"name": name, 
                    "type": "list", 
                    "value": mesh_names[0], 
                    "limits": mesh_names}

    def post_process(self, param, widget):
        try:
            mesh = pv.read(param.value())
        except Exception as e:
            print("Mesh load failed:", e)
            return
        root = param.parent()
        for child in root.children():
            if child.name() == "point_data":
                keys = list(mesh.point_data.keys())
                child.setLimits(keys)
                if keys: child.setValue(keys[0])
            if child.name() == "cell_data":
                keys = list(mesh.cell_data.keys())
                child.setLimits(keys)
                if keys: child.setValue(keys[0])

class DefaultHandler(ParameterHandler):
    def match(self, annotation, metadata): return True
    def build(self, name, default, annotation, metadata):
        typemap = {int: "int", float: "float", bool: "bool"}
        typ = typemap.get(annotation, "str")
        return {"name": name, "type": typ, "value": default}

class PydanticParameterWidget:
    def __init__(self, model_cls, mesh_model):
        self.model_cls = model_cls
        self.mesh_model = mesh_model
        self.tree, self.root = self._build_tree(model_cls)

    def widget(self): return self.tree
    def limits(self): return self.root.value()

    _handlers = [
        MeshHandler(),
        PathHandler(),

        LiteralHandler(),
        EnumHandler(),
        DefaultHandler()]

    def _resolve_handler(self, info):
        annotation, metadata = info.annotation, info.metadata
        for h in self._handlers:
            if h.match(annotation, metadata):
                return h
        return DefaultHandler()

    def _build_tree(self, model_cls):
        instance = model_cls()
        children = []
        post_hooks = []

        for name, info in model_cls.model_fields.items():
            default = getattr(instance, name, info.default)
            handler = self._resolve_handler(info)
            param_dict = handler.build(name, default, info, self.mesh_model)
            param_dict["_handler"] = handler  # 为后处理器存引用
            children.append(param_dict)

        root = Parameter.create(name="params", type="group", children=children)
        tree = ParameterTree()
        tree.setParameters(root, showTop=False)
        tree.expandAll()
        self._install_post_hooks(root)
        return tree, root

    def _install_post_hooks(self, root):
        for param in root.children():
            handler = param.opts.get("_handler")
            if handler and param.opts.get("_post_load"):
                param.sigValueChanged.connect(lambda p, v, h=handler: h.post_process(p, self))

if __name__ == "__main__":
    # write test here
    pass
