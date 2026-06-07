from typing import get_origin, get_args, Literal, Annotated, Union
from types import UnionType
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

def annotation_contains(annotation, target) -> bool:
    if safe_issubclass(annotation, target):
        return True

    origin = get_origin(annotation)
    if origin in (Union, UnionType):
        return any(annotation_contains(arg, target) for arg in get_args(annotation))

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
        return annotation_contains(annotation, MESH_INPUT)

    def build(self, name, default, info, model):
        extra = info.json_schema_extra or {}
        mesh_type = extra.get("mesh_type", default)
        optional = bool(extra.get("optional", default is None))

        if isinstance(mesh_type, list):
            mesh_type = [it.name if hasattr(it, "name") else it for it in mesh_type]
        elif hasattr(mesh_type, "name"):
            mesh_type = mesh_type.name
        elif mesh_type is None:
            mesh_type = meshType.ALL
        else:
            mesh_type = str(mesh_type)

        empty_value = ""
        if model:
            meshes = model.get_meshes_by_mesh_type(mesh_type)
            mesh_names = [it.mesh_name for it in meshes]
            if optional:
                mesh_names = [empty_value] + mesh_names
            value = empty_value if optional else (mesh_names[0] if mesh_names else empty_value)
            return {"name": name, 
                    "type": "list", 
                    "value": value,
                    "default": value,
                    "limits": mesh_names,
                    "ori_type": mesh_type}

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
    def _extract_limits(self, metadata):
        min_value = None
        max_value = None

        for meta in metadata or []:
            if hasattr(meta, "ge"):
                min_value = meta.ge
            elif hasattr(meta, "gt"):
                min_value = meta.gt

            if hasattr(meta, "le"):
                max_value = meta.le
            elif hasattr(meta, "lt"):
                max_value = meta.lt

        if min_value is None and max_value is None:
            return None
        return (min_value, max_value)

    def _infer_decimals(self, value):
        text = str(value)
        if "." not in text:
            return 3
        fractional = text.split(".", 1)[1].rstrip("0")
        if not fractional:
            return 3
        return max(3, len(fractional))

    def _infer_float_step(self, name, default):
        text = str(default)
        if "." in text:
            fractional = text.split(".", 1)[1].rstrip("0")
            if fractional:
                return 10 ** (-len(fractional))

        if name.upper() == "S":
            return 0.1

        try:
            if abs(float(default)) <= 10:
                return 0.1
        except Exception:
            pass
        return 1.0

    def build(self, name, default, info, model):
        annotation = info.annotation
        typemap = {int: "int", float: "float", bool: "bool"}
        typ = typemap.get(annotation, "str")
        param = {"name": name, "type": typ, "value": default}

        if typ in {"int", "float"}:
            limits = self._extract_limits(info.metadata)
            if limits is not None:
                param["limits"] = limits

            param["delay"] = 0
            param["delayUntilEditFinished"] = False

            if typ == "int":
                param["step"] = 1
                param["minStep"] = 1
            else:
                step = self._infer_float_step(name, default)
                param["step"] = step
                param["minStep"] = step
                param["decimals"] = self._infer_decimals(default)

        return param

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
