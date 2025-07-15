from typing import Type

from PyQt5.QtWidgets import (QWidget, QLabel, QPushButton, QVBoxLayout,
                             QHBoxLayout, QProgressBar, QMessageBox, QComboBox, QHeaderView)
from PyQt5.QtCore import pyqtSlot, QTimer
import pyqtgraph.parametertree as pt
from pydantic import BaseModel, DirectoryPath, FilePath
from algorithms.algorithmBase import AlgorithmBase
from algorithms.algorithmThreadWrapper import AlgorithmThreadWrapper
from components.dataManager.meshIO import meshIO
from components.meshView.meshTreeModel import MeshTreeModel
from pathlib import Path
from typing import Literal, get_origin, get_args, Annotated
from enum import Enum
from utils.meshType import MESH_INPUT

import pyqtgraph.parametertree as pt
from pydantic import BaseModel, Field
from utils.pyqtGraph.pydanticParameterWidget import PydanticParameterWidget
'''
def safe_issubclass(tp, cls) -> bool:
    if isinstance(cls, Annotated):
        cls = cls.__origin__
    try:
        return isinstance(tp, type) and issubclass(tp, cls)
    except TypeError:
        return False

def _ptype_from_annotation(info):
    anno = info.annotation
    metadata = info.metadata
    origin = get_origin(anno) or anno
    extra = {}

    # Literal 支持下拉框
    if get_origin(anno) is Literal:
        return "list", list(get_args(anno)), extra


    # 支持 pydantic 的类型判断
    if safe_issubclass(origin, Path):
        extra = info.json_schema_extra or {}
        if metadata is None:
            return "file", None, extra
        else:
            path_type = metadata[0].path_type
            if path_type == 'savepath':
                path_type = 'file'
                extra['fileMode'] = 'AnyFile'
                extra['acceptMode'] = 'AcceptSave'
            return path_type, None, extra

    # Enum -> 下拉框
    if safe_issubclass(origin, Enum):
        return "list", [m.value for m in origin], extra

    # 常规基本类型
    if origin is int:
        return "int", None, extra
    if origin is float:
        return "float", None, extra
    if origin is bool:
        return "bool", None, extra

    # 默认：字符串输入框
    return "str", None, extra


def build_parameter_tree(model_cls: type[BaseModel]):
    """Pydantic → ParameterTree 与 root Parameter"""
    children = []
    for name, info in model_cls.model_fields.items():

        default = info.default
        desc = info.description or name
        ptype, choices, extra = _ptype_from_annotation(info)
        child = {
            "name": name,
            "type": ptype,
            "value": default if default is not None else "",
            "tip": desc,
        }

        if choices is not None:
            child["values"] = choices
        if "nameFilter" in extra:
            child["nameFilter"] = extra["nameFilter"]
        if "path_type" in extra:
            child["path_type"] = extra["path_type"]
        if "fileMode" in extra:
            child["fileMode"] = extra["fileMode"]
        if "acceptMode" in extra:
            child["acceptMode"] = extra["acceptMode"]
        if child["type"] == "new":
            child["type"] = "file"

        children.append(child)
    
    root = pt.Parameter.create(name="params", type="group", children=children)
    view = pt.ParameterTree()
    view.setParameters(root, showTop=False)
    
    view.expandAll()                            # 确保所有行可见

    header = view.header()
    header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
    header.setSectionResizeMode(1, QHeaderView.Stretch)
    # 触发一次重算，让 0 列按内容撑开
    view.resizeColumnToContents(0)
    min_w = 150
    header.resizeSection(0, max(header.sectionSize(0), min_w))
    return view, root
'''
def build_parameter_tree(model_cls: type[BaseModel], model: MeshTreeModel):
    widget = PydanticParameterWidget(model_cls, model)
    return widget.widget(), widget.root

class AlgorithmWidget(QWidget):
    def __init__(self, algorithmCls: Type[AlgorithmBase], parent=None, model=None, data=None):
        super().__init__(parent)
        self.model: 'MeshTreeModel' = model
        self.data  = data
        self.algorithmCls = algorithmCls
        
        # Set the window title
        self.setWindowTitle(self.algorithmCls.name())
        
        self._build_ui()
        # The thread wrapper is now created only when the algorithm is launched
        self.setMinimumWidth(600)
        self.setMinimumHeight(600)

    # ---------- UI 构建 ----------
    def _build_ui(self):
        main = QVBoxLayout(self)

        self.title  = QLabel(f"<b>{self.algorithmCls.name()}</b>")
        self.intro  = QLabel(self.algorithmCls.introduction(), wordWrap=True)
        main.addWidget(self.title)
        main.addWidget(self.intro)

        # Mesh and scalar selector
        inputMeshType = self.algorithmCls.inputMeshTypes()
        inputScalarName = self.algorithmCls.inputFieldTypes()
        if inputMeshType:
            meshes = self.model.get_meshes_by_mesh_type(inputMeshType)
            self.mesh_selector = QComboBox()
            for mesh in meshes:
                self.mesh_selector.addItem(mesh.mesh_name)
            main.addWidget(self.mesh_selector)

            if inputScalarName:
                self.field_selector = QComboBox()
                main.addWidget(self.field_selector)
                self.on_mesh_item_changed()

            self.mesh_selector.currentTextChanged.connect(self.on_mesh_item_changed)

        inputMeshType = self.algorithmCls.inputMeshTypes_1()
        inputScalarName = self.algorithmCls.inputFieldTypes_1()
        if inputMeshType:
            meshes = self.model.get_meshes_by_mesh_type(inputMeshType)
            self.mesh_selector_1 = QComboBox()
            for mesh in meshes:
                self.mesh_selector_1.addItem(mesh.mesh_name)
            main.addWidget(self.mesh_selector_1)

            if inputScalarName:
                self.field_selector_1 = QComboBox()
                main.addWidget(self.field_selector_1)
                self.on_mesh_item_changed()

            self.mesh_selector.currentTextChanged.connect(self.on_mesh_item_changed)

        # 参数面板
        self.has_params = len(self.algorithmCls.Parameters.model_fields)>0
        if self.has_params:
            self.param_view, self.param_root = build_parameter_tree(
            self.algorithmCls.Parameters, self.model
            )
            main.addWidget(self.param_view)
            
        main.addStretch()
        # 进度条
        self.pbar = QProgressBar()
        main.addWidget(self.pbar)

        # 按钮
        btns = QHBoxLayout()
        self.default_btn = QPushButton("Default")
        self.close_btn   = QPushButton("Close")
        self.help_btn    = QPushButton("Help")
        self.apply_btn   = QPushButton("Apply")
        for b in (self.default_btn, self.help_btn,
                  self.apply_btn, self.close_btn):
            btns.addWidget(b)
        main.addLayout(btns)

        # 连接槽
        self.default_btn.clicked.connect(self._reset_defaults)
        self.help_btn.clicked.connect(self._show_help)
        self.close_btn.clicked.connect(self.close)
        self.apply_btn.clicked.connect(self._launch)

    # ---------- 槽函数 ----------
    def _reset_defaults(self):
        for ch in self.param_root:
            ch.setValue(ch.opts['value'])   # 回到初值

    def _show_help(self):
        QMessageBox.information(self, self.algorithmCls.name(), self.algorithmCls.help())

    def _launch(self):
        # 1) 收集参数
        if self.has_params:
            kwargs = {ch.name(): ch.value() for ch in self.param_root}
            try:
                params = self.algorithmCls.Parameters(**kwargs)  # 校验
            except Exception as e:
                QMessageBox.warning(self, "参数错误", str(e)); return
        else:
            params = None

        # 自动替换类型为 MESH_INPUT 的字段
        for name, field in self.algorithmCls.Parameters.model_fields.items():
            if field.annotation is MESH_INPUT:
                val = kwargs.get(name)
                if isinstance(val, str):
                    mesh_obj = self.model.get_mesh(val)
                    if mesh_obj:
                        kwargs[name] = mesh_obj

        # 2) 启动线程
        inputDict = {}
        '''
        if self.algorithmCls.inputMeshTypes() and self.mesh_selector.currentText():
            inputDict['mesh'] = self.model.get_mesh(self.mesh_selector.currentText())
        if self.algorithmCls.inputFieldTypes() and self.field_selector.currentText():
            inputDict['field_name'] = self.field_selector.currentText()

        if self.algorithmCls.inputMeshTypes_1() and self.mesh_selector_1.currentText():
            inputDict['mesh1'] = self.model.get_mesh(self.mesh_selector_1.currentText())
        if self.algorithmCls.inputFieldTypes_1() and self.field_selector_1.currentText():
            inputDict['field_name1'] = self.field_selector_1.currentText()
        '''
        self.thread = AlgorithmThreadWrapper(self.algorithmCls, params, **inputDict)
        self.thread.progress_changed.connect(self.set_progress)
        self.thread.finished.connect(self._on_finished)
        
        self.apply_btn.setEnabled(False)
        self.thread.finished.connect(lambda: self.apply_btn.setEnabled(True))
        self.thread.start()

    @pyqtSlot(int)
    def set_progress(self, p): 
        self.pbar.setValue(p)

    @pyqtSlot(object)
    def _on_finished(self, result):
        self.result = result
        if result is not None:
            mesh_name = f"{self.mesh_selector.currentText()}-{self.algorithmCls.name()}"
            if isinstance(result, list):
                for mit in result:
                    mesh_type = meshIO.describe_cell_types(mit)
                    self.model.add_mesh(mit, mesh_name=mesh_name, mesh_type=mesh_type)
            elif isinstance(result, dict):
                for mit_key, mit_value in result.items():
                    mesh_type = meshIO.describe_cell_types(mit_value)
                    self.model.add_mesh(mit_value, mesh_name=mesh_name+f'-{mit_key}', mesh_type=mesh_type)
            else:
                mesh_type = meshIO.describe_cell_types(result)
                self.model.add_mesh(result, mesh_name=mesh_name, mesh_type=mesh_type)

        if self.thread.endTime is not None:
            print(f"Algorithm-{self.algorithmCls.name()} finished in {self.thread.endTime - self.thread.startTime} seconds")

    @pyqtSlot(str)
    def on_mesh_item_changed(self):
        inputFieldTypes = self.algorithmCls.inputFieldTypes()
        if inputFieldTypes:
            self.field_selector.clear()
            meshItem = self.model.get_mesh(self.mesh_selector.currentText())
            field_names = []
            if isinstance(inputFieldTypes, str):
                field_names = meshItem.list_field_names()[inputFieldTypes]
            else:
                for it in inputFieldTypes:
                    field_names.extend(meshItem.list_field_names()[it])
            self.field_selector.addItems(field_names)

    def auto_adjust(self):
        if not self.has_params:
            return
        header = self.param_view.header()
        indent   = self.param_view.indentation()          # 每层缩进像素
        metrics  = header.fontMetrics()

        max_w = 0
        for item in self.param_view.listAllItems(): 
            if item.isHidden():
                continue
            depth = getattr(item, "depth", 0)        
            txt_w = metrics.horizontalAdvance(item.param.name()+'...') 
            w = depth * indent + int(txt_w*1.5)         
            max_w = max(max_w, w)

        max_w += 12               # 额外边距，防止挤到省略号
        max_w  = max(max_w, 150)  # 或你的保底 150 px

        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.Interactive)  # 防止后续自动缩回
        header.resizeSection(0, max_w)
        header.setMinimumSectionSize(80) # 全局最小列宽（可选）

    def showEvent(self, ev):
        super().showEvent(ev)
        self.auto_adjust()