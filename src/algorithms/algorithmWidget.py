import time
import traceback
from types import UnionType
from typing import Type, Union, get_args, get_origin

from PyQt5.QtCore import pyqtSlot
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from PyQt5.Qt import Qt
from pydantic import BaseModel

from algorithms.algorithmBase import AlgorithmBase
from algorithms.algorithmThreadWrapper import AlgorithmThreadWrapper
from components.dataManager.meshIO import meshIO
from components.meshView.meshTreeModel import MeshTreeModel
from utils.meshType import MESH_INPUT
from utils.pyqtGraph.pydanticParameterWidget import PydanticParameterWidget


def build_parameter_tree(model_cls: type[BaseModel], model: MeshTreeModel):
    widget = PydanticParameterWidget(model_cls, model)
    return widget.widget(), widget.root


def _annotation_contains(annotation, target) -> bool:
    try:
        if isinstance(annotation, type) and issubclass(annotation, target):
            return True
    except TypeError:
        pass

    origin = get_origin(annotation)
    if origin in (Union, UnionType):
        return any(_annotation_contains(arg, target) for arg in get_args(annotation))

    return False


class AlgorithmWidget(QWidget):
    def __init__(self, algorithmCls: Type[AlgorithmBase], parent=None, model=None, data=None):
        super().__init__(parent)
        self.model: MeshTreeModel = model
        self.data = data
        self.algorithmCls = algorithmCls
        self.mesh_selector: QComboBox | None = None
        self.field_selector: QComboBox | None = None
        self.mesh_selector_1: QComboBox | None = None
        self.field_selector_1: QComboBox | None = None
        self.thread: AlgorithmThreadWrapper | None = None
        self._last_input_dict: dict[str, object] = {}
        self._sync_started_at: float | None = None
        self._sync_finished_at: float | None = None
        self._preview_mesh_item = None
        self._preview_mesh_snapshot = None
        self._live_preview_blocked = False
        self._last_live_preview_signature = None
        self._is_closing = False

        self.setWindowTitle(self.algorithmCls.name())

        self._build_ui()
        self.setMinimumWidth(600)
        self.setMinimumHeight(600)
        self.setWindowFlag(Qt.Window, True)  # 关键
        self.setAttribute(Qt.WA_DeleteOnClose)

    def _build_ui(self):
        main = QVBoxLayout(self)

        self.title = QLabel(f"<b>{self.algorithmCls.name()}</b>")
        self.intro = QLabel(self.algorithmCls.introduction(), wordWrap=True)
        main.addWidget(self.title)
        main.addWidget(self.intro)

        input_mesh_type = self.algorithmCls.inputMeshTypes()
        input_field_type = self.algorithmCls.inputFieldTypes()
        if input_mesh_type:
            meshes = self.model.get_meshes_by_mesh_type(input_mesh_type)
            self.mesh_selector = QComboBox()
            for mesh in meshes:
                self.mesh_selector.addItem(mesh.mesh_name)
            main.addWidget(self.mesh_selector)

            if input_field_type:
                self.field_selector = QComboBox()
                self.field_selector.setEnabled(False)
                main.addWidget(self.field_selector)
                self.on_mesh_item_changed(self.mesh_selector.currentText())

            self.mesh_selector.currentTextChanged.connect(self.on_mesh_item_changed)

        input_mesh_type_1 = self.algorithmCls.inputMeshTypes_1()
        input_field_type_1 = self.algorithmCls.inputFieldTypes_1()
        if input_mesh_type_1:
            meshes = self.model.get_meshes_by_mesh_type(input_mesh_type_1)
            self.mesh_selector_1 = QComboBox()
            for mesh in meshes:
                self.mesh_selector_1.addItem(mesh.mesh_name)
            main.addWidget(self.mesh_selector_1)

            if input_field_type_1:
                self.field_selector_1 = QComboBox()
                self.field_selector_1.setEnabled(False)
                main.addWidget(self.field_selector_1)
                self.on_mesh_item_changed_1(self.mesh_selector_1.currentText())

            self.mesh_selector_1.currentTextChanged.connect(self.on_mesh_item_changed_1)

        self.has_params = len(self.algorithmCls.Parameters.model_fields) > 0
        if self.has_params:
            self.param_view, self.param_root = build_parameter_tree(
                self.algorithmCls.Parameters, self.model
            )
            main.addWidget(self.param_view)

        main.addStretch()
        self.pbar = QProgressBar()
        self._reset_progress_bar()
        main.addWidget(self.pbar)

        btns = QHBoxLayout()
        self.default_btn = QPushButton("Default")
        self.close_btn = QPushButton("Close")
        self.help_btn = QPushButton("Help")
        self.apply_btn = QPushButton("Apply")
        for button in (self.default_btn, self.help_btn, self.apply_btn, self.close_btn):
            btns.addWidget(button)
        main.addLayout(btns)

        self.default_btn.clicked.connect(self._reset_defaults)
        self.help_btn.clicked.connect(self._show_help)
        self.close_btn.clicked.connect(self.close)
        self.apply_btn.clicked.connect(self._launch)

        if self._supports_live_preview():
            self.default_btn.setText("Reset")
            self.apply_btn.setText("Bake")
            self._connect_live_preview()
            self._show_live_preview_editors()
            if self.mesh_selector is not None:
                self._on_live_preview_mesh_changed(self.mesh_selector.currentText())

    def _reset_defaults(self):
        if not self.has_params:
            return

        if self._supports_live_preview():
            self._restore_preview_mesh()

        self._set_param_values_to_defaults()

    def _show_help(self):
        QMessageBox.information(self, self.algorithmCls.name(), self.algorithmCls.help())

    def _set_progress_running(self):
        self.pbar.setTextVisible(True)
        self.pbar.setRange(0, 0)
        self.pbar.setFormat("Running...")

    def _reset_progress_bar(self):
        self.pbar.setRange(0, 100)
        self.pbar.setValue(0)
        self.pbar.setFormat("")
        self.pbar.setTextVisible(True)

    def _supports_live_preview(self) -> bool:
        return (
            self.algorithmCls.livePreviewEnabled()
            and self.algorithmCls.executionMode() == "main_thread"
            and self.algorithmCls.mutatesInputMesh()
        )

    def _set_param_values_to_defaults(self):
        if not self.has_params:
            return

        self._live_preview_blocked = True
        try:
            for child in self.param_root:
                child.setValue(child.opts["value"])
        finally:
            self._live_preview_blocked = False
        self._last_live_preview_signature = None

    def _collect_params(self, show_errors: bool):
        if not self.has_params:
            return None

        kwargs = {child.name(): child.value() for child in self.param_root}
        try:
            params = self.algorithmCls.Parameters(**kwargs)
        except Exception as exc:
            if show_errors:
                QMessageBox.warning(self, "Parameter Error", str(exc))
            return None

        for name, field in self.algorithmCls.Parameters.model_fields.items():
            if not _annotation_contains(field.annotation, MESH_INPUT):
                continue

            mesh_name = getattr(params, name, None)
            if isinstance(mesh_name, str) and mesh_name:
                mesh_obj = self.model.get_mesh(mesh_name)
                if mesh_obj is not None:
                    setattr(params, name, mesh_obj)
            elif mesh_name == "":
                setattr(params, name, None)

        return params

    def _collect_input_dict(self, show_errors: bool):
        input_dict = {}

        if self.algorithmCls.inputMeshTypes() and self.mesh_selector is not None:
            mesh_name = self.mesh_selector.currentText()
            mesh_item = self.model.get_mesh(mesh_name) if mesh_name else None
            if mesh_item is None:
                if show_errors:
                    QMessageBox.warning(self, "Input Error", "Please select a valid input mesh.")
                return None
            input_dict["mesh"] = mesh_item

        if self.algorithmCls.inputFieldTypes() and self.field_selector is not None:
            field_name = self.field_selector.currentText()
            if not field_name:
                if show_errors:
                    QMessageBox.warning(self, "Input Error", "Please select a valid input field.")
                return None
            input_dict["field_name"] = field_name

        if self.algorithmCls.inputMeshTypes_1() and self.mesh_selector_1 is not None:
            mesh_name = self.mesh_selector_1.currentText()
            mesh_item = self.model.get_mesh(mesh_name) if mesh_name else None
            if mesh_item is None:
                if show_errors:
                    QMessageBox.warning(self, "Input Error", "Please select a valid secondary input mesh.")
                return None
            input_dict["mesh1"] = mesh_item

        if self.algorithmCls.inputFieldTypes_1() and self.field_selector_1 is not None:
            field_name = self.field_selector_1.currentText()
            if not field_name:
                if show_errors:
                    QMessageBox.warning(self, "Input Error", "Please select a valid secondary input field.")
                return None
            input_dict["field_name1"] = field_name

        return input_dict

    def _connect_live_preview(self):
        if not self.has_params:
            return

        for child in self.param_root:
            child.sigValueChanged.connect(self._on_live_preview_param_changed)
            if child.opts.get("type") in {"int", "float"}:
                child.sigValueChanging.connect(self._on_live_preview_param_changing)

    def _show_live_preview_editors(self):
        if not self.has_params:
            return

        for item in self.param_view.listAllItems():
            widget = getattr(item, "widget", None)
            if widget is None:
                continue
            item.hideWidget = False
            item.showEditor()

    def _build_live_preview_signature(self, input_dict):
        param_signature = ()
        if self.has_params:
            param_signature = tuple((child.name(), child.value()) for child in self.param_root)

        input_signature = tuple(
            (key, getattr(value, "mesh_name", value))
            for key, value in sorted(input_dict.items())
        )
        return input_signature + param_signature

    def _ensure_preview_snapshot(self, mesh_item):
        if self._preview_mesh_item is not mesh_item or self._preview_mesh_snapshot is None:
            self._preview_mesh_item = mesh_item
            self._preview_mesh_snapshot = mesh_item.pv_mesh.copy(deep=True)

    def _restore_preview_mesh(self, notify: bool = True):
        if self._preview_mesh_item is None or self._preview_mesh_snapshot is None:
            return

        self._preview_mesh_item.pv_mesh.copy_from(self._preview_mesh_snapshot)
        self._last_live_preview_signature = None
        if notify:
            self.model.notify_mesh_geometry_changed(self._preview_mesh_item.mesh_name)

    def _apply_live_preview(self):
        if not self._supports_live_preview() or self._live_preview_blocked:
            return

        params = self._collect_params(show_errors=False)
        if self.has_params and params is None:
            return

        input_dict = self._collect_input_dict(show_errors=False)
        if input_dict is None:
            return

        mesh_item = input_dict.get("mesh")
        if mesh_item is None:
            return

        signature = self._build_live_preview_signature(input_dict)
        if signature == self._last_live_preview_signature:
            return

        self._ensure_preview_snapshot(mesh_item)
        self._restore_preview_mesh(notify=False)
        self._last_input_dict = input_dict

        try:
            algorithm = self.algorithmCls()
            algorithm.run(params, **input_dict)
        except Exception:
            self._restore_preview_mesh()
            print(traceback.format_exc())
            return

        self._last_live_preview_signature = signature
        self.model.notify_mesh_geometry_changed(mesh_item.mesh_name)

    def _commit_live_preview(self, params, input_dict):
        mesh_item = input_dict.get("mesh")
        if mesh_item is None:
            return

        self._apply_live_preview()
        self._preview_mesh_item = mesh_item
        self._preview_mesh_snapshot = mesh_item.pv_mesh.copy(deep=True)
        self._set_param_values_to_defaults()

    def _on_live_preview_param_changing(self, *_args):
        self._apply_live_preview()

    def _on_live_preview_param_changed(self, *_args):
        self._apply_live_preview()

    def _on_live_preview_mesh_changed(self, mesh_name: str):
        mesh_item = self.model.get_mesh(mesh_name) if mesh_name else None
        if mesh_item is None:
            self._preview_mesh_item = None
            self._preview_mesh_snapshot = None
            self._last_live_preview_signature = None
            return

        self._preview_mesh_item = mesh_item
        self._preview_mesh_snapshot = mesh_item.pv_mesh.copy(deep=True)
        self._last_live_preview_signature = None
        self._apply_live_preview()

    def _update_field_selector(
        self,
        mesh_name: str,
        input_field_types: list[str] | str | None,
        field_selector: QComboBox | None,
    ):
        if field_selector is None or not input_field_types:
            return

        field_selector.clear()
        field_selector.setEnabled(False)

        if not mesh_name:
            return

        mesh_item = self.model.get_mesh(mesh_name)
        if mesh_item is None:
            return

        field_groups = mesh_item.list_field_names()
        field_names: list[str] = []
        if isinstance(input_field_types, str):
            field_names.extend(field_groups.get(input_field_types, []))
        else:
            for field_type in input_field_types:
                field_names.extend(field_groups.get(field_type, []))

        field_names = list(dict.fromkeys(field_names))
        if field_names:
            field_selector.addItems(field_names)
            field_selector.setEnabled(True)

    def _launch(self):
        params = self._collect_params(show_errors=True)
        if self.has_params and params is None:
            return

        input_dict = self._collect_input_dict(show_errors=True)
        if input_dict is None:
            return

        self._last_input_dict = input_dict
        if self._supports_live_preview():
            self._commit_live_preview(params, input_dict)
            return

        self.apply_btn.setEnabled(False)
        self._set_progress_running()
        if self.algorithmCls.executionMode() == "main_thread":
            self._run_in_main_thread(params, input_dict)
            return

        self.thread = AlgorithmThreadWrapper(self.algorithmCls, params, **input_dict)
        self._sync_started_at = None
        self._sync_finished_at = None
        self.thread.progress_changed.connect(self.set_progress)
        self.thread.finished.connect(self._on_thread_finished)
        self.thread.start()

    def _run_in_main_thread(self, params, input_dict):
        self.thread = None
        self._sync_started_at = time.time()
        try:
            algorithm = self.algorithmCls()
            algorithm.progress_changed.connect(self.set_progress)
            QApplication.processEvents()
            result = algorithm.run(params, **input_dict)
        except Exception:
            self._sync_finished_at = time.time()
            self._reset_progress_bar()
            self.apply_btn.setEnabled(True)
            QMessageBox.critical(self, "Algorithm Error", traceback.format_exc())
            return

        self._sync_finished_at = time.time()
        self._on_finished(result)
        self.apply_btn.setEnabled(True)

    @pyqtSlot(int)
    def set_progress(self, progress):
        progress = max(0, min(int(progress), 100))
        if self.pbar.minimum() == 0 and self.pbar.maximum() == 0:
            self.pbar.setRange(0, 100)
            self.pbar.setFormat("%p%")
        self.pbar.setValue(progress)

    @pyqtSlot(object)
    def _on_thread_finished(self, result):
        if self._is_closing:
            return
        self._on_finished(result)
        self.apply_btn.setEnabled(True)

    @pyqtSlot(object)
    def _on_finished(self, result):
        self.result = result
        if result is not None:
            source_mesh_name = self.mesh_selector.currentText() if self.mesh_selector is not None else ""
            mesh_name = (
                f"{source_mesh_name}-{self.algorithmCls.name()}"
                if source_mesh_name
                else self.algorithmCls.name()
            )
            if isinstance(result, list):
                for mesh in result:
                    mesh_type = meshIO.describe_cell_types(mesh)
                    self.model.add_mesh(mesh, mesh_name=mesh_name, mesh_type=mesh_type)
            elif isinstance(result, dict):
                for key, mesh in result.items():
                    mesh_type = meshIO.describe_cell_types(mesh)
                    self.model.add_mesh(
                        mesh,
                        mesh_name=f"{mesh_name}-{key}",
                        mesh_type=mesh_type,
                    )
            else:
                mesh_type = meshIO.describe_cell_types(result)
                self.model.add_mesh(result, mesh_name=mesh_name, mesh_type=mesh_type)
        elif self.algorithmCls.mutatesInputMesh():
            mesh_item = self._last_input_dict.get("mesh")
            if mesh_item is not None:
                self.model.notify_mesh_geometry_changed(mesh_item.mesh_name)

        if self.thread is not None and self.thread.endTime is not None:
            print(
                f"Algorithm-{self.algorithmCls.name()} finished in "
                f"{self.thread.endTime - self.thread.startTime} seconds"
            )
        elif self._sync_started_at is not None and self._sync_finished_at is not None:
            print(
                f"Algorithm-{self.algorithmCls.name()} finished in "
                f"{self._sync_finished_at - self._sync_started_at} seconds"
            )
        self._reset_progress_bar()

    def _disconnect_thread_signals(self, thread):
        for signal, callback in (
            (getattr(thread, "progress_changed", None), self.set_progress),
            (getattr(thread, "finished", None), self._on_thread_finished),
        ):
            if signal is None:
                continue
            try:
                signal.disconnect(callback)
            except (TypeError, RuntimeError, ValueError):
                pass

    def _cancel_running_thread(self):
        thread = self.thread
        if thread is None:
            return

        self._disconnect_thread_signals(thread)
        try:
            is_running = bool(thread.isRunning())
        except RuntimeError:
            is_running = False

        if is_running:
            try:
                thread.requestInterruption()
            except RuntimeError:
                pass
            try:
                thread.terminate()
            except RuntimeError:
                pass
            try:
                thread.wait(1000)
            except RuntimeError:
                pass

        self.thread = None

    def closeEvent(self, event):
        self._is_closing = True
        self._cancel_running_thread()
        if self._supports_live_preview():
            self._restore_preview_mesh()
        event.accept()

    @pyqtSlot(str)
    def on_mesh_item_changed(self, mesh_name=""):
        self._update_field_selector(
            mesh_name,
            self.algorithmCls.inputFieldTypes(),
            self.field_selector,
        )
        if self._supports_live_preview():
            self._on_live_preview_mesh_changed(mesh_name)

    @pyqtSlot(str)
    def on_mesh_item_changed_1(self, mesh_name=""):
        self._update_field_selector(
            mesh_name,
            self.algorithmCls.inputFieldTypes_1(),
            self.field_selector_1,
        )

    def auto_adjust(self):
        if not self.has_params:
            return

        header = self.param_view.header()
        indent = self.param_view.indentation()
        metrics = header.fontMetrics()

        max_w = 0
        for item in self.param_view.listAllItems():
            if item.isHidden():
                continue
            depth = getattr(item, "depth", 0)
            txt_w = metrics.horizontalAdvance(item.param.name() + "...")
            width = depth * indent + int(txt_w * 1.5)
            max_w = max(max_w, width)

        max_w += 12
        max_w = max(max_w, 150)

        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.Interactive)
        header.resizeSection(0, max_w)
        header.setMinimumSectionSize(80)

    def showEvent(self, event):
        super().showEvent(event)
        self.auto_adjust()
