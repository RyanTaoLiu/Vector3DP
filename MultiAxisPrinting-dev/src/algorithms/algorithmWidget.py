import time
import json
import copy
from datetime import datetime, timezone
import traceback
from types import UnionType
from typing import Type, Union, get_args, get_origin

from PyQt5.QtCore import QTimer, pyqtSlot
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFormLayout,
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
        self._runtime_rebindings = {}
        self._sync_started_at: float | None = None
        self._sync_finished_at: float | None = None
        self._preview_mesh_item = None
        self._preview_mesh_snapshot = None
        self._live_preview_blocked = False
        self._last_live_preview_signature = None
        self._is_closing = False

        self.setWindowTitle(self.algorithmCls.displayName())

        self._build_ui()
        self._default_param_values = {child.name():copy.deepcopy(child.value()) for child in self.param_root} if self.has_params else {}
        self.restore_settings()
        configure = getattr(self.algorithmCls, "configure_dialog", None)
        if configure is not None:
            configure(self)
        self.setWindowFlag(Qt.Window, True)  # 关键
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self._size_for_screen()

    def _size_for_screen(self):
        """Give long forms room while fitting the screen's usable logical area."""
        screen = self.screen() or QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else None
        width = max(1, available.width() - 48) if available is not None else 960
        height = max(1, available.height() - 48) if available is not None else 860
        self.setMinimumSize(min(600, width), min(600, height))
        long_form = len(self.algorithmCls.Parameters.model_fields) > 12
        self.resize(min(960 if long_form else 700, width),
                    min(860 if long_form else 600, height))

    def _build_ui(self):
        main = QVBoxLayout(self)

        self.title = QLabel(f"<b>{self.algorithmCls.displayName()}</b>")
        from algorithms.algorithmMenu import algorithm_description
        self.intro = QLabel(algorithm_description(self.algorithmCls), wordWrap=True)
        main.addWidget(self.title)
        main.addWidget(self.intro)
        inputs = QFormLayout()
        inputs.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        main.addLayout(inputs)

        input_mesh_type = self.algorithmCls.inputMeshTypes()
        input_field_type = self.algorithmCls.inputFieldTypes()
        if input_mesh_type:
            meshes = self.model.get_meshes_by_mesh_type(input_mesh_type)
            self.mesh_selector = QComboBox()
            for mesh in meshes:
                self.mesh_selector.addItem(mesh.mesh_name)
            self.mesh_label = QLabel("Model")
            self.mesh_label.setBuddy(self.mesh_selector)
            inputs.addRow(self.mesh_label, self.mesh_selector)

            if input_field_type:
                self.field_selector = QComboBox()
                self.field_selector.setEnabled(False)
                self.field_label = QLabel("Input field")
                self.field_label.setBuddy(self.field_selector)
                inputs.addRow(self.field_label, self.field_selector)
                self.on_mesh_item_changed(self.mesh_selector.currentText())

            self.mesh_selector.currentTextChanged.connect(self.on_mesh_item_changed)

        input_mesh_type_1 = self.algorithmCls.inputMeshTypes_1()
        input_field_type_1 = self.algorithmCls.inputFieldTypes_1()
        if input_mesh_type_1:
            meshes = self.model.get_meshes_by_mesh_type(input_mesh_type_1)
            self.mesh_selector_1 = QComboBox()
            for mesh in meshes:
                self.mesh_selector_1.addItem(mesh.mesh_name)
            self.mesh_label_1 = QLabel("Second model")
            self.mesh_label_1.setBuddy(self.mesh_selector_1)
            inputs.addRow(self.mesh_label_1, self.mesh_selector_1)

            if input_field_type_1:
                self.field_selector_1 = QComboBox()
                self.field_selector_1.setEnabled(False)
                self.field_label_1 = QLabel("Second input field")
                self.field_label_1.setBuddy(self.field_selector_1)
                inputs.addRow(self.field_label_1, self.field_selector_1)
                self.on_mesh_item_changed_1(self.mesh_selector_1.currentText())

            self.mesh_selector_1.currentTextChanged.connect(self.on_mesh_item_changed_1)

        self.has_params = len(self.algorithmCls.Parameters.model_fields) > 0
        if self.has_params:
            self.param_view, self.param_root = build_parameter_tree(
                self.algorithmCls.Parameters, self.model
            )
            if 'recipe' in self.algorithmCls.Parameters.model_fields:
                from utils.lossPresets import install_recipe_controls
                install_recipe_controls(self, main)
            self.param_view.setMinimumHeight(180)
            main.addWidget(self.param_view, 1)
            self.param_view.itemExpanded.connect(self.auto_adjust)
            self.param_view.itemCollapsed.connect(self.auto_adjust)

        from components.toolEditorBridge import tool_editor_mode, edit_tool
        if tool_editor_mode(self.algorithmCls):
            from components.toolEditorBridge import install_tool_summary
            install_tool_summary(self, main)
            self.tool_editor_btn = QPushButton('Tool geometry and dimensions…')
            self.tool_editor_btn.clicked.connect(lambda: edit_tool(self))
            main.addWidget(self.tool_editor_btn)

        if callable(getattr(self.algorithmCls, "preview_constraints", None)):
            self.constraint_preview_btn = QPushButton("Preview base and support regions…")
            self.constraint_preview_btn.clicked.connect(self._preview_constraints)
            main.addWidget(self.constraint_preview_btn)

        if self.has_params:
            from utils.fieldDialogPresentation import install_field_presentation
            install_field_presentation(self)

        if not self.has_params:
            main.addStretch()
        self.pbar = QProgressBar()
        from utils.algorithmProgress import ProgressState
        self._progress_state = ProgressState()
        self._progress_timer = QTimer(self)
        self._progress_timer.setInterval(250)
        self._progress_timer.timeout.connect(self._render_progress)
        self.progress_label = QLabel()
        self.progress_label.setWordWrap(True)
        self._reset_progress_bar()
        main.addWidget(self.pbar)
        main.addWidget(self.progress_label)

        btns = QHBoxLayout()
        self.default_btn = QPushButton("Default")
        self.close_btn = QPushButton("Close")
        self.help_btn = QPushButton("Help")
        self.wiki_btn = QPushButton("Wiki")
        self.wiki_btn.setToolTip("Open this algorithm in the offline interface wiki")
        self.apply_btn = QPushButton("Apply")
        for button in (self.default_btn, self.help_btn, self.wiki_btn, self.apply_btn, self.close_btn):
            btns.addWidget(button)
        main.addLayout(btns)

        self.default_btn.clicked.connect(self._reset_defaults)
        self.help_btn.clicked.connect(self._show_help)
        self.wiki_btn.clicked.connect(self._show_wiki)
        self.close_btn.clicked.connect(self.close)
        self.apply_btn.clicked.connect(self._launch)

        if self._supports_live_preview():
            self.default_btn.setText("Reset")
            self.apply_btn.setText("Bake")
            self._connect_live_preview()
            self._show_live_preview_editors()
            if self.mesh_selector is not None:
                self._on_live_preview_mesh_changed(self.mesh_selector.currentText())

        # Explanations should not compete with editable rows. The application
        # theme uses 20 px labels; use compact system-font text for summaries.
        family = QApplication.font().family().replace('\\', '\\\\').replace('"', '\\"')
        for label in (self.intro, getattr(self, 'recipe_status', None),
                      getattr(self, 'recipe_summary', None),
                      getattr(self, 'tool_profile_summary', None)):
            if label is not None:
                label.setStyleSheet(f'font: 14px "{family}";')

    def _reset_defaults(self):
        if not self.has_params:
            return

        if self._supports_live_preview():
            self._restore_preview_mesh()

        self._set_param_values_to_defaults()

    def remember_settings(self):
        entry = dict(parameters={child.name(): child.value() for child in self.param_root} if self.has_params else {},
            inputs={name: selector.currentText() for name in
                ('mesh_selector', 'field_selector', 'mesh_selector_1', 'field_selector_1')
                if (selector := getattr(self, name, None)) is not None})
        entry = json.loads(json.dumps(entry, default=str))
        if self._runtime_rebindings:
            entry['runtime_rebindings'] = self._runtime_rebindings.copy()
        if self.model is not None:
            if not isinstance(getattr(self.model, 'algorithm_settings', None), dict):
                self.model.algorithm_settings = {}
            self.model.algorithm_settings[self.algorithmCls.name()] = entry
        return entry

    def restore_settings(self):
        # A baked transform is already in the saved coordinates. Restoring its
        # live-preview controls would apply that transform a second time.
        if self._supports_live_preview():
            return
        settings = getattr(self.model, 'algorithm_settings', {})
        if not isinstance(settings, dict):
            return
        entry = settings.get(self.algorithmCls.name(), {})
        migrate = getattr(self.algorithmCls.Parameters, 'migrate_saved_parameters', None)
        if migrate is not None and entry.get('parameters'):
            entry = dict(entry, parameters=migrate(entry['parameters']))
        if 'recipe' in self.algorithmCls.Parameters.model_fields and entry.get('parameters'):
            from utils.lossPresets import migrate_switches, axis_of
            entry = dict(entry, parameters=migrate_switches(entry['parameters'], axis_of(self.algorithmCls.Parameters)))
        self._runtime_rebindings = entry.get('runtime_rebindings', {}).copy()
        for name, value in entry.get('inputs', {}).items():
            selector = getattr(self, name, None)
            if selector is not None and selector.findText(value) >= 0:
                selector.setCurrentText(value)
        if self.has_params:
            for child in self.param_root:
                if child.name() in entry.get('parameters', {}):
                    try:
                        value = entry['parameters'][child.name()]
                        if child.name() == 'python_executable':
                            from utils.runtimePython import platform_support
                            if platform_support().foreign_runtime_path(value):
                                self._runtime_rebindings[child.name()] = str(value)
                                continue
                        child.setValue(value)
                    except (TypeError, ValueError, KeyError):
                        print(f'Saved setting unavailable: {self.algorithmCls.name()}.{child.name()}')

    def _show_wiki(self):
        from utils.interfaceWiki import open_interface_wiki
        open_interface_wiki(self, self.algorithmCls)

    def _show_help(self):
        QMessageBox.information(self, self.algorithmCls.displayName(), self.algorithmCls.help())

    def _set_progress_running(self):
        self._progress_state.start(self.algorithmCls.displayName())
        self._progress_timer.start()
        self._render_progress()

    def _reset_progress_bar(self):
        from utils.algorithmProgress import ProgressState
        self._progress_state = ProgressState()
        self._progress_timer.stop()
        self._render_progress()

    def _render_progress(self):
        label, limits, value, format_text = self._progress_state.display()
        if self.progress_label.text() != label:
            self.progress_label.setText(label)
        if (self.pbar.minimum(), self.pbar.maximum()) != limits:
            self.pbar.setRange(*limits)
        if self.pbar.value() != value:
            self.pbar.setValue(value)
        if self.pbar.format() != format_text:
            self.pbar.setFormat(format_text)
        self.pbar.setTextVisible(True)

    def _finish_progress(self, phase):
        self._progress_state.finish(phase)
        self._progress_timer.stop()
        self._render_progress()

    @pyqtSlot(object)
    def set_progress_detail(self, detail):
        self._progress_state.report_detail(detail)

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
                child.setValue(copy.deepcopy(self._default_param_values[child.name()]))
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
            if not field_name and not getattr(self.algorithmCls, 'optionalFieldSelection', False):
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

        from utils.sessionStorage import activity
        from utils.runHistory import process_run
        with activity(), process_run(self.algorithmCls,params,input_dict) as run:
            self._apply_live_preview()
            if run is not None:run.capture_result(mesh_item.pv_mesh,input_dict)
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
        requested_types = [input_field_types] if isinstance(input_field_types, str) else input_field_types
        for field_type in requested_types:
            names = field_groups.get(field_type, [])
            if getattr(self.algorithmCls, "qualifiedFieldNames", False):
                association = "point" if field_type.startswith("point_") else "cell"
                names = [mesh_item.encode_field_reference(association, name) for name in names]
            field_names.extend(names)

        field_names = list(dict.fromkeys(field_names))
        if field_names:
            field_selector.addItems(field_names)
            field_selector.setEnabled(True)

    def _preview_constraints(self):
        params = self._collect_params(show_errors=True)
        if params is None:
            return
        mesh = self.model.get_mesh(self.mesh_selector.currentText())
        if mesh is None:
            QMessageBox.warning(self, "Constraint regions", "Select a tetrahedral mesh to preview.")
            return
        try:
            self.algorithmCls.preview_constraints(self, params, mesh.pv_mesh)
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "Constraint regions", str(exc))

    def _launch(self):
        params = self._collect_params(show_errors=True)
        if self.has_params and params is None:
            return

        input_dict = self._collect_input_dict(show_errors=True)
        if input_dict is None:
            return

        self._last_input_dict = input_dict
        self._last_run_settings = self.remember_settings()
        if self._supports_live_preview():
            self._commit_live_preview(params, input_dict)
            self.model.history.append(dict(algorithm=self.algorithmCls.name(), status='baked',
                finished_utc=datetime.now(timezone.utc).isoformat(), settings=self._last_run_settings))
            self.remember_settings()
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
        self.thread.progress_detail.connect(self.set_progress_detail)
        self.thread.finished.connect(self._on_thread_finished)
        if hasattr(self.thread, "failed"):
            self.thread.failed.connect(self._on_thread_failed)
        self.thread.start()

    def _run_in_main_thread(self, params, input_dict):
        self.thread = None
        self._sync_started_at = time.time()
        try:
            algorithm = self.algorithmCls()
            algorithm.progress_changed.connect(self.set_progress)
            QApplication.processEvents()
            from utils.sessionStorage import activity, route_parameters
            from utils.runHistory import process_run
            from utils.algorithmProgress import progress_reporting
            with activity(), progress_reporting(self.set_progress_detail):
                with process_run(self.algorithmCls,params,input_dict) as run:
                    self._run_report = run.report if run is not None else None
                    result = algorithm.run(run.parameters if run is not None else route_parameters(params), **input_dict)
                    if run is not None and (result is not None or self.algorithmCls.mutatesInputMesh()):
                        run.capture_result(result,input_dict)
        except Exception:
            self._sync_finished_at = time.time()
            self._finish_progress('failed')
            self.apply_btn.setEnabled(True)
            QMessageBox.critical(self, "Algorithm Error", traceback.format_exc())
            return

        self._sync_finished_at = time.time()
        try:
            self._on_finished(result)
        except Exception as exc:
            self._on_thread_failed(f"Could not display the algorithm result: {exc}")
        finally:
            self.apply_btn.setEnabled(True)

    @pyqtSlot(int)
    def set_progress(self, progress):
        self._progress_state.report_percent(progress)

    @pyqtSlot(object)
    def _on_thread_finished(self, result):
        if self._is_closing:
            return
        try:
            self._on_finished(result)
        except Exception as exc:
            self._on_thread_failed(f"Could not display the algorithm result: {exc}")
        finally:
            self.apply_btn.setEnabled(True)

    @pyqtSlot(str)
    def _on_thread_failed(self, message):
        if self._is_closing:
            return
        details = getattr(self.thread, "error_traceback", "") or message
        print(details)
        self._finish_progress('failed')
        self.apply_btn.setEnabled(True)
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Critical)
        dialog.setWindowTitle("Algorithm Error")
        lines = message.splitlines()
        dialog.setText(lines[0] if lines else "The algorithm failed.")
        if len(lines) > 1:
            dialog.setInformativeText("\n".join(lines[1:])[:1200])
        dialog.setDetailedText(details)
        report = getattr(self.thread,'run_report',None) or getattr(self,'_run_report',None)
        if report is not None:
            from html import escape
            from PyQt5.QtCore import QUrl
            dialog.setTextFormat(Qt.RichText)
            dialog.setText(escape(lines[0] if lines else 'The algorithm failed.'))
            dialog.setInformativeText('<a href="'+escape(QUrl.fromLocalFile(str(report)).toString(),quote=True)+'">Open run report and log</a>')
        dialog.exec_()

    @pyqtSlot(object)
    def _on_finished(self, result):
        self._progress_state.loading()
        self._render_progress()
        self.result = result
        presenter = getattr(self.algorithmCls, 'present_result', None)
        presented = bool(presenter(self, result)) if presenter is not None else False
        if result is not None and not presented:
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
        elif result is None and self.algorithmCls.mutatesInputMesh():
            mesh_item = self._last_input_dict.get("mesh")
            if mesh_item is not None:
                self.model.notify_mesh_geometry_changed(mesh_item.mesh_name)

        self.model.history.append(dict(algorithm=self.algorithmCls.name(), status='completed',
            finished_utc=datetime.now(timezone.utc).isoformat(),
            settings=getattr(self, '_last_run_settings', {})))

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
        self._finish_progress('completed')

    def _disconnect_thread_signals(self, thread):
        for signal, callback in (
            (getattr(thread, "progress_changed", None), self.set_progress),
            (getattr(thread, "progress_detail", None), self.set_progress_detail),
            (getattr(thread, "finished", None), self._on_thread_finished),
            (getattr(thread, "failed", None), self._on_thread_failed),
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
            self._finish_progress('cancelled')
            try:
                thread.requestInterruption()
            except RuntimeError:
                pass
            if getattr(getattr(thread, "algorithmCls", None), "cooperativeCancellation", False):
                if thread.wait(5000):
                    self.thread = None
                    return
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
        # The application styles table labels larger than their headers.
        # Measure the actual body font so units and closing brackets remain visible.
        metrics = self.param_view.fontMetrics()

        max_w = 0
        for item in self.param_view.listAllItems():
            # Multiline parameters own a plain child item for their text editor.
            if not hasattr(item, 'param'):
                continue
            if item.isHidden() or (item.parent() is not None and not item.parent().isExpanded()):
                continue
            depth = getattr(item, "depth", 0)
            txt_w = metrics.horizontalAdvance(item.param.title())
            width = depth * indent + txt_w
            max_w = max(max_w, width)

        max_w += indent + 20
        max_w = max(max_w, 150)
        max_w = min(max_w, max(150, int(self.param_view.viewport().width() * .6)))

        header.setStretchLastSection(True)
        header.setSectionResizeMode(0, QHeaderView.Interactive)
        header.resizeSection(0, max_w)
        header.setMinimumSectionSize(80)

    def showEvent(self, event):
        super().showEvent(event)
        self.auto_adjust()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, 'has_params', False):
            self.auto_adjust()
