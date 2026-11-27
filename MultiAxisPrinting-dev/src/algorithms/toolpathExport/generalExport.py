"""Controller-independent geometry exchange and profiled Cartesian FFF export."""
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field
from PyQt5.QtCore import QThread
from PyQt5.QtWidgets import QComboBox, QFileDialog, QHBoxLayout, QMessageBox, QPushButton, QWidget

from algorithms.algorithmBase import AlgorithmBase
from utils.globalVars import BASE_DIR
from utils.meshType import meshType
from utils.generalExport import MachineProfile, load_profile, save_profile, export_gcode, export_points, scalar, walk_datasets
from utils.bambuExport import store_export_path


EXPORTS = Path(BASE_DIR)/'data'/'general_exports'
PROFILES = Path(BASE_DIR).resolve().parent/'machine_profiles'


def check_cancelled():
    if QThread.currentThread().isInterruptionRequested():
        raise InterruptedError('Export cancelled.')


def profile_from_root(root):
    return MachineProfile.model_validate({key: root.child(key).value() for key in MachineProfile.model_fields})


def apply_profile(root, profile):
    # Validate the entire document before changing any control.
    profile = MachineProfile.model_validate(profile)
    with root.treeChangeBlocker():
        for key, value in profile.model_dump().items():
            root.child(key).setValue(value)


class GeneralGCodeExport(AlgorithmBase):
    cooperativeCancellation = True

    class Parameters(MachineProfile):
        check_support_backing: bool = Field(default=False,title='Check unsupported support runs (warning only)',
            description='Optional support-start diagnostics. Findings warn and continue; disabled checks are not evaluated.',
            json_schema_extra={'advanced': True})
        output_file: Path = Field(default=EXPORTS/'toolpaths.gcode', title='Save G-code as',
            json_schema_extra={'fileMode': 'AnyFile', 'acceptMode': 'AcceptSave', 'nameFilter': 'G-code (*.gcode)'})

    @classmethod
    def configure_dialog(cls, widget):
        widget.param_root.child('schema_version').setOpts(visible=False)
        buttons = QWidget(widget)
        layout = QHBoxLayout(buttons)
        presets = QComboBox(buttons)
        presets.addItem('Choose a built-in profile…', None)
        for name, label in [('generic_cartesian_fff.json','Generic Cartesian FFF'), ('flsun_q5_layer2gcode.json','FLSUN Q5 · Layer2Gcode')]:
            if (PROFILES/name).is_file(): presets.addItem(label, str(PROFILES/name))
        apply = QPushButton('Apply preset', buttons)
        load = QPushButton('Load machine profile…', buttons)
        save = QPushButton('Save machine profile…', buttons)
        layout.addWidget(presets)
        layout.addWidget(apply)
        layout.addWidget(load)
        layout.addWidget(save)
        widget.layout().insertWidget(2, buttons)

        def load_clicked():
            path, _ = QFileDialog.getOpenFileName(widget, 'Load machine profile', str(PROFILES), 'Machine profile (*.json)')
            if path:
                try:
                    apply_profile(widget.param_root, load_profile(path))
                except (OSError, ValueError) as error:
                    QMessageBox.warning(widget, 'Machine profile', str(error))

        def save_clicked():
            path, _ = QFileDialog.getSaveFileName(widget, 'Save machine profile', 'machine_profile.json', 'Machine profile (*.json)')
            if path:
                try:
                    save_profile(path, profile_from_root(widget.param_root))
                except (OSError, ValueError) as error:
                    QMessageBox.warning(widget, 'Machine profile', str(error))
        load.clicked.connect(load_clicked)
        save.clicked.connect(save_clicked)
        def apply_clicked():
            if presets.currentData():
                try: apply_profile(widget.param_root, load_profile(presets.currentData()))
                except (OSError, ValueError) as error: QMessageBox.warning(widget, 'Machine profile', str(error))
        apply.clicked.connect(apply_clicked)

    def run(self, params, **kwargs):
        source = kwargs['mesh'].pv_mesh
        profile = MachineProfile.model_validate({key: getattr(params, key) for key in MachineProfile.model_fields})
        output = Path(params.output_file).resolve()
        if output.suffix.lower() != '.gcode':
            output = output.with_suffix('.gcode')
        report = export_gcode(source.copy(deep=True), output, profile, check_cancelled, self.progress_changed.emit, check_support_backing=params.check_support_backing)
        store_export_path(source, 'general_gcode', output)
        store_export_path(source, 'general_gcode_report', output.with_suffix('.gcode.json'))
        print(f'General G-code saved: {output}\nProfile / extrusion report: {output}.json\nDeposited filament: {report["deposited_filament_mm"]:.3f} mm. No physical machine validation performed.')
        for warning in report.get('warnings', []): print('Export note: '+warning)

    @classmethod
    def name(cls): return 'General Cartesian G-code'

    @classmethod
    def introduction(cls):
        return 'Export fixed-axis, single-extruder Cartesian FFF G-code. Load/save a reusable machine profile. Configure printer-specific start/end code and bounds; default values are a template, not a tested printer profile.'

    @classmethod
    def help(cls):
        return ('Select a generated toolpath collection, not layer surfaces. Uses the selected in-memory coordinates, widths, measured heights and line connectivity; viewer edits therefore affect export. '
                'Save/load JSON profiles with start/end G-code, extrusion model, filament diameter, flow, role speeds/accelerations, retract/prime settings, offsets and rectangular/circular bounds. '
                'Saved planner tags stay attached to extrusion line cells; role settings do not use file names or collection positions. First-layer overrides use saved main/job-start indices. Reload older height jobs to preserve these tags. '
                'The FLSUN Q5 preset imports the saved Layer2Gcode tuning. Its firmware handles delta inverse kinematics from the generated XYZ moves. '
                'Profile values also survive project saving and are copied into the export JSON report. Stored widths override the fallback; heights never fall back. '
                'Extrusion averages endpoint cross-section areas and uses 3D segment length. Flow is applied once; volumetric E is disabled and firmware flow set to 100 percent. '
                'XYZ is absolute Z-up in millimeters; E may be relative or absolute. Each disconnected strand starts with a non-extruding move. '
                'Travel defaults to the height printed so far plus clearance. The standard toolpath-generation stage saves patch order; this exporter preserves the selected collection sequence. An optional saved fixed-axis tool box enables checked low-clearance short transfers. Entire-job lifts remain selectable. Bounds include lifts; start/end code is user-managed. '
                'Experimental, layer-normal, unresolved-height and over-limit support jobs remain blocked. Five-axis G-code requires an additional machine-specific postprocessor. '
                'No swept-tool, physical-machine or pre/post-code validation is performed. Existing G-code is not overwritten. The Bambu A1 action remains separate.')

    @classmethod
    def inputMeshTypes(cls): return [meshType.MULTIBLOCK, meshType.TOOL_PATH]

    @classmethod
    def inputFieldTypes(cls): return None


class ToolpathPointExport(AlgorithmBase):
    cooperativeCancellation = True

    class Parameters(BaseModel):
        output_folder: Path = Field(default=EXPORTS, title='Output parent folder', description='Creates a fresh timestamped folder containing one numeric file per disconnected path.', json_schema_extra={'fileMode': 'Directory'})
        format: Literal['Automatic', 'XYZ (3-axis)', 'XYZ + normal (5-axis)'] = Field(default='Automatic', title='Point format', description='Automatic uses XYZ + normal for recorded layer-normal / 5-axis paths; otherwise XYZ. Explicit selection overrides format only, not geometry or machine-export guards.')
        include_manifest: bool = Field(default=True, title='Include index / metadata JSON', description='Recommended: records file ordering, source labels, roles and inspection-only flags. Disable for a folder of numeric files only.')

    def run(self, params, **kwargs):
        source = kwargs['mesh'].pv_mesh
        snapshot = source.copy(deep=True)
        normal = params.format == 'XYZ + normal (5-axis)'
        if params.format == 'Automatic':
            normal = any(scalar(item, 'tool_motion', '') == 'layer_normal' or scalar(item, 'generator_axes') == 5
                         for _, item in walk_datasets(snapshot))
        folder = Path(params.output_folder).resolve()/('points_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
        manifest = export_points(snapshot, folder, normal, params.include_manifest, check_cancelled)
        from utils.sessionStorage import preserve_export
        preserve_export(folder)
        store_export_path(source, 'toolpath_point_export', folder)
        self.progress_changed.emit(100)
        print(f'Toolpath point files saved: {folder}\n{len(manifest["paths"])} separate paths; columns: {", ".join(manifest["columns"])}. Geometry exchange, not a machine program.')

    @classmethod
    def name(cls): return 'Toolpath Point Files'

    @classmethod
    def introduction(cls): return 'Export plain numeric XYZ or XYZ + tool-normal files. One file per disconnected extrusion path; coordinates remain in the current host frame. Available for experimental 5-axis inspection results too.'

    @classmethod
    def help(cls):
        return ('Select toolpath lines. Each .txt file contains only whitespace-separated x y z, optionally nx ny nz, in path order. '
                'Positions are millimeters in the current host frame. Normals are normalized without reversing their sign; no missing normals are invented. '
                'Files are named by stored layer and strand index, with zero padding for alphabetical ordering. No path is joined across a travel break. '
                'Optional manifest.json records columns, source names, roles and existing diagnostic guards. No travel motion, extrusion or rotary angles are implied. '
                'Experimental/unresolved paths may be exported for inspection; these files do not certify printable motion or bypass the G-code guards.')

    @classmethod
    def inputMeshTypes(cls): return [meshType.MULTIBLOCK, meshType.TOOL_PATH]

    @classmethod
    def inputFieldTypes(cls): return None
