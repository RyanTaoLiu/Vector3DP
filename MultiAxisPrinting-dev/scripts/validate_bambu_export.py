"""Exercise the real projected -> bare -> A1 archive workflow without printing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch
from types import SimpleNamespace
from uuid import uuid4
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pyvista as pv
from PyQt5.QtWidgets import QApplication, QMenu
from algorithms.algorithmBase import AlgorithmBase
from algorithms.algorithmManager import AlgorithmManager, find_algorithm_dir_categorized
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.toolpathGeneration.projectedToolpaths import ProjectedToolpaths
from algorithms.toolpathExport.bambuA1 import BambuA1Export
from components.meshView.meshTreeModel import MeshTreeModel
from utils.meshType import meshType
from utils.projectedPipeline import load_toolpaths
from utils.bambuExport import bare_bounds, read_export_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-heights', type=Path)
    args = parser.parse_args()
    destination = ROOT / 'data/projected_jobs/bambu_validation' / uuid4().hex[:10]
    destination.mkdir(parents=True)
    app = QApplication.instance() or QApplication([])
    if args.source_heights:
        paths = load_toolpaths(args.source_heights)
    else:
        layers = pv.MultiBlock({f'{i}_0': pv.Plane(center=(0, 0, .2 * (i + 1)), i_size=8,
            j_size=8, i_resolution=2, j_resolution=2).triangulate() for i in range(3)})
        paths = ProjectedToolpaths().run(ProjectedToolpaths.Parameters(output_folder=destination / 'paths'),
                                        mesh=SimpleNamespace(pv_mesh=layers))
    model = MeshTreeModel()
    model.add_mesh(paths, 'Generated paths', meshType.MULTIBLOCK)
    widget = AlgorithmWidget(BambuA1Export, model=model)
    assert widget.mesh_selector.count() > 0
    assert 'pipeline_folder' not in BambuA1Export.Parameters.model_fields
    assert 'python_executable' not in BambuA1Export.Parameters.model_fields
    save_parameter = widget.param_root.child('output_file')
    save_item = next(item for item in widget.param_view.listAllItems() if item.param is save_parameter)
    chosen = str(destination / 'exports' / 'Validation A1 café.gcode.3mf')
    with patch('pyqtgraph.parametertree.parameterTypes.file.popupFilePicker', return_value=chosen) as picker:
        save_item._retrieveFileSelection_gui()
        assert picker.call_args.kwargs['acceptMode'] == 'AcceptSave'
        assert picker.call_args.kwargs['fileMode'] == 'AnyFile'
        assert save_parameter.value() == chosen
    with patch('pyqtgraph.parametertree.parameterTypes.file.popupFilePicker', return_value=None):
        save_item._retrieveFileSelection_gui()
        assert save_parameter.value() == chosen, 'Cancel changed the destination'
    widget.close()
    manager = AlgorithmManager(model=model)
    menu = QMenu()
    manager.set_actions_for_menu(menu)
    export_menu = next(action.menu() for action in menu.actions() if action.text() == 'Toolpath export')
    assert [action.text() for action in export_menu.actions()] == ['Bambu A1 3MF']
    params = BambuA1Export.Parameters(output_file=destination / 'exports' / 'Validation A1 café.gcode.3mf',
                                    first_layer_speed=23, wall_speed=41, infill_speed=57,
                                    print_acceleration=450, travel_speed=120)
    BambuA1Export().run(params, mesh=SimpleNamespace(pv_mesh=paths))
    archive_path = read_export_path(paths, 'bambu_a1_archive')
    assert archive_path == params.output_file.resolve()
    job = read_export_path(paths, 'bambu_a1_job')
    assert json.loads((job / 'export_report.json').read_text())['bead_cross_section'] == 'rounded_rectangle'
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        data = archive.read('Metadata/plate_1.gcode')
        assert archive.read('Metadata/plate_1.gcode.md5').decode().strip().upper() == hashlib.md5(data).hexdigest().upper()
        text = data.decode()
        assert '; printer_model = Bambu Lab A1' in text
        assert '; spiral_mode = 1' in text
        assert '; CHANGE_LAYER' in text
        plate = json.loads(archive.read('Metadata/plate_1.json'))
        assert plate['first_extruder'] == 0
    config = json.loads((job / 'a1_pipeline.json').read_text())
    assert config['assemble']['role_feedrates']['inner_raster'] == 57 * 60
    assert config['assemble']['role_feedrates']['boundary_loop'] == 41 * 60
    # Check actual motion, not only serialized options.
    for speed in (23 * 60, 41 * 60, 57 * 60):
        assert re.search(rf'(?m)^G[01].*\bF{speed}(?:\.0+)?(?:\s|$)', text), f'Missing motion speed {speed}'
    assert re.search(r'(?m)^M204 S450(?:\.0+)?(?:\s|$)', text)
    assert list((job / 'bare').glob('*_0.gcode'))
    lower, upper = bare_bounds(job / 'bare')
    assert (lower[0] + upper[0]) / 2 == 128
    assert (lower[1] + upper[1]) / 2 == 128
    assert Path(config['generated_assemble_config']).parent == job
    assert Path(config['assemble']['pre_code']).parent == job
    assert Path(config['package']['output']).parent == job
    report = {'status': 'passed', 'archive': str(archive_path), 'source_heights': str(paths.field_data['pipeline_heights'][0]),
              'checked': ['menu and dialog', 'bare snippets', 'A1 archive CRC/MD5', 'T0 metadata',
                          'actual role feedrates and acceleration', 'centering', 'nonplanar preview markers']}
    (destination / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
