"""Real parameter dialogs and explicit, worker-only application of calibration."""
from copy import deepcopy
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication,QDialog,QPushButton
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.tools.workerCalibration import WorkerCalibration
from algorithms.curvedSupport.curvedSupport import GenerateCurvedSupportLayers,CreateCurvedSupportTree
from algorithms.toolpathGeneration.projectedToolpaths import ProjectedToolpaths,ProjectedModelSupportToolpaths
from components.meshView.meshTreeModel import MeshTreeModel
from utils.workerCalibration import CalibrationResult,apply_recommendations,settings_from_report,show_report

APP=QApplication.instance() or QApplication([])


def report():
    return dict(schema='map.worker-calibration.v1',can_apply=True,warnings=[],recommendations={
        stage:dict(workers=workers,threads=threads,median_seconds=1.,spread_fraction=.02)
        for stage,workers,threads in [('layers',2,2),('pipeline',4,1),('distance',1,1)]})


class WorkerCalibrationTests(unittest.TestCase):
    def test_calibration_has_a_discoverable_performance_menu_entry(self):
        from algorithms.algorithmMenu import workflow_menu
        menu=workflow_menu({'tools':{'_classes':[WorkerCalibration]}})
        self.assertEqual(menu['Inspection']['Performance']['_classes'],[WorkerCalibration])
        self.assertEqual(WorkerCalibration.displayName(),'Calibrate worker settings')

    def test_report_keys_match_actual_algorithm_identifiers(self):
        self.assertEqual(set(settings_from_report(report())),{
            cls.name() for cls in (GenerateCurvedSupportLayers,CreateCurvedSupportTree,ProjectedToolpaths,ProjectedModelSupportToolpaths)})

    def test_apply_preserves_geometry_inputs_and_other_actions(self):
        original={'Projected Toolpaths':dict(parameters=dict(spacing=.6,density=.15),inputs=dict(mesh='model')),
                  'Other':dict(parameters=dict(weight=3),inputs={})}
        model=SimpleNamespace(algorithm_settings=deepcopy(original))
        apply_recommendations(model,report())
        self.assertEqual(original['Projected Toolpaths']['parameters'],dict(spacing=.6,density=.15))
        entry=model.algorithm_settings['Projected Toolpaths']
        self.assertEqual(entry['inputs'],dict(mesh='model'))
        self.assertEqual(entry['parameters'],dict(spacing=.6,density=.15,layer_workers=4,native_threads_per_worker=1))
        self.assertEqual(model.algorithm_settings['Other'],original['Other'])

    def test_incomplete_or_invalid_report_cannot_apply(self):
        model=SimpleNamespace(algorithm_settings={})
        for bad in [dict(report(),can_apply=False),dict(report(),schema='unknown')]:
            with self.assertRaises(ValueError):apply_recommendations(model,bad)
            self.assertEqual(model.algorithm_settings,{})
        bad=report();bad['recommendations']['layers']['workers']=True
        with self.assertRaises(ValueError):apply_recommendations(model,bad)

    def test_surface_field_settings_are_left_alone(self):
        original=dict(parameters=dict(planning_approach='Surface-field (experimental)',layer_workers=3),inputs={})
        model=SimpleNamespace(algorithm_settings={'Projected Toolpaths':deepcopy(original)})
        apply_recommendations(model,report())
        self.assertEqual(model.algorithm_settings['Projected Toolpaths'],original)

    def test_future_real_dialogs_restore_calibrated_values(self):
        model=MeshTreeModel();apply_recommendations(model,report())
        for cls in (GenerateCurvedSupportLayers,CreateCurvedSupportTree,ProjectedToolpaths,ProjectedModelSupportToolpaths):
            widget=AlgorithmWidget(cls,model=model);self.addCleanup(widget.close)
            expected=settings_from_report(report())[cls.name()]
            params=widget._collect_params(False)
            for key,value in expected.items():self.assertEqual(getattr(params,key),value,(cls.name(),key))

    def test_calibration_dialog_needs_no_mesh_and_report_is_not_inserted_as_mesh(self):
        model=MeshTreeModel();widget=AlgorithmWidget(WorkerCalibration,model=model);self.addCleanup(widget.close)
        self.assertIsNone(widget.mesh_selector)
        self.assertEqual(widget._collect_params(False).maximum_processes,8)
        result=CalibrationResult(Path('report.json'))
        with patch('utils.workerCalibration.show_report') as show:
            widget._on_finished(result);show.assert_called_once_with(widget,result)
        self.assertEqual(model.rowCount(),0)
        self.assertEqual(model.history[-1]['status'],'completed')

    def test_algorithm_runs_through_cancellable_bridge_with_live_progress(self):
        with TemporaryDirectory() as tmp:
            action=WorkerCalibration();values=[];action.progress_changed.connect(values.append)
            def cli(bundle,python,*args,**kwargs):
                self.assertEqual(kwargs['entrypoint'],'calibration.py')
                kwargs['on_output']('not JSON\n')
                kwargs['on_output']('{"calibration_progress":3,"total":6}\n')
                target=Path(args[0]);target.mkdir(parents=True)
                (target/'report.json').write_text(json.dumps(report()))
            with patch('algorithms.tools.workerCalibration.run_cli',side_effect=cli), \
                 patch('algorithms.tools.workerCalibration.default_pipeline_python',return_value='python'):
                result=action.run(WorkerCalibration.Parameters(output_folder=Path(tmp)))
            self.assertTrue(result.report.is_file())
            self.assertEqual(values,[5,52,100])

    def test_bridge_delivers_real_child_progress_and_retains_report_parsing(self):
        from utils.projectedPipeline import run_cli
        with TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            (tmp/'progress.py').write_text('print(\'{"calibration_progress":1,"total":2}\',flush=True)\n'
                                          'print(\'{"outputs":{"report":"ok"}}\',flush=True)\n')
            lines=[]
            result=run_cli(tmp,sys.executable,entrypoint='progress.py',on_output=lines.append)
            self.assertEqual(result['outputs']['report'],'ok')
            self.assertEqual(len(lines),2)
            self.assertEqual(json.loads(lines[0])['calibration_progress'],1)

    def test_explicit_native_budget_reaches_both_toolpath_configurations(self):
        import pyvista as pv
        module='algorithms.toolpathGeneration.projectedToolpaths'
        with TemporaryDirectory() as tmp:
            tmp=Path(tmp);source=tmp/'source';source.mkdir()
            (source/'compatible_export.json').write_text(json.dumps(dict(complete_layers=True,contact_gap=.4,plate=0)))
            records=[dict(file='0_0.obj',main_index=0,sub_index=0,role_classification='connected_patch_endpoint_proximity_v1')]
            for part in ('model','support'):(source/f'{part}_layer_manifest.json').write_text(json.dumps(records))
            for cls,native in ((ProjectedToolpaths,2),(ProjectedModelSupportToolpaths,2),
                               (ProjectedToolpaths,0),(ProjectedModelSupportToolpaths,0)):
                with self.subTest(action=cls.name(),native=native):
                    observed=[]
                    def cli(bundle,python,command,*args,**kwargs):
                        if command=='init-config':
                            observed.extend(args);Path(args[args.index('--config')+1]).write_text('{}')
                        if command=='run':return dict(outputs=dict(heights=str(tmp)),report_file=str(tmp/'report.json'))
                    kwargs=dict(output_folder=tmp/'jobs',native_threads_per_worker=native,planning_approach='Projected')
                    if cls is ProjectedModelSupportToolpaths:kwargs['compatible_folder']=source
                    with patch(module+'.run_cli',side_effect=cli),patch(module+'.export_layers'), \
                         patch(module+'.load_toolpaths',return_value=pv.MultiBlock()), \
                         patch('utils.supportWorkflow.paired_geometry_metadata',return_value=dict(contact_gap=.4,plate=0)):
                        action=cls()
                        run=action._run_once if cls is ProjectedModelSupportToolpaths else action.run
                        run(cls.Parameters(**kwargs),mesh=SimpleNamespace(pv_mesh=pv.MultiBlock()))
                    expected='execution.native_threads_per_worker=2'
                    if native:self.assertIn(expected,observed)
                    else:self.assertFalse(any(str(value).startswith('execution.native_threads_per_worker=') for value in observed))

    def test_results_dialog_only_applies_on_explicit_click(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'report.json';path.write_text(json.dumps(report()))
            model=MeshTreeModel();parent=AlgorithmWidget(WorkerCalibration,model=model);self.addCleanup(parent.close)
            failures=[]
            def interact():
                try:
                    dialog=APP.activeModalWidget()
                    self.assertIsInstance(dialog,QDialog)
                    self.assertEqual(model.algorithm_settings,{})
                    button=next(b for b in dialog.findChildren(QPushButton) if b.text()=='Apply to future dialogs')
                    button.click();self.assertTrue(model.algorithm_settings)
                    self.assertFalse(button.isEnabled())
                except BaseException as error:failures.append(error)
                finally:APP.activeModalWidget().accept()
            QTimer.singleShot(0,interact)
            show_report(parent,CalibrationResult(path))
            if failures:raise failures[0]


if __name__=='__main__':unittest.main()
