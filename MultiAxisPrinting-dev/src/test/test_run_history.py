"""Per-operation retention and report links; all deletion calls intercepted."""
import io
import json
import logging
import os
from pathlib import Path
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4
import zipfile
from pydantic import BaseModel
from utils import sessionStorage as storage,runHistory as history


class Parameters(BaseModel):
    output_folder:Path = Path()
    source:Path = Path()

class FieldProcess:
    @classmethod
    def displayName(cls):return 'Field optimization'

class LayerProcess:
    @classmethod
    def displayName(cls):return 'Layer extraction'


@unittest.skipUnless(os.environ.get('CLEANUP_JOB_DIR'),'Use tracked run-history validation')
class RunHistoryTests(unittest.TestCase):
    def setUp(self):
        self.parent = Path(os.environ['CLEANUP_JOB_DIR'])/'fixtures'/uuid4().hex
        self.parent.mkdir(parents=True)
        self.session = storage.Session(self.parent/'sessions')
        self.patch = patch.object(storage,'_CURRENT',self.session);self.patch.start();self.addCleanup(self.patch.stop)
        self.removed = [];self.directories = []
        for module in (storage,history):
            p = patch.object(module,'_remove_file',side_effect=self.removed.append);p.start();self.addCleanup(p.stop)
            p = patch.object(module,'_remove_directory',side_effect=self.directories.append);p.start();self.addCleanup(p.stop)

    def run_job(self,algorithm=FieldProcess,source=Path()):
        from utils.globalVars import BASE_DIR
        params = Parameters(output_folder=Path(BASE_DIR)/'data/five_axis_field_jobs',source=source)
        with history.process_run(algorithm,params,{}) as run:
            folder = run.parameters.output_folder/'actual_job'
            folder.mkdir(parents=True)
            (folder/'checkpoint.pt').write_text('checkpoint')
            (folder/'config.json').write_text(json.dumps({'input':str(source)}))
            (folder/'summary.json').write_text('{"status":"passed"}')
            (folder/'layers.obj').write_text('generated mesh')
            run.output = folder
        return run

    def restart(self):
        self.session.close()
        self.session = storage.Session(self.parent/'sessions');storage._CURRENT = self.session

    def test_latest_survives_close_and_next_session_supersedes_only_same_operation(self):
        first = self.run_job();layer = self.run_job(LayerProcess)
        self.restart()
        self.assertNotIn(first.output/'checkpoint.pt',self.removed)
        self.assertNotIn(layer.output/'layers.obj',self.removed)
        second = self.run_job()
        self.session.close()
        self.assertIn(first.output/'checkpoint.pt',self.removed)
        self.assertNotIn(second.output/'checkpoint.pt',self.removed)
        self.assertNotIn(layer.output/'layers.obj',self.removed)
        self.assertNotIn(layer.root/'run.log',self.removed)

    def test_saved_run_and_latest_dependency_keep_old_data_across_restarts(self):
        old = self.run_job()
        self.restart()
        dependent = self.run_job(LayerProcess,source=old.output/'checkpoint.pt')
        latest = self.run_job()
        self.session.close()
        self.assertNotIn(old.output/'checkpoint.pt',self.removed)
        self.assertIn(old.row['id'],dependent.row['dependencies'])
        # Explicit Keep run is separate from latest and survives another replacement.
        self.session = storage.Session(self.parent/'sessions');storage._CURRENT = self.session
        history.pin(self.session,latest.root)
        newest = self.run_job()
        self.session.close()
        self.assertNotIn(latest.output/'checkpoint.pt',self.removed)
        self.assertNotIn(newest.output/'checkpoint.pt',self.removed)

    def test_saved_project_can_pin_a_run_from_a_previous_session(self):
        old = self.run_job();self.restart()
        storage.pin_dependencies([old.output/'config.json'])
        self.run_job();self.session.close()
        self.assertNotIn(old.output/'checkpoint.pt',self.removed)
        row = next(r for r in history.list_runs(self.parent/'sessions') if r['id']==old.row['id'])
        self.assertTrue(row['saved'])

    def test_active_and_failed_latest_are_retained(self):
        from utils.globalVars import BASE_DIR
        params = Parameters(output_folder=Path(BASE_DIR)/'data/five_axis_field_jobs')
        with self.assertRaisesRegex(RuntimeError,'test failure'):
            with history.process_run(FieldProcess,params,{}) as failed:
                raise RuntimeError('test failure')
        with history.process_run(LayerProcess,params,{}) as active:
            self.run_job(LayerProcess)
            history.prune(self.session)
            self.assertNotIn(active.root/'run.log',self.removed)
        self.session.close()
        self.assertNotIn(failed.root/'run.log',self.removed)
        self.assertIn('test failure',(failed.root/'run.log').read_text())

    def test_explicit_export_survives_when_obsolete_work_data_is_removed(self):
        run = self.run_job()
        final = run.output/'final.gcode';final.write_text('saved final')
        storage.preserve_export(final)
        self.run_job();self.session.close()
        self.assertIn(run.output/'layers.obj',self.removed)
        self.assertNotIn(final,self.removed)

    def test_latest_external_export_staging_survives_then_superseded_staging_expires(self):
        with history.process_run(FieldProcess,Parameters(),{}) as first:
            external = storage.working_directory(self.parent/'exports','first')
            (external/'bare.txt').write_text('bare export')
        self.restart()
        self.assertNotIn(external/'bare.txt',self.removed)
        self.run_job();self.session.close()
        self.assertIn(external/'bare.txt',self.removed)

    def test_report_zip_is_independent_and_does_not_include_computation_data(self):
        run = self.run_job();archive = history.export_report(run.row,self.parent/'saved_report.zip')
        with zipfile.ZipFile(archive) as result:
            names = result.namelist()
            self.assertIn('index.html',names)
            self.assertTrue(any(name.endswith('run.log') for name in names))
            self.assertTrue(any(name.endswith('summary.json') for name in names))
            self.assertFalse(any(name.endswith(('.pt','.obj')) for name in names))
            content = result.read('diagnostics_0/report.html').decode()
            self.assertNotIn((run.root/'run.log').as_uri(),content)
            self.assertIn('href="run.log"',content)
        self.assertFalse(history.list_runs(self.parent/'sessions')[0]['saved'])
        self.run_job();self.session.close()
        self.assertNotIn(archive,self.removed)
        self.assertIn(run.output/'layers.obj',self.removed)

    def test_custom_output_directory_is_not_adopted_or_deleted(self):
        custom = self.parent/'custom'
        with history.process_run(FieldProcess,Parameters(output_folder=custom),{}) as run:
            self.assertEqual(run.parameters.output_folder,custom)
            custom.mkdir();(custom/'original.pt').write_text('custom data')
        self.run_job();self.session.close()
        self.assertNotIn(custom/'original.pt',self.removed)

    def test_wrong_owner_and_historical_folder_are_not_deleted(self):
        old = self.run_job();self.run_job()
        (old.root/history.MARKER).write_text('{}')
        historic = self.parent/'sessions'/'historic'/'data.obj'
        historic.parent.mkdir();historic.write_text('historic')
        result = self.session.close()
        self.assertTrue(result['deferred'])
        self.assertNotIn(old.output/'layers.obj',self.removed)
        self.assertNotIn(historic,self.removed)

    def test_thread_specific_log_buffers_do_not_mix_partial_lines(self):
        from components.logger.logHandler import StreamToLogger
        messages = []
        logger = logging.getLogger('test.run.buffers');logger.setLevel(logging.INFO);logger.propagate=False
        handler = logging.Handler();handler.emit=lambda record:messages.append(record.getMessage())
        logger.addHandler(handler);self.addCleanup(logger.removeHandler,handler)
        stream = StreamToLogger(logger,logging.INFO,io.StringIO())
        written = threading.Event();complete = threading.Event()
        def other():
            stream.write('other partial');written.set();complete.wait();stream.write(' line\n')
        thread = threading.Thread(target=other);thread.start();written.wait()
        stream.write('main line\n');complete.set();thread.join()
        self.assertCountEqual(messages,['main line','other partial line'])

    def test_report_paths_are_clickable_and_remote_links_are_not_opened(self):
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtCore import QUrl
        from components.logger.loggerWidget import LoggerWidget
        from utils.reportLinks import report_links
        app = QApplication.instance() or QApplication([])
        run = self.run_job();text = 'Run report: '+str(run.report)
        self.assertEqual(report_links(text)[0][2],run.report)
        self.assertEqual(report_links(json.dumps({'report_file':str(run.report)}))[0][2],run.report)
        widget = LoggerWidget();self.addCleanup(widget.close)
        widget.append_log_message(logging.WARNING,text);widget._flush_pending()
        self.assertIn('href=',widget.log_output.toHtml())
        with patch('components.logger.loggerWidget.QDesktopServices.openUrl') as opened:
            widget._open_report_link(QUrl('https://example.com'))
            opened.assert_not_called()
            widget._open_report_link(QUrl.fromLocalFile(str(run.report)))
            opened.assert_called_once()

    def test_memory_only_result_reopens_and_run_dialog_can_save_its_report(self):
        import pyvista as pv
        from PyQt5.QtWidgets import QApplication,QWidget
        from components.meshView.meshTreeModel import MeshTreeModel
        from components.logger.runHistoryDialog import RunHistoryDialog
        app = QApplication.instance() or QApplication([])
        mesh = pv.MultiBlock({'0_0':pv.Plane().triangulate()})
        with history.process_run(LayerProcess,Parameters(),{}) as run:
            run.capture_result(mesh,{})
        self.assertTrue(Path(run.row['results'][0]['path']).is_file())
        restored = pv.read(run.row['results'][0]['path'])
        self.assertEqual(restored.n_blocks,1)
        self.assertEqual(str(restored.field_data['desktop_run'][0]),str(run.root/'result'))
        self.assertEqual(str(restored[0].field_data['desktop_run'][0]),str(run.root/'result'))
        owner = QWidget();owner.model = MeshTreeModel();self.addCleanup(owner.close)
        dialog = RunHistoryDialog(owner);self.addCleanup(dialog.close)
        dialog.load_result()
        self.assertEqual(owner.model.rowCount(),1)
        destination = self.parent/'kept_log.zip'
        with patch('components.logger.runHistoryDialog.QFileDialog.getSaveFileName',return_value=(str(destination),'')):
            dialog.save_report()
        self.assertTrue(destination.is_file())
        dialog.keep_run()
        self.assertTrue(history.list_runs(self.parent/'sessions')[0]['saved'])

    def test_run_log_retains_actual_printed_output_and_settings(self):
        import sys
        from components.logger.logHandler import StreamToLogger
        logger = logging.getLogger('MultiAxisPrintingApp')
        previous = logger.level;logger.setLevel(logging.INFO);self.addCleanup(logger.setLevel,previous)
        stream = StreamToLogger(logger,logging.INFO,io.StringIO())
        with patch.object(sys,'stdout',stream):
            with history.process_run(FieldProcess,Parameters(),{}) as run:
                print('real progress from a backend')
        self.assertIn('real progress from a backend',(run.root/'run.log').read_text())
        self.assertIn('parameters',json.loads((run.root/'run.json').read_text()))

    def test_selected_child_layer_retains_its_source_run_without_linking_output_parents(self):
        import pyvista as pv
        from types import SimpleNamespace
        from components.dataManager.projectIO import _mesh_links,_dependency_roots
        mesh = pv.MultiBlock({'0_0':pv.Plane()})
        with history.process_run(LayerProcess,Parameters(),{}) as source:
            source.capture_result(mesh,{})
        links = [dict(path=str(path)) for _,path in _mesh_links(mesh[0])]
        self.assertEqual(_dependency_roots(links),[source.root/'result'])
        with history.process_run(FieldProcess,Parameters(),{'mesh':SimpleNamespace(pv_mesh=mesh[0])}) as dependent:
            pass
        self.assertIn(source.row['id'],dependent.row['dependencies'])

    def test_history_failure_does_not_block_computation_or_remove_work(self):
        with patch.object(history,'Run',side_effect=OSError('report disk unavailable')):
            with history.process_run(FieldProcess,Parameters(),{}) as run:
                self.assertIsNone(run)
                output = storage.job_folder('five_axis_field_jobs')/'calculated.pt'
                output.parent.mkdir();output.write_text('computed successfully')
        self.session.close()
        self.assertNotIn(output,self.removed)

    def test_discovered_algorithm_hash_changes_do_not_create_a_new_process(self):
        first_type=type('Discovered',(),dict(__module__='_algo_bambuA1_1234',displayName=classmethod(lambda cls:'A1')))
        second_type=type('Discovered',(),dict(__module__='_algo_bambuA1_-9876',displayName=classmethod(lambda cls:'A1')))
        old=self.run_job(first_type)
        # Migrate an already-written R1 record as well as writing stable new IDs.
        with history.catalogue(self.session.root.parent) as data:
            data['runs'][old.row['id']]['process']='_algo_bambuA1_1234.Discovered'
        self.restart()
        latest=self.run_job(second_type)
        self.assertEqual(sum(row['latest'] for row in history.list_runs(self.session.root.parent)),1)
        self.session.close()
        self.assertIn(old.output/'checkpoint.pt',self.removed)
        self.assertNotIn(latest.output/'checkpoint.pt',self.removed)

if __name__=='__main__':unittest.main()
