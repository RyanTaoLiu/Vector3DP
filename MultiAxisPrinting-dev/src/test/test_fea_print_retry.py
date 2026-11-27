"""Retry a failed path stage without changing inputs or trusting partial files."""
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from workspace_fixture import legacy_workspace
ROOT=legacy_workspace('fea_print_job.py')
PACKAGE=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('fea_print_retry_test_driver',ROOT/'model_screening/fea_print_job.py')
driver=importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.job=Path(self.temp.name).resolve()
        (self.job/'paired').mkdir();(self.job/'paths').mkdir()
        (self.job/'paired/compatible_export.json').write_text('{}')
        output=self.job/'paths/outputs'
        self.config=dict(compatible_inputs=dict(export_root=str(self.job/'paired')),
            paths={key:str(output/key) for key in ['combined_input_surfaces','remeshed_surfaces',
                'expanded_support_surfaces','toolpaths','heights']},
            clean_output_dirs=False,support_paths=dict(layer_workers=10),heights_3axis=dict(layer_workers=10))
        self.args=SimpleNamespace(job=self.job,resume=True,workers=10,height_query_threads=2)

    def run_retry(self):
        config=self.job/'paths/config.json'
        config.write_text(json.dumps(self.config))
        original=config.read_bytes()
        with patch.object(driver.subprocess,'run') as launch,redirect_stdout(StringIO()):
            driver.paths(self.args)
        self.assertEqual(config.read_bytes(),original)
        return launch

    def test_retry_uses_saved_config_and_explicit_height_threads(self):
        launch=self.run_retry()
        self.assertEqual(launch.call_count,1)
        self.assertEqual(launch.call_args.args[0][-1],str(self.job/'paths/config.json'))
        self.assertEqual(driver.os.environ['IGL_NUM_THREADS'],'2')
        settings=json.loads((self.job/'paths/worker_settings.json').read_text())
        self.assertEqual(settings['height_workers'],10)

    def test_different_source_rejected_before_launch(self):
        self.config['compatible_inputs']['export_root']=str(self.job/'other')
        with self.assertRaisesRegex(ValueError,'different paired'):self.run_retry()

    def test_cleaning_existing_output_rejected(self):
        self.config['clean_output_dirs']=True
        with self.assertRaisesRegex(ValueError,'clean_output_dirs'):self.run_retry()

    def test_completed_height_output_rejected(self):
        target=self.job/'paths/outputs/heights';target.mkdir(parents=True)
        (target/'batch_3axis.meta.json').write_text('{}')
        with self.assertRaisesRegex(FileExistsError,'Completed height'):self.run_retry()

    def test_export_checks_the_normalized_filename_before_overwriting(self):
        target=self.job/'paths/outputs/heights';target.mkdir(parents=True)
        (target/'batch_3axis.meta.json').write_text('{}')
        existing=self.job/'Already here.gcode.3mf';existing.write_bytes(b'preserve existing output')
        args=SimpleNamespace(job=self.job,output=self.job/'Already here',reference=None)
        with self.assertRaisesRegex(FileExistsError,'Choose a new archive name'):
            driver.export(args)
        self.assertEqual(existing.read_bytes(),b'preserve existing output')

    def test_export_records_the_actual_filename_with_an_added_extension(self):
        target=self.job/'paths/outputs/heights';target.mkdir(parents=True)
        (target/'batch_3axis.meta.json').write_text('{}')
        args=SimpleNamespace(job=self.job,output=self.job/'My part',reference=None,
            first_layer_speed=30.,wall_speed=60.,infill_speed=80.,flow_multiplier=.91)
        expected=self.job/'My part.gcode.3mf'
        with patch('utils.bambuExport.export_a1_job',return_value=self.job/'export_job') as launch, redirect_stdout(StringIO()):
            driver.export(args)
        self.assertEqual(launch.call_args.args[0].output_file,expected)
        saved=json.loads((self.job/'printer_export.json').read_text())
        self.assertEqual(saved['archive'],str(expected))


if __name__=='__main__':unittest.main()
