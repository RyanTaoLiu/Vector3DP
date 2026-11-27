"""The workflow launcher resolves a compatible interpreter without shell activation."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from workspace_fixture import legacy_workspace
ROOT=legacy_workspace('fea_workflow.py')
PACKAGE=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('fea_workflow_test',ROOT/'model_screening/fea_workflow.py')
workflow=importlib.util.module_from_spec(spec);spec.loader.exec_module(workflow)


class WorkflowLauncherTests(unittest.TestCase):
    def test_explicit_interpreter_is_validated_and_never_silently_falls_back(self):
        actual=workflow.find_python({'FEA_PYTHON':sys.executable})
        self.assertEqual(actual,Path(sys.executable).resolve())
        with self.assertRaises(FileNotFoundError):workflow.find_python({'FEA_PYTHON':'missing/python.exe'})

    def test_argument_lists_preserve_spaces_and_extensions_without_a_shell(self):
        arguments=['--job','folder with spaces','--output','a & b.gcode.3mf']
        command=workflow.build_command('export',arguments,Path(sys.executable))
        self.assertEqual(command[-5:],['export',*arguments])
        self.assertEqual(command[1],'-u')
        self.assertTrue(command[2].endswith('fea_print_job.py'))
        self.assertEqual(workflow.build_command('gui',[],Path(sys.executable))[-1],str(workflow.APP/'src/main.py'))
        self.assertTrue(workflow.build_command('contact-view',[],Path(sys.executable))[-1].endswith('view_support_contact_issue.py'))
        self.assertEqual(workflow.build_command('height-issues',[],Path(sys.executable))[-1],'--interactive')
        report=['report with spaces.json','--remaining']
        command=workflow.build_command('height-review',report,Path(sys.executable))
        self.assertEqual(command[-2:],report)
        self.assertTrue(command[2].endswith('view_job_height_flags.py'))

    def test_environment_is_scoped_and_selects_the_native_renderer(self):
        original={'PATH':'original','MKL_NUM_THREADS':'99','QT_QPA_PLATFORM':'offscreen','PYVISTA_OFF_SCREEN':'true'}
        environment=workflow.command_environment(Path(sys.executable),'gui',original)
        self.assertEqual(original['MKL_NUM_THREADS'],'99')
        self.assertEqual(environment['MKL_NUM_THREADS'],'1')
        self.assertEqual(environment['IGL_NUM_THREADS'],'2')
        self.assertEqual(environment['PYVISTA_OFF_SCREEN'],'false')
        if workflow.os.name=='nt':self.assertEqual(environment['QT_QPA_PLATFORM'],'windows')
        self.assertEqual(workflow.command_environment(Path(sys.executable),'height-review',original)['PYVISTA_OFF_SCREEN'],'false')
        self.assertIn('original',environment['PATH'])

    def test_child_failure_is_returned_to_the_calling_command(self):
        with patch.object(workflow,'find_python',return_value=Path(sys.executable)),patch.object(workflow.subprocess,'run') as child:
            child.return_value.returncode=7
            self.assertEqual(workflow.main(['doctor']),7)
            self.assertNotIn('shell',child.call_args.kwargs)
            self.assertEqual(child.call_args.kwargs['cwd'],ROOT)


if __name__=='__main__':unittest.main()
