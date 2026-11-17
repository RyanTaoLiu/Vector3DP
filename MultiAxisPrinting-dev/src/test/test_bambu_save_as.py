from pathlib import Path
import sys
import tempfile
import unittest
import hashlib
import zipfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algorithms.toolpathExport.bambuA1 import BambuA1Export
from utils.pyqtGraph.pydanticParameterWidget import PathHandler
from utils.bambuExport import store_export_path, read_export_path, validate_a1_archive, bare_bounds
import pyvista as pv


class BambuSaveAsTests(unittest.TestCase):
    def test_bare_bounds_preserve_coordinates_and_honor_cancellation(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'0_0_0.gcode';path.write_text('; role: base_layer\nG1 X1.25 Y2 Z0.2 E0.1\nG0 X-3 Y4.5 Z9\n')
            self.assertEqual(bare_bounds(Path(folder)),([-3.,2.,.2],[1.25,4.5,9.]))
            with patch('utils.bambuExport.QThread') as thread:
                thread.currentThread.return_value.isInterruptionRequested.return_value=True
                with self.assertRaisesRegex(InterruptedError,'cancelled'):bare_bounds(Path(folder))

    def test_archive_validation_streams_gcode_and_rejects_wrong_checksum(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'test.3mf'
            code=b'G1 X10 Y20 Z0.2 E0.1\n'*100000
            def write(checksum):
                with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr('Metadata/plate_1.gcode',code)
                    archive.writestr('Metadata/plate_1.gcode.md5',checksum)
            write(hashlib.md5(code).hexdigest())
            original=zipfile.ZipFile.read
            def limited_read(archive,name,*args,**kwargs):
                self.assertNotEqual(name,'Metadata/plate_1.gcode')
                return original(archive,name,*args,**kwargs)
            with patch.object(zipfile.ZipFile,'read',limited_read):validate_a1_archive(path)
            write('0'*32)
            with self.assertRaisesRegex(ValueError,'checksum'):validate_a1_archive(path)

    def test_save_as_uses_qt_save_mode_and_has_no_folder_name_pair(self):
        fields = BambuA1Export.Parameters.model_fields
        self.assertNotIn('output_folder', fields)
        self.assertNotIn('job_name', fields)
        info = fields['output_file']
        options = PathHandler().build('output_file', info.default, info, None)
        self.assertEqual(options['type'], 'file')
        self.assertEqual(options['acceptMode'], 'AcceptSave')
        self.assertEqual(options['fileMode'], 'AnyFile')

    def test_filename_keeps_spaces_and_unicode(self):
        path = Path('destination') / 'My part café.gcode.3mf'
        self.assertEqual(BambuA1Export.Parameters(output_file=path).output_file, path)

    def test_missing_extension_is_added_without_changing_folder(self):
        for name, expected in [('part', 'part.gcode.3mf'), ('part.gcode', 'part.gcode.3mf'),
                               ('part.3mf', 'part.3mf'), ('part.gcode.3mf', 'part.gcode.3mf')]:
            with self.subTest(name=name):
                params = BambuA1Export.Parameters(output_file=Path('destination') / name)
                self.assertEqual(params.output_file, Path('destination') / expected)

    def test_directory_is_rejected_as_a_filename(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                BambuA1Export.Parameters(output_file=folder)

    def test_previous_saved_settings_are_migrated(self):
        params = BambuA1Export.Parameters(output_folder='previous_folder', job_name='previous_name')
        self.assertEqual(params.output_file, Path('previous_folder/previous_name.gcode.3mf'))

    def test_unicode_archive_path_round_trips_through_vtk_metadata(self):
        mesh = pv.MultiBlock()
        path = Path('destination') / 'My part café.gcode.3mf'
        store_export_path(mesh, 'bambu_a1_archive', path)
        self.assertEqual(read_export_path(mesh, 'bambu_a1_archive'), path)


if __name__ == '__main__':
    unittest.main()
