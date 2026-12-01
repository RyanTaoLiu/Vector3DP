"""Packaging must reject missing or altered declared course models."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import unittest
import zipfile

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('course_installer_builder',ROOT/'installation/bootstrap/build_installers.py')
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)

class CoursePayloadModelsTests(unittest.TestCase):
    def archive(self, payload=None):
        data=io.BytesIO()
        with zipfile.ZipFile(data,'w') as archive:
            expected=b'model bytes'
            archive.writestr('MODEL_MANIFEST.json',json.dumps([dict(file='example.vtp',bytes=len(expected),sha256=hashlib.sha256(expected).hexdigest())]))
            if payload is not None:archive.writestr('MultiAxisPrinting-dev/data/mesh/example.vtp',payload)
        data.seek(0);return zipfile.ZipFile(data)
    def test_missing_declared_model_stops_packaging(self):
        with self.archive() as archive:
            with self.assertRaisesRegex(ValueError,'missing from payload'):builder.validate_supplied_models(archive)
    def test_changed_declared_model_stops_packaging(self):
        with self.archive(b'changed model bytes') as archive:
            with self.assertRaisesRegex(ValueError,'differs from manifest'):builder.validate_supplied_models(archive)
    def test_matching_declared_model_is_accepted(self):
        with self.archive(b'model bytes') as archive:builder.validate_supplied_models(archive)
