from __future__ import annotations

import pathlib
import os
import re
import sys
import unittest
from unittest.mock import patch


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from utils.version import (
    DEFAULT_APP_NAME,
    build_about_dialog_payload,
    build_about_text,
    build_application_title,
    read_project_version,
)


class ProjectMetadataTests(unittest.TestCase):
    def test_local_launcher_identity_appears_in_title_and_about_details(self):
        with patch.dict(os.environ, {'MULTIAXIS_LAUNCH_LABEL':'Current local - abc1234',
                                     'MULTIAXIS_LAUNCH_ROOT':'C:/example/current'}):
            self.assertEqual(build_application_title(version='0.1.0'),
                             f'{DEFAULT_APP_NAME} v0.1.0 [Current local - abc1234]')
            self.assertIn('Active Launch Folder: C:/example/current',
                          build_about_dialog_payload(version='0.1.0')['detailed_text'])

    def test_root_version_file_exists_and_uses_semver(self):
        version_path = REPO_ROOT / "VERSION"

        self.assertTrue(version_path.is_file(), "Expected a VERSION file at the repository root.")

        version = version_path.read_text(encoding="utf-8").strip()

        self.assertRegex(version, r"^\d+\.\d+\.\d+$")
        self.assertEqual(version, "0.1.0")

    def test_version_helper_reads_root_version_file(self):
        self.assertEqual(read_project_version(), "0.1.0")

    def test_version_helper_builds_title_and_about_text_from_version(self):
        version = read_project_version()

        self.assertEqual(build_application_title(version=version), f"{DEFAULT_APP_NAME} v0.1.0")
        self.assertEqual(build_application_title(app_name="Custom Workbench", version="2.3.4"), "Custom Workbench v2.3.4")
        self.assertIn("Version: 0.1.0", build_about_text(version=version))

    def test_about_dialog_payload_includes_expandable_runtime_metadata(self):
        payload = build_about_dialog_payload(version="0.1.0")

        self.assertEqual(payload["window_title"], f"About {DEFAULT_APP_NAME}")
        self.assertEqual(payload["text"], f"{DEFAULT_APP_NAME} v0.1.0")
        self.assertIn("Desktop workbench", payload["informative_text"])

        detailed_text = payload["detailed_text"]
        self.assertIn(f"Project: {DEFAULT_APP_NAME}", detailed_text)
        self.assertIn("Version: 0.1.0", detailed_text)
        self.assertIn("Version Source:", detailed_text)
        self.assertIn("Python:", detailed_text)
        self.assertIn("PyQt:", detailed_text)
        self.assertIn("Qt:", detailed_text)
        self.assertIn("PyVista:", detailed_text)
        self.assertIn("Project Root:", detailed_text)
        self.assertIn("Settings File:", detailed_text)
        self.assertIn(str(REPO_ROOT / "VERSION"), detailed_text)


if __name__ == "__main__":
    unittest.main()
