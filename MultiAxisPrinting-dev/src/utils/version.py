from __future__ import annotations

import os
import platform
import sys

import pyvista as pv
from PyQt5.QtCore import PYQT_VERSION_STR, QT_VERSION_STR

from utils.globalVars import BASE_DIR, QSETTINGS_FILE_PATH, VERSION_FILE_PATH


DEFAULT_APP_NAME = "Vector3DP"
DEFAULT_VERSION = "1.0.2"
APP_DESCRIPTION = (
    "Desktop workbench for multi-axis mesh visualization, slicing, "
    "support generation, and related printing algorithms."
)


def read_project_version(version_file_path: str = VERSION_FILE_PATH, fallback: str = DEFAULT_VERSION) -> str:
    try:
        with open(version_file_path, "r", encoding="utf-8") as version_file:
            version = version_file.read().strip()
    except OSError:
        return fallback

    return version or fallback


def build_application_title(app_name: str = DEFAULT_APP_NAME, version: str | None = None) -> str:
    resolved_version = version or read_project_version()
    title = f"{app_name} v{resolved_version}"
    label = os.environ.get('MULTIAXIS_LAUNCH_LABEL', '').strip()
    return f"{title} [{label}]" if label else title


def build_about_text(app_name: str = DEFAULT_APP_NAME, version: str | None = None) -> str:
    resolved_version = version or read_project_version()
    return f"{app_name}\nVersion: {resolved_version}\n\n{APP_DESCRIPTION}"


def collect_runtime_metadata(app_name: str = DEFAULT_APP_NAME, version: str | None = None) -> list[tuple[str, str]]:
    resolved_version = version or read_project_version()
    python_version = sys.version.split()[0]
    normalized_version_file_path = os.path.abspath(VERSION_FILE_PATH)
    normalized_base_dir = os.path.abspath(BASE_DIR)
    normalized_settings_path = os.path.abspath(QSETTINGS_FILE_PATH)
    details = [
        ("Project", app_name),
        ("Version", resolved_version),
        ("Version Source", normalized_version_file_path),
        ("Python", python_version),
        ("Python Executable", sys.executable),
        ("Platform", platform.platform()),
        ("PyQt", PYQT_VERSION_STR),
        ("Qt", QT_VERSION_STR),
        ("PyVista", pv.__version__),
        ("Project Root", normalized_base_dir),
        ("Settings File", normalized_settings_path),
    ]
    if os.environ.get('MULTIAXIS_LAUNCH_ROOT'):
        details.append(('Active Launch Folder', os.environ['MULTIAXIS_LAUNCH_ROOT']))
    return details


def build_about_details_text(app_name: str = DEFAULT_APP_NAME, version: str | None = None) -> str:
    return "\n".join(
        f"{label}: {value}" for label, value in collect_runtime_metadata(app_name=app_name, version=version)
    )


def build_about_dialog_payload(app_name: str = DEFAULT_APP_NAME, version: str | None = None) -> dict[str, str]:
    resolved_version = version or read_project_version()
    return {
        "window_title": f"About {app_name}",
        "text": build_application_title(app_name=app_name, version=resolved_version),
        "informative_text": APP_DESCRIPTION,
        "detailed_text": build_about_details_text(app_name=app_name, version=resolved_version),
    }
