import sys
import os

# DO NOT CHANGE THIS FILE
# This file is used to store the global variables for the project
# It is used to store the base directory, resources directory, and icons directory

GLOBAL_SETTINGS_DIR = os.path.dirname(os.path.abspath(__file__))

# It is used to store the path to the src directory(include entry point main.py)
SRC_BASE_DIR = os.path.join(GLOBAL_SETTINGS_DIR, '..')

# It is used to store the path to the project
BASE_DIR = os.path.join(SRC_BASE_DIR, '..')
VERSION_FILE_PATH = os.path.join(BASE_DIR, 'VERSION')

RESOURCES_DIR = os.path.join(BASE_DIR, 'resources')
# It is used to store the ICONS directory
ICONS_DIR = os.path.join(BASE_DIR, 'resources', 'icons')
# It is used to store the LOGOS directory
LOGOS_DIR = os.path.join(BASE_DIR, 'resources', 'logos')
APP_ICON_PATH = os.path.join(LOGOS_DIR, 'dml-vector-3dp-app-icon.svg')
# It is used to store the QSS directory
QSS_DIR = os.path.join(BASE_DIR, 'resources', 'qss')
QSS_LIST = ['Ubuntu.qss', 'ExtendTools.qss']

DATA_DIR = os.path.join(BASE_DIR, 'data')
PROJECT_DIR = os.path.join(DATA_DIR, 'project')
DEFAULT_MESH_DIR = os.path.join(DATA_DIR, 'mesh')

ALGORITHMS_DIR = os.path.join(SRC_BASE_DIR, 'algorithms')

QSETTINGS_FILE_NAME = 'settings.ini'
QSETTINGS_FILE_PATH = os.path.join(RESOURCES_DIR, 'settings', QSETTINGS_FILE_NAME)

##
import pyvista as pv
pv.global_theme.allow_empty_mesh = True
