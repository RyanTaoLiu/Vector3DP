"""Locate optional development fixtures without assuming a checkout depth."""
from pathlib import Path
from unittest import SkipTest


def legacy_workspace(script):
    for root in Path(__file__).resolve().parents:
        if (root/'model_screening'/script).is_file():
            return root
    raise SkipTest('Development-only fixture is not included in this package: model_screening/'+script)
