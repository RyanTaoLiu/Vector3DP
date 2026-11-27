"""Load bundled pure-Python path policies independently of the launch folder."""
from functools import lru_cache
import importlib.util
from utils.runtimePython import product_root


@lru_cache(maxsize=2)
def _runtime(name):
    if name not in ('toolpath_order', 'height_warning_policy'):
        raise ValueError('Unknown projected runtime policy: ' + name)
    path = product_root() / 'external_projected_pipeline' / 'runtime' / (name + '.py')
    spec = importlib.util.spec_from_file_location('_multiaxis_projected_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ordered_layers(metadata):
    return _runtime('toolpath_order').ordered_layers(metadata)


def height_outlier_counts(validation):
    return _runtime('height_warning_policy').height_outlier_counts(validation)


def check_height_outliers(metadata, *, start_main=None, end_main=None, warn=True):
    return _runtime('height_warning_policy').check_height_outliers(
        metadata, start_main=start_main, end_main=end_main, warn=warn)


def check_draft_paths(folder=None, metadata=None):
    return _runtime('height_warning_policy').check_draft_paths(folder,metadata)


def check_height_issues(metadata, *, start_main=None, end_main=None, warn=True):
    return _runtime('height_warning_policy').check_height_issues(
        metadata,start_main=start_main,end_main=end_main,warn=warn)


def nominal_height(metadata, default=.2):
    return _runtime('height_warning_policy').nominal_height(metadata,default)


def usable_heights(values,fallback,*,label='path'):
    return _runtime('height_warning_policy').usable_heights(values,fallback,label=label)

