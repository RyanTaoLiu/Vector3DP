"""GUI subprocess bridge to the joint-field beta provided by MAP.

Backend: https://github.com/neelotpal-d/MAP
"""
import os
from pathlib import Path
import sys

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from native_runtime import restart_if_needed


def main():
    restarted = restart_if_needed(Path(__file__))
    if restarted is not None:
        return restarted
    if os.name == 'nt':
        prefix = Path(sys.prefix)
        directories = [p for p in (prefix, prefix/'Library/bin', prefix/'Scripts') if p.is_dir()]
        os.environ['PATH'] = os.pathsep.join(map(str, directories))+os.pathsep+os.environ.get('PATH', '')
        handles = [os.add_dll_directory(str(p)) for p in directories]
    from MultiAxisFieldGenerator.joint_cli import main as run
    return run()


if __name__ == '__main__':
    raise SystemExit(main())
