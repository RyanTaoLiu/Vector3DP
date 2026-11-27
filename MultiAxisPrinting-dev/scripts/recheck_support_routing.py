"""Rerun saved model/field routing settings into a new skeleton directory."""
import argparse
import json
import sys
from pathlib import Path
from vtkmodules.vtkCommonCore import vtkSMPTools

# Match the saved diagnostic runner; repeated small geometry queries otherwise
# incur substantial thread-pool overhead on this workload.
vtkSMPTools.SetBackend('Sequential')

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP.parent / 'CurvedSupportGenerator/runtime'))
from SupportGenerationCurved.model_skeleton import main as plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Saved skeleton folder containing summary.json.')
    parser.add_argument('--output', required=True, type=Path, help='New skeleton folder; existing output is never overwritten.')
    parser.add_argument('--recover-only', action='store_true', help='Recover the saved graph without growing a new tree.')
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f'Choose a new output folder: {output}')
    if output == source or source in output.parents or output in source.parents:
        raise ValueError('Verification output must be separate from the source skeleton.')
    saved = json.loads((source / 'summary.json').read_text())
    forward = []
    for key, value in saved['arguments'].items():
        if value is None or key == 'reroute_source':
            continue
        if isinstance(value, bool):
            if key == 'prefer_platform':
                forward.append('--prefer-platform' if value else '--no-prefer-platform')
                continue
            if value:
                forward.append('--' + key.replace('_', '-'))
        else:
            forward.extend(('--' + key.replace('_', '-'), str(value)))
    if args.recover_only:
        forward.extend(('--reroute-source',str(source)))
    plan({'input': saved['input'], 'settings': {}}, output, forward)


if __name__ == '__main__':
    main()
