"""Read-only import audit of the application and bundled pipeline sources."""
import ast
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    base = Path(__file__).resolve().parents[2]
    roots = [base / 'MultiAxisPrinting-dev' / 'src',
             base / 'external_projected_pipeline', base / 'CurvedSupportGenerator']
    files = [p for root in roots for p in root.rglob('*.py')
             if not any(s in p.parts for s in ('__pycache__', '.venv'))]
    local = {p.stem for p in files} | {p.parent.name for p in files}
    imports = {}
    errors = []
    for path in files:
        try:
            tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        except (SyntaxError, UnicodeError) as exc:
            errors.append(f'{path}: {exc}')
            continue
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [v.name for v in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name) and fn.id == 'require':
                    names = [v.value.value.split(':')[0] for v in node.keywords
                             if isinstance(v.value, ast.Constant) and isinstance(v.value.value, str)]
                elif isinstance(fn, ast.Attribute) and fn.attr == 'import_module' and node.args:
                    if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        names = [node.args[0].value]
            for name in names:
                root = name.split('.')[0]
                if root and root not in sys.stdlib_module_names and root not in local:
                    imports.setdefault(root, []).append(f'{path.relative_to(base)}:{node.lineno}')
    env = os.environ.copy()
    prefix = Path(sys.prefix)
    env['PATH'] = os.pathsep.join(map(str, (prefix, prefix / 'Library/bin', prefix / 'Scripts'))) + os.pathsep + env.get('PATH', '')
    env['QT_QPA_PLATFORM'] = 'offscreen'
    distributions = metadata.packages_distributions()

    def probe(module):
        code = 'import importlib; importlib.import_module(' + repr(module) + '); print("AUDIT_IMPORT_OK")'
        try:
            proc = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True,
                                  text=True, errors='replace', env=env, timeout=60)
            status = 'ok' if proc.returncode == 0 else 'failed'
            detail = (proc.stdout + proc.stderr).replace('AUDIT_IMPORT_OK', '').strip()
        except subprocess.TimeoutExpired:
            status, detail = 'timeout', 'Import exceeded 60 seconds'
        versions = {dist: metadata.version(dist) for dist in distributions.get(module, [])}
        return module, {'status': status, 'distributions': versions,
                        'detail': detail[-5000:], 'references': imports[module]}

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(pool.map(probe, sorted(imports)))
    check = subprocess.run([sys.executable, '-m', 'pip', 'check'], env=env,
                           capture_output=True, text=True, errors='replace')
    declared = {}
    for dist in ('numpy', 'scipy', 'shapely', 'libigl', 'pymeshlab', 'pyvista',
                 'potpourri3d', 'torch', 'open3d', 'einops', 'msvc-runtime',
                 'setuptools', 'pyinstaller'):
        try:
            declared[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            declared[dist] = None
    result = {'python': sys.executable, 'version': sys.version, 'files_scanned': len(files),
              'parse_errors': errors, 'imports': results, 'declared_versions': declared,
              'pip_check': check.stdout + check.stderr}
    dest = base / 'MultiAxisPrinting-dev/data/projected_jobs/environment_audit.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'report': str(dest), 'files_scanned': len(files), 'parse_errors': errors,
                      'declared_versions': declared,
                      'imports': {k: {a: b for a, b in v.items() if a != 'references'} for k, v in results.items()},
                      'pip_check': result['pip_check']}, indent=2))


if __name__ == '__main__':
    main()
