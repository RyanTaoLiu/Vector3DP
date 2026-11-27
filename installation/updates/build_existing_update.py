"""Build one offline Mac update command for known previous package snapshots."""
from pathlib import Path
import argparse
import base64
import hashlib
import io
import json
import subprocess
import tempfile
import zipfile


def sha(data): return hashlib.sha256(data).hexdigest()


def protected(name):
    return name.startswith(('MultiAxisPrinting-dev/resources/settings/', '.runtime/', '.git/')) or '/native_build/' in name or '/__pycache__/' in name


def source_archive(root, commit):
    # Binary output must not pass through a text-mode shell redirection.
    result = subprocess.run(['git', '-C', str(root), 'archive', '--format=zip', commit], capture_output=True, check=True)
    return zipfile.ZipFile(io.BytesIO(result.stdout))


def build(root, output, baselines, accepted_commits=()):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    with source_archive(root, commit) as archive:
        rows = json.loads(archive.read('SOURCE_MANIFEST.json'))
        target = {r['path']: archive.read(r['path']) for r in rows if not protected(r['path'])}
        for row in rows:
            if row['path'] in target and sha(target[row['path']]) != row['sha256']:
                raise ValueError('Committed source manifest mismatch: '+row['path'])
    accepted = {name: {sha(data)} for name, data in target.items()}
    for base in baselines:
        for name in target:
            path = Path(base)/name
            if path.is_file(): accepted[name].add(sha(path.read_bytes()))
        obsolete = [p.relative_to(base).as_posix() for p in (Path(base)/'MultiAxisPrinting-dev/src/algorithms').rglob('*.py') if p.relative_to(base).as_posix() not in target]
        if obsolete:
            raise ValueError('An older package has obsolete algorithm modules needing explicit migration: '+', '.join(obsolete))
    for revision in accepted_commits:
        with source_archive(root, revision) as archive:
            members = set(archive.namelist())
            for name in target:
                if name in members: accepted[name].add(sha(archive.read(name)))
    file_rows, contents = [], {}
    for name, data in target.items():
        previous = [Path(base)/name for base in baselines]
        if all(path.is_file() and path.read_bytes() == data for path in previous): continue
        file_rows.append(dict(path=name, sha256=sha(data), accepted_previous_sha256=sorted(accepted[name]), executable=name.endswith(('.sh', '.command'))))
        contents[name] = data
    dependencies = {name: sha(data) for name, data in target.items() if name in ('installation/profiles.json','installation/locks_manifest.json') or name.startswith('installation/locks/')}
    manifest = dict(format='multiaxis-existing-install-update', version=1, target_commit=commit,
                    baseline_packages=[Path(p).name for p in baselines], files=file_rows,
                    dependency_hashes=dependencies, target_manifest=rows)
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr('update.json', json.dumps(manifest, indent=2))
        for name, data in contents.items(): archive.writestr('files/'+name, data)
    payload = packed.getvalue()
    helper = (root/'installation/updates/apply_existing_update.py').read_text(encoding='utf-8')
    old = "if __name__ == '__main__': raise SystemExit(main())"
    assert helper.count(old) == 1
    helper = 'import sys\nupdate_args = ["--package", sys.argv[1], "--command-file", sys.argv[2], *sys.argv[3:]]\n' + helper.replace(old, "if __name__ == '__main__': raise SystemExit(main(update_args))")
    header = '''#!/bin/bash
set -u
# PAYLOAD_SHA256=@PAYLOAD_SHA@
root="$(cd -- "$(dirname -- "$0")" && pwd)" || exit 1
if [[ ! -f "$root/launch.py" ]]; then
  echo 'Put this update file in the existing application folder, beside launch.py.'
  if [[ -t 0 ]]; then read -r -p 'Press Return to close. ' unused; fi
  exit 1
fi
if [[ -t 0 && "$#" == 0 ]]; then
  printf 'Close MultiAxisPrinting before updating. Projects, settings and the installed environment will be preserved.\n'
  read -r -p 'Press Return to update this folder, or Ctrl+C to cancel. ' unused
fi
found=0
status=1
for candidate in "${MAP_UPDATE_PYTHON:-}" "$root"/.runtime/*/bin/python python3 python; do
  [[ -n "$candidate" ]] || continue
  if "$candidate" -I -B -c 'import sys;sys.exit(sys.version_info < (3,10))' >/dev/null 2>&1; then
    found=1
    "$candidate" -I -B - "$root" "$0" "$@" <<'PY_MULTIAXIS_UPDATE'
@HELPER@
PY_MULTIAXIS_UPDATE
    status=$?
    break
  fi
done
if [[ "$found" == 0 ]]; then echo 'Python 3.10+ was not found. Use the environment that normally launches the interface, or set MAP_UPDATE_PYTHON to its Python path.'; fi
if [[ -t 0 ]]; then read -r -p 'Press Return to close. ' unused; fi
exit "$status"
'''.replace('@PAYLOAD_SHA@', sha(payload)).replace('@HELPER@', helper)
    command = output/'UPDATE_EXISTING_INSTALLATION.command'
    command.write_bytes(header.encode('utf-8') + b'\n__MULTIAXIS_UPDATE_PAYLOAD__\n' + base64.encodebytes(payload))
    command.chmod(0o755)
    instructions = '''# Update the Mac tester's existing installation

1. Close MultiAxisPrinting.
2. Extract this ZIP and copy UPDATE_EXISTING_INSTALLATION.command into the existing application folder, beside launch.py. Do not create a new installation folder.
3. Double-click UPDATE_EXISTING_INSTALLATION.command, then press Return to confirm.
4. Wait for "Update verified", then restart using the same launcher as before.
5. Open Help > Course Instructions for the local guide, or use File > Export Course Result for reporting.

If Apple says it could not verify the downloaded command file: click Done, then
System Settings > Privacy & Security > Open Anyway for this trusted download.
Alternatively, open Terminal, type bash followed by a space, drag the command
file in and press Return. Keep the updater beside launch.py in the existing app.
Apple instructions: https://support.apple.com/en-gb/102445
Keep Gatekeeper and antivirus enabled. Report an actual malware detection;
do not assume every security warning is a false positive.

No Python/dependency download, Miniforge/MSVC installation or runtime reinstall is performed. Saved projects, settings and compiled native libraries are preserved. Backups are stored under .map_patch_backups/course-<revision>/.

Terminal alternatives, run from that application folder:

  bash UPDATE_EXISTING_INSTALLATION.command
  bash UPDATE_EXISTING_INSTALLATION.command --check
  bash UPDATE_EXISTING_INSTALLATION.command --rollback latest

The updater refuses unrecognized local source edits and incompatible dependency profiles before changing application files. It applies to the known 16 November Intel Mac and 17 November Apple Silicon test packages, including recognized later interface patches.

This update has automated fixture/rollback checks. Native Mac launch/rendering must still be confirmed by the tester. The new download-installer prototype is kept local; this update reuses the tester's existing environment.
'''
    (output/'READ_ME_FIRST.txt').write_text(instructions, encoding='utf-8')
    bundle = output/'MultiAxisPrinting-Mac-Existing-Install-Update-20261118.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for path in (command, output/'READ_ME_FIRST.txt'):
            info = zipfile.ZipInfo(path.name, (2026,11,18,0,0,0)); info.create_system = 3
            info.external_attr = (0o100755 if path == command else 0o100644) << 16; info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    with zipfile.ZipFile(bundle) as archive: assert archive.testzip() is None
    report = dict(target_commit=commit, updated_or_added_files=len(file_rows), dependency_profile_changes=False,
                  command=str(command), archive=str(bundle), sha256=sha(bundle.read_bytes()),
                  bytes=bundle.stat().st_size, native_macos_launch='not_run')
    (output/'BUILD_REPORT.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, action='append', required=True)
    parser.add_argument('--accept-commit', action='append', default=[])
    args = parser.parse_args()
    print(json.dumps(build(args.root, args.output, args.baseline, args.accept_commit), indent=2))
