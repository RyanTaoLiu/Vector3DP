"""Build and publish a verified Windows course installer in GitHub Actions.

Run build on Windows and publish from the retained build artifact. The publish
step never replaces release assets and can resume an interrupted draft upload.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
NAMES = ('MultiAxisPrinting-Setup-Windows.exe', 'MultiAxisPrinting-Setup-macOS.zip', 'MultiAxisPrinting-Setup-Linux.sh', 'MultiAxisPrinting-Mac-UI-Fix-20261201.zip', 'application.zip', 'release.json',
         'BUILD_REPORT.json', 'VERIFICATION.json', 'READ_ME_FIRST.txt',
         'SOURCE_ATTRIBUTION.txt', 'DOWNLOAD_SECURITY.txt', 'SHA256SUMS.txt')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def source_commit():
    return subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def build(output):
    output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(ROOT / 'installation'), str(ROOT)]
    spec = importlib.util.spec_from_file_location('windows_release_builder', ROOT / 'installation/bootstrap/build_installers.py')
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    result = builder.build(ROOT, output, windows=True, run_exe_self_test=True, mac=True, linux=True)
    from updates.build_mac_ui_fix import build as build_mac_update
    build_mac_update(ROOT,output,source_commit())
    assert result['source']['source_commit'] == source_commit()
    assert result['validation']['windows_embedded_payload'] == 'passed'
    self_test = read(output / 'windows-self-test.json')
    assert self_test['status'] == 'passed'
    assert digest(ROOT/'MultiAxisPrinting-dev/src/utils/fieldDialogPresentation.py') == '42022263031f47d75da03705fae4df4dc1066e19cbdb2d63b9042b4da8284104'
    assert 'timeout=600' in (ROOT/'check_environment.py').read_text(encoding='utf8')
    catalogue = read(ROOT / 'course_reporting/web/supplied-files/manifest.json')
    checked = []
    for row in catalogue['items']:
        path = ROOT / 'course_reporting/web' / row['file']
        assert path.is_file() and path.stat().st_size == row['bytes']
        assert digest(path) == row['sha256'], row['file']
        if path.suffix == '.zip' or path.name.endswith('.3mf'):
            with zipfile.ZipFile(path) as archive:
                assert archive.testzip() is None, row['file']
        checked.append({'file': row['file'], 'sha256': row['sha256']})
    assert len(checked) == len(catalogue['items']) and len(checked) >= 21
    lessons = json.loads((ROOT / 'course_reporting/web/lessons.js').read_text(encoding='utf8').split('=', 1)[1].strip().removesuffix(';'))
    fertility = next(row for row in lessons['lessons'] if row['id'] == 'fertility')
    assert next(row for row in fertility['steps'] if row['title'] == 'Apply Support-friendly')['settings']['up_axis'] == 'z'
    assert digest(ROOT / 'course_reporting/web/lesson-assets/dml-official-logo.png') == '0d4d271799984889596d53c377ed5c6170b0748a98585f180109cda91dd22265'
    record = {
        'status': 'passed', 'source_commit': source_commit(),
        'source_manifest_sha256': digest(ROOT / 'SOURCE_MANIFEST.json'),
        'source_archive_sha256': digest(output / 'application.zip'),
        'windows_installer_self_test': self_test,
        'course_downloads_verified': checked,
        'build_checks': result['validation'],
        'workflow_run': 'https://github.com/' + os.environ['GITHUB_REPOSITORY'] + '/actions/runs/' + os.environ['GITHUB_RUN_ID'],
        'limits': {'fresh_windows_install': 'not_run', 'course_computations': 'not_run',
                   'physical_print': 'not_run', 'native_macos_linux_execution': 'not_run'},
    }
    (output / 'VERIFICATION.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf8')
    (output / 'READ_ME_FIRST.txt').write_text('''WINDOWS COURSE INSTALLER

1. Download MultiAxisPrinting-Setup-Windows.exe from this release.
2. Open it, choose a writable installation base, then Install / Check.
3. After Setup passed, choose Launch interface.
4. In the interface choose Help > Course Instructions.
5. Begin with Interface and the half-A planar exercise, then the Fertility Z-up examples.

No separate Python or Conda installation is required. Setup provides its own
environment and selects usable NVIDIA CUDA or CPU. All supplied course
downloads are included; the classified all-files ZIP is an additional link.
Keep your own working projects separately from the supplied examples.

On managed Windows devices, an organization policy may require IT approval for
the installer. Ask IT to review the specific release and SHA256SUMS.txt; keep
Defender and organization protections enabled.

VERIFICATION.json records the source commit, embedded-payload/native-helper
checks, installer no-download/no-install self-test and course-file hashes.
A fresh installation and actual course computations remain the user's test.
This release also includes macOS and Linux installers built from the same source snapshot. Native Mac/Linux installation remains unverified.
''', encoding='utf8')
    files = [name for name in NAMES if name != 'SHA256SUMS.txt']
    (output / 'SHA256SUMS.txt').write_text(''.join(digest(output / name) + '  ' + name + '\n' for name in files), encoding='utf8')
    print(json.dumps({'status': 'build_passed', 'source_commit': source_commit(), 'course_files': len(checked)}, indent=2))


def publish(output, tag):
    repo = os.environ['GITHUB_REPOSITORY']
    assert repo == 'RyanTaoLiu/Vector3DP', 'Publish only to the primary Vector3DP repository'
    token = os.environ['GITHUB_TOKEN']
    expected_commit = source_commit()
    verification = read(output / 'VERIFICATION.json')
    assert verification['status'] == 'passed' and verification['source_commit'] == expected_commit
    assert len(verification['course_downloads_verified']) >= 21
    assert verification['windows_installer_self_test']['status'] == 'passed'
    checksums = {}
    for line in (output / 'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        value, name = line.split('  ', 1)
        assert name in NAMES and re.fullmatch('[0-9a-f]{64}', value)
        assert digest(output / name) == value, name
        checksums[name] = value
    assert set(checksums) == set(NAMES) - {'SHA256SUMS.txt'}

    def api(path, method='GET', value=None):
        headers = {'Accept': 'application/vnd.github+json', 'Authorization': 'Bearer ' + token,
                   'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'MultiAxisPrinting-Windows-release'}
        data = None if value is None else json.dumps(value).encode('utf8')
        if data is not None:
            headers['Content-Type'] = 'application/json'
        request = urllib.request.Request('https://api.github.com/repos/' + repo + path, data=data, headers=headers, method=method)
        with urllib.request.urlopen(request, timeout=90) as response:
            return json.load(response)

    marker = '<!-- windows-course-source:' + expected_commit + ' -->'
    notes = '''Windows, macOS and Linux installers with current course instructions, UI fixes,
Z-up Fertility examples, screenshots and all current supplied course downloads.

Windows: download **MultiAxisPrinting-Setup-Windows.exe**, choose **Install / Check**, then
**Launch interface**. Open **Help > Course Instructions** to start the course.
Setup provides its own Python environment with automatic CUDA/CPU selection.

macOS: extract **MultiAxisPrinting-Setup-macOS.zip** and open **Install MultiAxisPrinting.app**.
Linux: run **bash MultiAxisPrinting-Setup-Linux.sh**.

Includes current interface fixes and course inputs. Refresh course notes separately:
https://github.com/RyanTaoLiu/Vector3DP/blob/main/COURSE_NOTES.md

See **SHA256SUMS.txt** and **VERIFICATION.json** for the exact source and checks.
The Windows CI build passed source/native-helper integrity checks, the compiled
installer's no-download/no-install self-test, and course-file checksum/ZIP checks.
A fresh installation, course computations and physical printing are not claimed.

Managed Windows devices may require IT approval for this download. Keep Defender
and organizational protections enabled. Existing releases remain available.
macOS and Linux installers use the same source snapshot; native installation was not run.

'''+marker
    try:
        release = api('/releases/tags/' + tag)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        release = api('/releases', 'POST', {'tag_name': tag, 'target_commitish': expected_commit,
            'name': 'Cross-platform course installers — ' + tag.removeprefix('interface-course-'),
            'body': notes, 'draft': True, 'prerelease': True, 'make_latest': 'false'})
    assert marker in (release.get('body') or ''), 'Existing release does not belong to this source build'
    existing = {row['name']: row for row in release['assets']}
    for name in NAMES:
        path = output / name
        expected = digest(path)
        if name in existing:
            asset = existing[name]
            assert asset.get('digest') == 'sha256:' + expected and asset['size'] == path.stat().st_size, 'Refuse to overwrite existing asset: ' + name
        else:
            assert release['draft'], 'Cannot append assets to an already published release'
            headers = {'Accept': 'application/vnd.github+json', 'Authorization': 'Bearer ' + token,
                       'Content-Type': 'application/octet-stream', 'Content-Length': str(path.stat().st_size),
                       'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'MultiAxisPrinting-Windows-release'}
            url = 'https://uploads.github.com/repos/' + repo + '/releases/' + str(release['id']) + '/assets?' + urllib.parse.urlencode({'name': name})
            print('Uploading ' + name, flush=True)
            with path.open('rb') as stream:
                request = urllib.request.Request(url, data=stream, headers=headers, method='POST')
                with urllib.request.urlopen(request, timeout=600) as response:
                    asset = json.load(response)
            assert asset.get('digest') == 'sha256:' + expected and asset['size'] == path.stat().st_size, name
    release = api('/releases/' + str(release['id']))
    assert {row['name'] for row in release['assets']} == set(NAMES)
    if release['draft']:
        release = api('/releases/' + str(release['id']), 'PATCH', {'draft': False, 'prerelease': True, 'make_latest': 'false'})
    receipt = {'status': 'published', 'tag': tag, 'source_commit': expected_commit,
               'url': release['html_url'], 'assets': [{'name': a['name'], 'sha256': a['digest'], 'bytes': a['size'], 'url': a['browser_download_url']} for a in release['assets']]}
    (output / 'PUBLICATION.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf8')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('build', 'publish'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tag', required=True)
    args = parser.parse_args()
    assert re.fullmatch(r'interface-(?:windows-course|course)-[a-zA-Z0-9._-]+', args.tag)
    sys.dont_write_bytecode = True
    if args.mode == 'build':
        build(args.output)
    else:
        publish(args.output, args.tag)
