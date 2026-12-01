"""Build download installers from committed source; does not install dependencies."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import plistlib
import shutil
import subprocess
import sys
import zipfile
import struct
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prebuilt_native import assets_for,binary_matches


SOURCE_ATTRIBUTION = '''MultiAxisPrinting source attribution

MAP backend algorithms and integration:
https://github.com/neelotpal-d/MAP

Maintained interface and documentation:
https://github.com/RyanTaoLiu/Vector3DP/tree/main

Original GUI and FEA source baseline (historical attribution):
https://github.com/RyanTaoLiu/MultiAxisPrinting/tree/dev2

Download-based installers fetch an exact MAP backend release during setup, then
keep it locally. MAP_BACKEND_LOCK.json pins its archive and every source file.
Full source folders also remain usable with the included backends. Setup never
fetches changing code from a branch; normal application launch stays offline.
See AUTHORS.md, MAP_BUNDLE.json, SOURCE_SNAPSHOT.json, SOURCE_MANIFEST.json,
THIRD_PARTY_NOTICES.md and LICENSE_STATUS.md in the installed application.
This attribution does not reassign upstream or third-party ownership/licences.
'''


DOWNLOAD_NOTICE = 'Installer blocked? Security and permission help\n\nRead the OS-specific instructions before setup (available without installing):\nWindows: https://github.com/RyanTaoLiu/Vector3DP/blob/main/DOWNLOAD_SECURITY.md#windows\nmacOS: https://github.com/RyanTaoLiu/Vector3DP/blob/main/DOWNLOAD_SECURITY.md#macos\nLinux: https://github.com/RyanTaoLiu/Vector3DP/blob/main/DOWNLOAD_SECURITY.md#linux\n\nUse the project\'s published download and compare its SHA256 with SHA256SUMS.txt\nfrom the same release. Development downloads may be unsigned or lack reputation.\n\nWindows: for a trusted, verified SmartScreen unrecognized-app warning, More info\n> Run anyway may be offered. If policy blocks it, ask IT. Stop for a named threat\nor failed virus scan; report the exact message, file and checksum.\nMicrosoft: https://learn.microsoft.com/windows/apps/package-and-deploy/smartscreen-reputation\n\nmacOS: if the installer wrapper cannot open or says The file cannot be found,\ntry Bash first: open Terminal, type bash and a space, drag the supplied\nInstall MultiAxisPrinting.command into it and press Return. Keep the full ZIP\ncontents together; the command uses files inside the installer .app.\nFor an unidentified-developer warning, after trying to open the trusted app, use System Settings > Privacy &\nSecurity > Open Anyway for that named file when offered. Keep the extracted ZIP\ntogether. Stop for malware, damaged-app or checksum alerts; do not disable\nGatekeeper or remove quarantine attributes to force it open.\nApple: https://support.apple.com/en-gb/102445\n\nLinux: if double-click opens text or direct execution is denied, verify the file\nand run bash "/actual/path/MultiAxisPrinting-Setup-Linux.sh" in Terminal.\nUse the installed application-menu entry for later launches. Persistent policy\nblocks need administrator review, not sudo or blanket permission changes.\nGNU Bash: https://www.gnu.org/software/bash/manual/html_node/Invoking-Bash.html\n\nKeep system security and antivirus enabled; do not add broad folder exclusions.\n'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest(stream)


def _digest(stream):
    value = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024*1024), b''):
        value.update(chunk)
    return value.hexdigest()


def git(root, *arguments):
    return subprocess.check_output(['git', '-C', str(root), *arguments], text=True).strip()


def mac_template(text, release):
    downloads = release['downloads']
    replacements = {
        'RELEASE_ID': release['release_id'], 'SOURCE_SHA256': release['source_sha256'],
        'MINIFORGE_VERSION': downloads['miniforge_version'],
        'MAC_ARM_URL': downloads['platforms']['osx-arm64']['url'],
        'MAC_ARM_SHA': downloads['platforms']['osx-arm64']['sha256'],
        'MAC_INTEL_URL': downloads['platforms']['osx-64']['url'],
        'MAC_INTEL_SHA': downloads['platforms']['osx-64']['sha256'],
    }
    for name, value in replacements.items():
        text = text.replace('@'+name+'@', value)
    if any('@'+name+'@' in text for name in replacements):
        raise ValueError('Unrendered Mac setup template.')
    return text


def linux_template(text, release):
    downloads = release['downloads']
    spec = downloads['platforms']['linux-64']
    if not spec['url'].startswith('https://github.com/conda-forge/miniforge/releases/download/'):
        raise ValueError('Linux Miniforge must use an official pinned release.')
    values = dict(RELEASE_ID=release['release_id'],SOURCE_SHA256=release['source_sha256'],
                  MINIFORGE_VERSION=downloads['miniforge_version'],LINUX_URL=spec['url'],LINUX_SHA=spec['sha256'])
    import re
    if not all(re.fullmatch(r'[A-Za-z0-9._-]+',str(values[key])) for key in ('RELEASE_ID','MINIFORGE_VERSION')):
        raise ValueError('Invalid Linux installer release identifier.')
    if not all(re.fullmatch('[0-9a-f]{64}',values[key]) for key in ('SOURCE_SHA256','LINUX_SHA')):
        raise ValueError('Linux installer needs SHA256 pins.')
    if "'" in spec['url'] or '\n' in spec['url']:
        raise ValueError('Invalid Linux download URL.')
    for key,value in values.items():text=text.replace('@'+key+'@',value)
    text=text.replace('@PAYLOAD_LINE@',str(text.count('\n')+1))
    if re.search(r'@[A-Z_]+@',text):raise ValueError('Unrendered Linux setup template.')
    return text


def linux_installer(template, release, payload, destination):
    header = linux_template(template, release).encode('utf-8')
    if not header.endswith(b'__MULTIAXIS_PAYLOAD_BELOW__\n'):
        raise ValueError('Linux payload delimiter must end the shell header.')
    with Path(destination).open('xb') as target, Path(payload).open('rb') as source:
        target.write(header);shutil.copyfileobj(source,target)
    Path(destination).chmod(0o755)
    value = hashlib.sha256()
    with Path(destination).open('rb') as stream:
        if stream.read(len(header))!=header:raise ValueError('Linux installer header mismatch.')
        for part in iter(lambda:stream.read(1024*1024),b''):value.update(part)
    if value.hexdigest()!=release['source_sha256']:raise ValueError('Linux embedded payload mismatch.')
    return Path(destination)


def zip_member(archive, name, data, executable=False):
    info = zipfile.ZipInfo(name, date_time=(2026, 11, 18, 0, 0, 0))
    info.create_system = 3
    info.external_attr = (0o100755 if executable else 0o100644) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    archive.writestr(info, data)


def validate_supplied_models(archive):
    """A model inventory must describe actual bundled bytes, not just filenames."""
    if 'MODEL_MANIFEST.json' not in archive.namelist():
        return
    seen=set()
    for row in json.loads(archive.read('MODEL_MANIFEST.json')):
        name=row['file']
        if Path(name).name!=name or name in seen:
            raise ValueError('Invalid or duplicate supplied model: '+name)
        seen.add(name)
        member='MultiAxisPrinting-dev/data/mesh/'+name
        if member not in archive.namelist():
            raise ValueError('Supplied model is missing from payload: '+name)
        data=archive.read(member)
        if len(data)!=row['bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:
            raise ValueError('Supplied model differs from manifest: '+name)


def validate_payload(archive, strict=False, windows=False, linux=False):
    names={n for n in archive.namelist() if not n.endswith('/')}
    if len(names)!=len([n for n in archive.namelist() if not n.endswith('/')]):raise ValueError('Duplicate payload files.')
    for name in names:
        if '\\' in name or name.startswith('/') or ':' in name or '..' in Path(name).parts:
            raise ValueError('Unsafe payload member: '+name)
    rows=json.loads(archive.read('SOURCE_MANIFEST.json'))
    if len({r['path'] for r in rows})!=len(rows):raise ValueError('Duplicate source manifest files.')
    for row in rows:
        data=archive.read(row['path'])
        if hashlib.sha256(data).hexdigest()!=row['sha256'] or ('bytes' in row and len(data)!=row['bytes']):
            raise ValueError('Source manifest mismatch: '+row['path'])
    if strict and {r['path'] for r in rows}!=names-{'SOURCE_MANIFEST.json'}:
        raise ValueError('Explicit source archive must hash every payload file.')
    if linux and b'--native-mode' not in archive.read('setup.py'):
        raise ValueError('Linux bootstrap needs setup.py with --native-mode support. Build the matching release application.zip using --source-archive.')
    validate_supplied_models(archive)
    backend_files={}
    if 'MAP_BACKEND_LOCK.json' in names:
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
        from map_backend import validate_spec
        backend=validate_spec(json.loads(archive.read('MAP_BACKEND_LOCK.json')))
        backend_files={row['path']:row for row in backend['files']}
    for tag in ('win-64','linux-64','osx-64','osx-arm64'):
        base='installation/prebuilt/'+tag+'/'
        if base+'manifest.json' not in names:
            if windows and tag=='win-64':raise ValueError('Windows installer requires both verified prebuilt accelerators.')
            continue
        spec=json.loads(archive.read(base+'manifest.json'))
        expected=dict(assets_for(tag))
        if spec.get('schema')!='map.prebuilt-native.v1' or spec.get('platform')!=tag or {r['path'] for r in spec['files']}!=set(expected) or len(spec['files'])!=2:
            raise ValueError(tag+' requires both verified prebuilt accelerators.')
        for row in spec['files']:
            data=archive.read(base+row['path']);source_name='CurvedSupportGenerator/runtime/SupportGenerationCurved/'+expected[row['path']]
            if source_name in names:
                source_sha=hashlib.sha256(archive.read(source_name)).hexdigest()
            elif source_name in backend_files:
                source_sha=backend_files[source_name]['sha256']
            else:
                raise ValueError('Prebuilt accelerator has no bundled or locked C++ source: '+source_name)
            if hashlib.sha256(data).hexdigest()!=row['sha256'] or source_sha!=row['source_sha256'] or row['source']!=expected[row['path']]:
                raise ValueError('Prebuilt accelerator source/binary mismatch: '+row['path'])
            if not binary_matches(data,tag):raise ValueError(tag+' prebuilt asset has the wrong binary format/architecture.')


def finish_report(output, release, artifacts, windows, run_exe_self_test, mac, linux=False):
    artifact_rows=[]
    for path in artifacts:
        row=dict(path=str(path),bytes=path.stat().st_size)
        try:row['sha256']=digest(path)
        except PermissionError:
            if path.suffix.lower()!='.exe' or run_exe_self_test:raise
            row.update(sha256=None,verification_limit='Executable checksum unavailable; verify the artifact before distribution.')
        artifact_rows.append(row)
    result=dict(source=release,artifacts=artifact_rows,validation=dict(source_manifest='passed',
        windows_compile='passed' if windows else 'not_built',windows_prebuilt_payload='verified' if windows else 'not_built',
        windows_embedded_payload='passed' if windows and run_exe_self_test else 'not_run',
        mac_archive_integrity='passed' if mac else 'not_built',native_macos_install='not_run',fresh_windows_install='not_run',
        linux_embedded_payload='passed' if linux else 'not_built',fresh_linux_install='not_run'))
    (output/'BUILD_REPORT.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    (output/'SHA256SUMS.txt').write_text(''.join(r['sha256']+'  '+Path(r['path']).name+'\n' for r in artifact_rows if r['sha256']),encoding='utf8')
    return result


def build(root, output, csc=None, windows=True, run_exe_self_test=True, source_archive=None, mac=True, linux=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output/'DOWNLOAD_SECURITY.txt').write_text(DOWNLOAD_NOTICE, encoding='utf-8')
    (output/'SOURCE_ATTRIBUTION.txt').write_text(SOURCE_ATTRIBUTION, encoding='utf-8')
    if not windows and not mac and not linux:raise ValueError('Select at least one installer target.')
    commit = None if source_archive else git(root, 'rev-parse', 'HEAD')
    payload = output/'application.zip'
    if source_archive:
        if Path(source_archive).resolve()!=payload:shutil.copyfile(source_archive,payload)
    else:
        subprocess.run(['git', '-C', str(root), 'archive', '--format=zip', '--output='+str(payload), commit], check=True)
    with zipfile.ZipFile(payload) as archive:
        if archive.testzip() is not None:
            raise ValueError('Source archive integrity check failed.')
        validate_payload(archive,strict=bool(source_archive),windows=windows,linux=linux)
        downloads = json.loads(archive.read('installation/bootstrap/downloads.json'))
        template = archive.read('installation/bootstrap/install_macos.command.in').decode('utf-8')
        cs = archive.read('installation/bootstrap/Setup.cs')
        linux_source = archive.read('installation/bootstrap/install_linux.sh.in').decode('utf-8') if linux else None
        backend = json.loads(archive.read('MAP_BACKEND_LOCK.json')) if 'MAP_BACKEND_LOCK.json' in archive.namelist() else None
    payload_sha=digest(payload)
    release = dict(release_id=datetime.now(timezone.utc).strftime('%Y%m%d')+'-'+(commit[:12] if commit else 'snapshot-'+payload_sha[:12]),
                   source_commit=commit,source_kind='verified_source_archive' if source_archive else 'committed_HEAD',
                   source_sha256=payload_sha, downloads=downloads)
    if backend is not None:
        release['map_backend']={key:backend[key] for key in ('repository','tag','url','sha256','bytes')}
    metadata = output/'release.json'
    metadata.write_text(json.dumps(release, indent=2)+'\n', encoding='utf-8')
    artifacts = []
    if windows:
        compiler = Path(csc) if csc else Path(os.environ.get('WINDIR', 'C:/Windows'))/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
        if not compiler.is_file():
            raise ValueError('Build the Windows executable on Windows with the .NET Framework compiler, or pass --no-windows.')
        source = output/'Setup.cs'
        source.write_bytes(cs)
        executable = output/'MultiAxisPrinting-Setup-Windows.exe'
        command = [str(compiler), '/nologo', '/target:exe', '/platform:x64', '/optimize+', '/codepage:65001',
            '/r:System.Windows.Forms.dll', '/r:System.Drawing.dll', '/r:System.IO.Compression.dll',
            '/r:System.IO.Compression.FileSystem.dll', '/r:System.Web.Extensions.dll', '/out:'+str(executable),
            '/resource:'+str(payload)+',application.zip', '/resource:'+str(metadata)+',release.json', str(source)]
        subprocess.run(command, check=True)
        if run_exe_self_test:
            check = subprocess.run([str(executable), '--self-test'], capture_output=True, text=True)
            (output/'windows-self-test.log').write_text(check.stdout+check.stderr, encoding='utf-8')
            if check.returncode:
                raise RuntimeError('Windows payload self-test failed; see '+str(output/'windows-self-test.log'))
            (output/'windows-self-test.json').write_text(check.stdout, encoding='utf-8')
            if json.loads(check.stdout)['status'] != 'passed':
                raise ValueError('Windows payload self-test failed.')
        artifacts.append(executable)
    if linux:
        artifacts.append(linux_installer(linux_source,release,payload,output/'MultiAxisPrinting-Setup-Linux.sh'))
    if not mac:return finish_report(output,release,artifacts,windows,run_exe_self_test,False,linux)
    setup = mac_template(template, release)
    (output/'Install.command').write_text(setup, encoding='utf-8', newline='\n')
    launcher = '''#!/bin/bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
exec /usr/bin/osascript - "$here/../Resources/Install.command" <<'APPLESCRIPT'
on run argv
  tell application "Terminal"
    activate
    do script "/bin/bash " & quoted form of (item 1 of argv)
  end tell
end run
APPLESCRIPT
'''
    fallback = '''#!/bin/bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
exec /bin/bash "$here/Install MultiAxisPrinting.app/Contents/Resources/Install.command" "$@"
'''
    mac_zip = output/'MultiAxisPrinting-Setup-macOS.zip'
    bundle = 'Install MultiAxisPrinting.app/Contents/'
    with zipfile.ZipFile(mac_zip, 'w') as archive:
        zip_member(archive, bundle+'Info.plist', plistlib.dumps(dict(CFBundleName='Install MultiAxisPrinting',
            CFBundleIdentifier='org.multiaxisprinting.setup', CFBundleExecutable='Install', CFBundlePackageType='APPL',
            CFBundleVersion='1', LSMinimumSystemVersion='14.0')))
        zip_member(archive, bundle+'MacOS/Install', launcher.encode('utf-8'), True)
        zip_member(archive, bundle+'Resources/Install.command', setup.encode('utf-8'), True)
        zip_member(archive, bundle+'Resources/payload/application.zip', payload.read_bytes())
        zip_member(archive, 'Install MultiAxisPrinting.command', fallback.encode('utf-8'), True)
        zip_member(archive, 'READ_ME_FIRST.txt', b'Extract the complete ZIP, then open Install MultiAxisPrinting.app.\nThe .app and .command run the same installer: identical code, dependencies and destination.\nThe .app opens Terminal; the .command runs setup directly through Bash.\nIf Finder says The file cannot be found for the .app: open Terminal, type bash and a space, drag Install MultiAxisPrinting.command into Terminal, and press Return.\nKeep the entire extracted folder together: the .command uses installer files and payload inside the .app bundle.\nAfter setup, launch MultiAxisPrinting.app from your Home Applications folder, not the installer.\nSetup downloads a dedicated Miniforge and the pinned CPU dependencies.\nOn Intel and Apple Silicon, Apple may prompt you to install Command Line Tools for native support-query acceleration; Apple Silicon also builds the docking library.\nComplete Apple\'s prompts, then return to setup.\nThe finished app and instructions shortcuts are placed in your ~/Applications folder.\nThis development installer is not signed or notarized. Native macOS installation testing is still required.\n\n'+DOWNLOAD_NOTICE.encode('utf-8'))
        zip_member(archive, 'DOWNLOAD_SECURITY.txt', DOWNLOAD_NOTICE.encode('utf-8'))
        zip_member(archive, 'SOURCE_ATTRIBUTION.txt', SOURCE_ATTRIBUTION.encode('utf-8'))
    with zipfile.ZipFile(mac_zip) as archive:
        if archive.testzip() is not None:
            raise ValueError('Mac setup archive integrity check failed.')
    artifacts.append(mac_zip)
    return finish_report(output,release,artifacts,windows,run_exe_self_test,True,linux)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--csc', type=Path)
    parser.add_argument('--no-windows', action='store_true')
    parser.add_argument('--no-macos',action='store_true')
    parser.add_argument('--linux',action='store_true',help='Include a self-contained Linux x86-64 bootstrap installer.')
    parser.add_argument('--source-archive',type=Path,help='Explicit reviewed snapshot; every file must be in its source manifest. Does not commit the working tree.')
    parser.add_argument('--no-exe-self-test', action='store_true', help='Compile only when host policy blocks executable testing; report the unverified state explicitly.')
    args = parser.parse_args()
    print(json.dumps(build(args.root, args.output, args.csc, not args.no_windows, not args.no_exe_self_test,args.source_archive,not args.no_macos,args.linux), indent=2))
