"""Linux bootstrap checks with local download/environment fixtures only."""
from pathlib import Path
from unittest.mock import patch
import contextlib
import hashlib
import importlib.util
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile

ROOT=Path(__file__).resolve().parents[2]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
builder=module('linux_test_builder',ROOT/'installation/bootstrap/build_installers.py')
bootstrap=module('linux_test_runtime',ROOT/'installation/bootstrap/install_runtime.py')
TEMPLATE=(ROOT/'installation/bootstrap/install_linux.sh.in').read_text(encoding='utf-8')
sha=lambda data:hashlib.sha256(data).hexdigest()

def fixture_folder():
    base=Path(os.environ.get('CLEANUP_JOB_DIR',tempfile.gettempdir()))/'fixtures'
    base.mkdir(parents=True,exist_ok=True)
    # Fixtures remain available for inspection; this suite deletes no directories.
    return Path(tempfile.mkdtemp(prefix='linux-bootstrap-',dir=base)).resolve()

class LinuxLauncherTests(unittest.TestCase):
    def test_template_pins_and_embedded_payload_boundary(self):
        root=fixture_folder();payload=root/'payload.zip';payload.write_bytes(b'zip payload\nwith newlines')
        downloads=json.loads((ROOT/'installation/bootstrap/downloads.json').read_text())
        release=dict(release_id='fixture-1',source_sha256=sha(payload.read_bytes()),downloads=downloads)
        target=builder.linux_installer(TEMPLATE,release,payload,root/'Setup.sh')
        data=target.read_bytes();header=data.split(b'__MULTIAXIS_PAYLOAD_BELOW__\n',1)[0]+b'__MULTIAXIS_PAYLOAD_BELOW__\n'
        self.assertEqual(data[len(header):],payload.read_bytes())
        self.assertIn(b'payload_line='+str(header.count(b'\n')+1).encode(),header)
        self.assertIn(downloads['platforms']['linux-64']['sha256'].encode(),header)
        self.assertNotIn(b'@LINUX_',header)
    def test_template_rejects_shell_injection_and_unpinned_downloads(self):
        downloads=json.loads((ROOT/'installation/bootstrap/downloads.json').read_text())
        release=dict(release_id="bad';echo x",source_sha256='f'*64,downloads=downloads)
        with self.assertRaises(ValueError):builder.linux_template(TEMPLATE,release)
        release['release_id']='valid';downloads['platforms']['linux-64']['url']='http://example.invalid/file'
        with self.assertRaises(ValueError):builder.linux_template(TEMPLATE,release)
    def test_owned_launchers_preserve_unrelated_files(self):
        root=fixture_folder();app=root/'app';app.mkdir();(app/'.runtime').mkdir()
        entries=root/'entries';entries.mkdir()
        unrelated=entries/'org.multiaxisprinting.interface.desktop';unrelated.write_text('unrelated')
        with self.assertRaises(ValueError):bootstrap.linux_launchers(app,Path(sys.executable),entries)
        self.assertEqual(unrelated.read_text(),'unrelated')
        self.assertFalse((app/'Launch MultiAxisPrinting.sh').exists())
    def test_launch_scripts_quote_paths_and_clear_python_overrides(self):
        root=fixture_folder()/"owner's app $cash %f `tick`";root.mkdir();(root/'.runtime').mkdir()
        result=bootstrap.linux_launchers(root,Path(sys.executable),root/'entries')
        text=Path(result['launch_script']).read_text()
        self.assertIn(shlex.quote(str(root/'launch.py')),text)
        self.assertIn('unset PYTHONPATH PYTHONHOME MULTIAXIS_PYTHON',text)
        entry=Path(result['application_shortcuts'][0]).read_text()
        self.assertIn('%%f',entry);self.assertIn('X-MultiAxisPrinting-Managed=true',entry)
    def test_native_validation_still_required_before_linux_ready_marker(self):
        root=fixture_folder();python=root/'.runtime/test/bin/python';python.parent.mkdir(parents=True);python.touch()
        (root/'.runtime/selection.json').write_text(json.dumps(dict(platform='linux-64',python=python.relative_to(root).as_posix(),device='cpu')))
        with self.assertRaises(RuntimeError):bootstrap.finish_install(root,'linux-64',dict(reusing_runtime=False,optional_support_accelerators=True))
        self.assertFalse((root/'.runtime/bootstrap-result.json').exists())

@unittest.skipUnless(sys.platform.startswith('linux'),'Requires native Linux Bash/filesystem tools.')
class LinuxInstallerTests(unittest.TestCase):
    def setUp(self):
        self.root=fixture_folder();self.base=self.root/'installation with spaces'
        self.bin=self.root/'bin';self.bin.mkdir()
        self.download=self.root/'miniforge-fixture.sh'
        manager_wrapper='''#!REAL_PYTHON
import os,subprocess,sys
args=sys.argv[1:]
if '-m' in args and 'conda' in args:
    print('conda fixture');raise SystemExit(0)
helper=next((i for i,a in enumerate(args) if a.endswith('/installation/bootstrap/install_runtime.py')),None)
if helper is not None:
    code="import importlib.util,runpy,sys; original=importlib.util.find_spec; importlib.util.find_spec=lambda name,*a,**k: object() if name=='conda' else original(name,*a,**k); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
    raise SystemExit(subprocess.call([REAL_LITERAL,'-I','-B','-c',code,*args[helper:]]))
os.execv(REAL_LITERAL,[REAL_LITERAL,*args])
'''.replace('REAL_PYTHON',sys.executable).replace('REAL_LITERAL',repr(sys.executable))
        self.wrapper=self.root/'manager-python';self.wrapper.write_text(manager_wrapper);self.wrapper.chmod(0o755)
        self.download.write_text('''#!/bin/bash
set -e
[[ "${FIXTURE_MANAGER_FAIL:-0}" != 1 ]] || exit 23
while [[ $# -gt 0 ]]; do case "$1" in -p) prefix="$2";shift 2;; *) shift;; esac; done
mkdir -p "$prefix/bin"
cp "$FIXTURE_MANAGER_WRAPPER" "$prefix/bin/python"
chmod +x "$prefix/bin/python"
printf 'manager installed\n' >> "$FIXTURE_EVENTS"
''')
        curl=self.bin/'curl';curl.write_text('''#!/bin/bash
[[ "${FIXTURE_DOWNLOAD_FAIL:-0}" != 1 ]] || exit 22
while [[ $# -gt 0 ]]; do case "$1" in -o) out="$2";shift 2;; *) shift;; esac; done
cp "$FIXTURE_DOWNLOAD" "$out"
printf 'download\n' >> "$FIXTURE_EVENTS"
''');curl.chmod(0o755)
        self.env=dict(os.environ,PATH=str(self.bin)+os.pathsep+os.environ['PATH'],
            FIXTURE_DOWNLOAD=str(self.download),FIXTURE_MANAGER_WRAPPER=str(self.wrapper),FIXTURE_EVENTS=str(self.root/'events'),
            XDG_DATA_HOME=str(self.root/'xdg'),PYTHONDONTWRITEBYTECODE='1')
        self.release=dict(release_id='fixture-release',source_sha256='',downloads=dict(miniforge_version='fixture',platforms={'linux-64':dict(
            url='https://github.com/conda-forge/miniforge/releases/download/fixture/Miniforge3-Linux-x86_64.sh',sha256=sha(self.download.read_bytes()))}))
        setup=b'''import argparse,json,os,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--prefix');p.add_argument('--check-only',action='store_true');args,extra=p.parse_known_args()
root=Path(__file__).resolve().parent
if os.environ.get('FIXTURE_SETUP_FAIL')=='1':raise SystemExit(17)
prefix=Path(args.prefix)
if args.check_only:
    assert (prefix/'bin/python').is_file()
else:
    (prefix/'bin').mkdir(parents=True)
    (prefix/'bin/python').write_text('#!/bin/bash\\nexec '+repr(sys.executable)+' "$@"\\n');(prefix/'bin/python').chmod(0o755)
runtime=root/'.runtime';runtime.mkdir(exist_ok=True)
(runtime/'selection.json').write_text(json.dumps(dict(platform='linux-64',python=(prefix/'bin/python').relative_to(root).as_posix(),device='cpu')))
(runtime/'native-install.json').write_text(json.dumps(dict(status='passed',platform='linux-64',mode='verified_prebuilt')))
with Path(os.environ['FIXTURE_EVENTS']).open('a') as f:f.write('check-only\\n' if args.check_only else 'new-runtime\\n')
'''
        files={'setup.py':setup,'launch.py':b'print("fixture launch")\n','course_reporting/web/instructions.html':b'fixture instructions',
            'installation/bootstrap/install_runtime.py':(ROOT/'installation/bootstrap/install_runtime.py').read_bytes()}
        self.make_installer(files)
    def make_installer(self,files):
        payload=self.root/('payload-'+str(len(list(self.root.glob('payload-*'))))+'.zip')
        rows=[dict(path=n,bytes=len(b),sha256=sha(b)) for n,b in files.items()]
        with zipfile.ZipFile(payload,'w') as z:
            for name,data in files.items():z.writestr(name,data)
            z.writestr('SOURCE_MANIFEST.json',json.dumps(rows))
        self.release['source_sha256']=sha(payload.read_bytes())
        self.installer=self.root/('setup-'+str(len(list(self.root.glob('setup-*'))))+'.sh')
        builder.linux_installer(TEMPLATE,self.release,payload,self.installer)
    def run_setup(self,*extra,env=None):
        result=subprocess.run(['/bin/bash',str(self.installer),'--headless','--destination',str(self.base),*extra],
            env=self.env if env is None else env,capture_output=True,text=True,timeout=45)
        with (self.root/'commands.log').open('a') as f:f.write(json.dumps(dict(extra=extra,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))+'\n')
        return result
    def test_bash_syntax_and_read_only_plan(self):
        header=self.installer.read_bytes().split(b'__MULTIAXIS_PAYLOAD_BELOW__\n')[0]+b'exit 0\n'
        run=subprocess.run(['/bin/bash','-n'],input=header,capture_output=True)
        self.assertEqual(run.returncode,0,run.stderr)
        result=self.run_setup('--plan');self.assertEqual(result.returncode,0,result.stderr)
        self.assertFalse(self.base.exists())
    def test_success_reuse_and_fresh_repair_preserve_runtimes(self):
        result=self.run_setup();self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        app=Path((self.base/'current-app.txt').read_text().strip());selection=app/'.runtime/selection.json'
        first=json.loads(selection.read_text())['python']
        result=self.run_setup();self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertEqual(json.loads(selection.read_text())['python'],first)
        result=self.run_setup('--fresh');self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertNotEqual(json.loads(selection.read_text())['python'],first);self.assertTrue((app/first).is_file())
        events=(self.root/'events').read_text();self.assertEqual(events.count('download\n'),1);self.assertEqual(events.count('manager installed\n'),1)
        self.assertIn('check-only',events)
        entries=list((self.root/'xdg/applications').glob('*.desktop'));self.assertEqual(len(entries),2)
        for path in entries:
            checked=subprocess.run(['desktop-file-validate',str(path)],capture_output=True,text=True)
            self.assertEqual(checked.returncode,0,checked.stdout+checked.stderr)
    def test_no_shortcuts_keeps_terminal_launcher(self):
        result=self.run_setup('--no-shortcuts');self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        app=Path((self.base/'current-app.txt').read_text().strip())
        self.assertTrue((app/'Launch MultiAxisPrinting.sh').is_file());self.assertFalse((self.root/'xdg/applications').exists())
    def test_tampered_embedded_archive_is_not_executed(self):
        with self.installer.open('ab') as f:f.write(b'bad')
        result=self.run_setup();self.assertNotEqual(result.returncode,0)
        self.assertFalse((self.root/'events').exists());self.assertFalse((self.base/'current-app.txt').exists())
    def test_corrupt_miniforge_is_not_executed(self):
        self.download.write_text('echo corrupted\n')
        result=self.run_setup();self.assertNotEqual(result.returncode,0)
        self.assertNotIn('manager installed',(self.root/'events').read_text());self.assertFalse((self.base/'current-app.txt').exists())
    def test_download_failure_does_not_publish_ready_state(self):
        result=self.run_setup(env=dict(self.env,FIXTURE_DOWNLOAD_FAIL='1'));self.assertNotEqual(result.returncode,0)
        self.assertFalse((self.base/'manager-path.txt').exists());self.assertFalse((self.base/'current-app.txt').exists())
    def test_failed_setup_retains_inputs_and_can_resume(self):
        result=self.run_setup(env=dict(self.env,FIXTURE_SETUP_FAIL='1'));self.assertNotEqual(result.returncode,0)
        self.assertFalse((self.base/'current-app.txt').exists());self.assertFalse((self.root/'xdg/applications').exists())
        self.assertTrue(list((self.base/'downloads').glob('application-*.zip')))
        self.assertTrue(list((self.base/'versions').glob('*/setup.py')))
        result=self.run_setup();self.assertEqual(result.returncode,0,result.stdout+result.stderr)
    def test_concurrent_install_is_rejected(self):
        import fcntl
        self.base.mkdir()
        with (self.base/'.linux-setup.lock').open('a') as stream:
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            result=self.run_setup();self.assertEqual(result.returncode,3,result.stdout+result.stderr)
        self.assertFalse((self.base/'downloads').exists())
    def test_symlink_destination_is_preserved(self):
        actual=self.root/'other';actual.mkdir();(actual/'input').write_text('preserve');self.base.symlink_to(actual,target_is_directory=True)
        result=self.run_setup();self.assertNotEqual(result.returncode,0)
        self.assertEqual((actual/'input').read_text(),'preserve');self.assertEqual(list(actual.iterdir()),[actual/'input'])
    def test_unsupported_architecture_fails_before_installation(self):
        command=self.bin/'uname';command.write_text('#!/bin/bash\nif [[ "$1" == -s ]]; then echo Linux; else echo aarch64; fi\n');command.chmod(0o755)
        result=self.run_setup();self.assertNotEqual(result.returncode,0);self.assertFalse(self.base.exists())
    def test_source_archive_traversal_is_rejected(self):
        self.make_installer({'../outside':b'unsafe','setup.py':b'print("unused")'})
        result=self.run_setup();self.assertNotEqual(result.returncode,0);self.assertFalse((self.base/'versions/outside').exists())
    def test_launcher_with_shell_metacharacters_passes_desktop_validation(self):
        app=self.root/"app with '$cash' %f `tick`";app.mkdir();(app/'.runtime').mkdir()
        (app/'launch.py').write_text('from pathlib import Path\nPath(__file__).with_name("launched.txt").write_text("ok")\n')
        result=bootstrap.linux_launchers(app,Path(sys.executable),self.root/'desktop')
        desktop=Path(result['application_shortcuts'][0])
        check=subprocess.run(['desktop-file-validate',str(desktop)],capture_output=True,text=True)
        self.assertEqual(check.returncode,0,check.stdout+check.stderr)
        if shutil.which('gio'):
            run=subprocess.run(['gio','launch',str(desktop)],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)
            for _ in range(30):
                if (app/'launched.txt').is_file():break
                time.sleep(.1)
            self.assertTrue((app/'launched.txt').is_file(),(app/'.runtime/launch.log').read_text() if (app/'.runtime/launch.log').exists() else run.stderr)

if __name__=='__main__':unittest.main()
