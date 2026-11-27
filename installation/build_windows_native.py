"""Build source-matched Windows x64 assets for compiler-free installations."""
from pathlib import Path
import argparse,hashlib,json,os,platform,shutil,subprocess,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prebuilt_native import ASSETS,SCHEMA,verify


def build(root,work):
    root=Path(root).resolve();work=Path(work).resolve()
    if sys.platform!='win32' or platform.machine().lower() not in ('amd64','x86_64'):
        raise RuntimeError('Build Windows precompiled assets on Windows x64.')
    work.mkdir(parents=True,exist_ok=False)
    subprocess.run([sys.executable,'-B',str(root/'CurvedSupportGenerator/build_native.py'),
                    '--output-root',str(work),'--static-runtime'],check=True)
    probe=subprocess.run([sys.executable,'-I','-B',str(root/'installation/prebuilt_native.py'),'probe',
                          '--app-root',str(root),'--library-root',str(work)],check=True,capture_output=True,text=True)
    result=json.loads(probe.stdout.strip().splitlines()[-1]);assert result['status']=='passed'
    output=root/'installation/prebuilt/win-64';rows=[]
    for file,source in ASSETS:
        target=output/file;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(work/file,target)
        rows.append(dict(path=file,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),source=source,
            source_sha256=hashlib.sha256((root/'CurvedSupportGenerator/runtime/SupportGenerationCurved'/source).read_bytes()).hexdigest()))
    manifest=dict(schema=SCHEMA,platform='win-64',files=rows,build=dict(compiler='MSVC x64',optimization='/O2 /fp:precise (default)',
        crt='/MT',openmp='/openmp',cpu='x64 baseline; no /arch override',cuda_required=False),probe=result,
        runtime_dependency='vcomp140.dll from the pinned Conda vc14_runtime package; Microsoft compiler is not needed on the target')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8');verify(root)
    print(json.dumps(manifest,indent=2));return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--work',type=Path,required=True)
    a=p.parse_args();build(a.root,a.work)
