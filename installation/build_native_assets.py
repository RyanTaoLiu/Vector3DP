"""Build and verify redistributable assets on the native OS/CPU build machine."""
from pathlib import Path
import argparse,json,shutil,subprocess,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prebuilt_native import assets_for,build_package,host_tag,verify


def build(root,work):
    root=Path(root).resolve();work=Path(work).resolve();work.mkdir(parents=True,exist_ok=False)
    manifest=build_package(root,work)
    run=subprocess.run([sys.executable,'-I','-B',str(root/'installation/prebuilt_native.py'),'probe',
        '--app-root',str(root),'--library-root',str(work)],check=True,capture_output=True,text=True)
    manifest['probe']=json.loads(run.stdout.strip().splitlines()[-1])
    if manifest['probe'].get('status')!='passed':raise RuntimeError('Native asset probe failed')
    tag=host_tag();output=root/'installation/prebuilt'/tag
    for file,_ in assets_for(tag):
        target=output/file;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(work/file,target)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    verify(root,tag=tag);return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--work',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.root,a.work),indent=2))
