"""Verify, test and install source-matched native support accelerators."""
from pathlib import Path
import argparse,hashlib,json,os,platform,shutil,struct,subprocess,sys,tempfile

SCHEMA='map.prebuilt-native.v1'
ASSETS=(('v3_ordered/support_union_bvh.dll','support_union_bvh_ordered.cpp'),
        ('point_cache_v1/exact_point_cache.dll','exact_point_cache.cpp'))


def host_tag():
    machine=platform.machine().lower()
    if sys.platform=='win32' and machine in ('amd64','x86_64'):return 'win-64'
    if sys.platform.startswith('linux') and machine in ('amd64','x86_64'):return 'linux-64'
    if sys.platform=='darwin' and machine in ('arm64','aarch64'):return 'osx-arm64'
    if sys.platform=='darwin' and machine in ('amd64','x86_64'):return 'osx-64'
    raise ValueError('Unsupported native accelerator platform/architecture.')


def assets_for(tag):
    suffix={'win-64':'.dll','linux-64':'.so','osx-64':'.dylib','osx-arm64':'.dylib'}[tag]
    return tuple((str(Path(file).with_suffix(suffix)).replace('\\','/'),source) for file,source in ASSETS)


def binary_matches(content,tag):
    try:
        if tag=='win-64':
            header=struct.unpack_from('<I',content,0x3c)[0]
            return (content[:2]==b'MZ' and content[header:header+4]==b'PE\0\0' and
                    struct.unpack_from('<H',content,header+4)[0]==0x8664 and
                    bool(struct.unpack_from('<H',content,header+22)[0]&0x2000))
        if tag=='linux-64':
            return len(content)>=64 and content[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<HH',content,16)==(3,62)
        cpu=0x0100000c if tag=='osx-arm64' else 0x01000007
        return len(content)>=32 and struct.unpack_from('<IIII',content)==(0xfeedfacf,cpu,struct.unpack_from('<I',content,8)[0],6)
    except (struct.error,IndexError):return False


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(root,package=None,tag='win-64'):
    root=Path(root).resolve();package=Path(package) if package else root/'installation/prebuilt'/tag
    data=json.loads((package/'manifest.json').read_text(encoding='utf8'))
    if data.get('schema')!=SCHEMA or data.get('platform')!=tag:raise ValueError('Unsupported prebuilt accelerator manifest.')
    geometry=root/'CurvedSupportGenerator/runtime/SupportGenerationCurved'
    expected={file:source for file,source in assets_for(tag)}
    if len(data.get('files',[]))!=len(expected) or {r.get('path') for r in data['files']}!=set(expected):
        raise ValueError('Prebuilt accelerator file set differs from the two required libraries.')
    for row in data['files']:
        file=package/row['path'];source=geometry/expected[row['path']]
        if row.get('source')!=expected[row['path']] or digest(source)!=row.get('source_sha256'):
            raise ValueError('Prebuilt accelerator does not match its current C++ source: '+row['path'])
        if digest(file)!=row.get('sha256'):raise ValueError('Prebuilt accelerator checksum mismatch: '+row['path'])
        if not binary_matches(file.read_bytes(),tag):
            family='Windows x64 PE' if tag=='win-64' else tag+' shared'
            raise ValueError('Prebuilt accelerator is not a '+family+' library: '+row['path'])
    return data,package


def probe(root,folder,tag=None):
    """Exercise actual adapters, boundaries, parallel BVH and exact cache reuse."""
    tag=tag or host_tag();assets=assets_for(tag)
    if tag!=host_tag():raise ValueError('Native probing must run on its matching OS and CPU architecture.')
    openmp=None;dependency=None
    if os.name=='nt':
        import ctypes
        dependency=Path(sys.prefix)/'Library/bin/vcomp140.dll'
        if not dependency.is_file():raise RuntimeError('Pinned runtime OpenMP library is missing: '+str(dependency))
        openmp=ctypes.WinDLL(str(dependency))
    elif sys.platform=='darwin':
        import ctypes
        dependency=Path(sys.prefix)/'lib/libomp.dylib'
        if dependency.is_file():
            try:openmp=ctypes.CDLL(str(dependency),mode=ctypes.RTLD_GLOBAL)
            except OSError:pass  # The actual library load still tests every dependency it needs.
    import numpy as np
    import pyvista as pv
    root=Path(root).resolve();folder=Path(folder).resolve()
    sys.path.insert(0,str(root/'CurvedSupportGenerator/runtime'))
    from SupportGenerationCurved.tree_geometry import TaperedTree
    from SupportGenerationCurved.exact_support_bvh import ExactSupportBVH
    import SupportGenerationCurved.native_point_cache as cache
    model=pv.Sphere(radius=1.,center=(0,7,0),theta_resolution=16,phi_resolution=16).triangulate()
    rows=np.array([[x,0,0,x,10,0,1.2,.7,0] for x in (-2.,0.,2.)]+[[0,10,0,0,12,0,.7,.4,1]])
    shape=TaperedTree(rows,model,[0,1,0],0.,.4,.4,terminal_cap='rounded',prune_pairs=True)
    points=np.random.default_rng(1942).uniform([-4,-.3,-2],[4,12.5,2],(6000,3))
    expected=shape.evaluate(points)
    fast=ExactSupportBVH(shape,threads=1,library_path=folder/assets[0][0],cache_backend='python')
    try:
        a=fast.evaluate(points);fast.threads=2;b=fast.evaluate(points)
    finally:fast.close()
    if not np.array_equal(a,b):raise RuntimeError('Serial and parallel BVH differ')
    if not np.array_equal(a<=0,expected<=0):raise RuntimeError('Native BVH changes the support domain')
    near=(abs(expected)<.1)|(abs(a)<.1)
    if not near.any() or not np.allclose(a[near],expected[near],rtol=0,atol=1e-10):raise RuntimeError('Support-boundary values differ')
    class Geometry:
        def evaluate(self,q):return q[:,0]+2*q[:,1]-q[:,2]
    cache.LIBRARY=folder/assets[1][0]
    wrapped=cache.NativePointCache(Geometry())
    q=np.vstack((points[:1000],points[:200],np.nextafter(points[:1],np.inf)))
    try:
        first=wrapped.evaluate(q);evaluated=wrapped.evaluated;second=wrapped.evaluate(q[::-1])
        if not np.array_equal(first,Geometry().evaluate(q)) or not np.array_equal(second,first[::-1]):raise RuntimeError('Cached values differ')
        if wrapped.evaluated!=evaluated or evaluated!=1001:raise RuntimeError('Exact-coordinate reuse/precision differs')
    finally:wrapped.close()
    return dict(status='passed',bvh_points=len(points),boundary_points=int(near.sum()),serial_parallel_identical=True,
                support_domain_identical=True,boundary_values_match=True,cache_unique_evaluations=evaluated,
                cache_reverse_reuse='passed',sub_ulp_rounding='none',openmp_runtime=str(dependency) if openmp else None)


def install(root,python=None,package=None,mode='verified_prebuilt'):
    root=Path(root).resolve()
    tag=host_tag();assets=assets_for(tag)
    data,package=verify(root,package,tag)
    python=Path(python or sys.executable)
    # Probe in a separate process BEFORE touching an existing active library.
    run=subprocess.run([str(python),'-I','-B',str(Path(__file__).resolve()),'probe','--app-root',str(root),'--library-root',str(package)],
        capture_output=True,text=True,encoding='utf8',errors='replace',timeout=120,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    if run.returncode:raise RuntimeError('Bundled native probe failed; no libraries were installed. '+(run.stdout+run.stderr)[-3500:])
    checked=json.loads(run.stdout.strip().splitlines()[-1])
    if checked.get('status')!='passed':raise RuntimeError('Bundled native probe did not pass.')
    verify(root,package,tag)
    target=root/'CurvedSupportGenerator/runtime/SupportGenerationCurved/native_build'
    runtime=root/'.runtime';runtime.mkdir(exist_ok=True)
    backup=Path(tempfile.mkdtemp(prefix='native-backup-',dir=runtime));installed=[]
    try:
        for file,_ in assets:
            destination=target/file;destination.parent.mkdir(parents=True,exist_ok=True)
            if destination.exists():
                old=backup/file;old.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(destination,old)
            temporary=destination.with_suffix('.install.tmp');shutil.copyfile(package/file,temporary)
            try:temporary.replace(destination)
            finally:temporary.unlink(missing_ok=True)
            installed.append(file)
        for row in data['files']:
            if digest(target/row['path'])!=row['sha256']:raise RuntimeError('Installed accelerator checksum mismatch.')
    except BaseException:
        for file in reversed(installed):
            destination=target/file;old=backup/file
            if old.exists():shutil.copyfile(old,destination)
            else:destination.unlink(missing_ok=True)
        raise
    result=dict(status='passed',mode=mode,platform=tag,libraries=data['files'],probe=checked,
                backup=str(backup),compiler_required=mode=='verified_build',build=data.get('build'))
    (runtime/'native-install.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result


def build_package(root,work,python=None):
    """Stage a local build and its source-bound manifest; never overwrite active DLLs."""
    root=Path(root).resolve();work=Path(work).resolve();python=python or sys.executable;tag=host_tag()
    work.mkdir(parents=True,exist_ok=True)
    subprocess.run([str(python),'-I','-B',str(root/'CurvedSupportGenerator/build_native.py'),
                    '--output-root',str(work),*(['--static-runtime'] if tag=='win-64' else [])],check=True)
    rows=[]
    for file,source in assets_for(tag):
        rows.append(dict(path=file,sha256=digest(work/file),source=source,
            source_sha256=digest(root/'CurvedSupportGenerator/runtime/SupportGenerationCurved'/source)))
    build=json.loads((work/'build-info.json').read_text())
    manifest=dict(schema=SCHEMA,platform=tag,files=rows,build=build)
    (work/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    verify(root,work,tag)
    return manifest


def build_and_install(root,python=None):
    root=Path(root).resolve();runtime=root/'.runtime';runtime.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='native-build-',dir=runtime) as folder:
        build_package(root,folder,python)
        return install(root,python,folder,mode='verified_build')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['install','build','probe','verify'])
    parser.add_argument('--app-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--library-root',type=Path)
    args=parser.parse_args(argv)
    if args.action=='verify':result=verify(args.app_root,args.library_root,host_tag())[0]
    elif args.action=='probe':result=probe(args.app_root,args.library_root or args.app_root/'installation/prebuilt'/host_tag())
    elif args.action=='build':result=build_and_install(args.app_root)
    else:result=install(args.app_root)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
