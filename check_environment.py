"""Check the combined GUI/geometry/CUDA environment in isolated processes."""
from pathlib import Path
import argparse
import ctypes
import importlib
import importlib.metadata as metadata
import json
import os
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from native_runtime import restart_if_needed
PACKAGES=('numpy','scipy','torch','pyvista','vtk','pyvistaqt','PyQt5','pyqtads','pymeshlab',
    'pydantic','QtAwesome','QtPy','pyqtgraph','libigl','shapely','tetgen','meshio',
    'scikit-learn','matplotlib','einops','python-fcl','potpourri3d','trimesh','msvc-runtime')

def configure():
    prefix=Path(sys.prefix);handles=[]
    if os.name=='nt':
        folders=[p for p in (prefix,prefix/'Library/bin',prefix/'Scripts') if p.is_dir()]
        os.environ['PATH']=os.pathsep.join(map(str,folders))+os.pathsep+os.environ.get('PATH','')
        if hasattr(os,'add_dll_directory'):handles=[os.add_dll_directory(str(p)) for p in folders]
        if (prefix/'Library/plugins').is_dir():os.environ['QT_PLUGIN_PATH']=str(prefix/'Library/plugins')
    return handles

def numeric_probe(require_native,expect_cpu_only=False):
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
    import torch
    import numpy as np
    import scipy.sparse as sparse
    from scipy.sparse.linalg import spsolve
    import igl
    cuda_visible=torch.cuda.is_available()
    if expect_cpu_only and cuda_visible:raise RuntimeError('CPU mode did not hide CUDA from the diagnostic child.')
    # CPU is validated even on NVIDIA hosts.
    x=torch.ones((8,3),dtype=torch.float64,requires_grad=True)
    g=torch.autograd.grad(torch.sin(x).square().sum(),x,create_graph=True)[0]
    h=torch.autograd.grad(g.sum(),x)[0]
    assert torch.isfinite(h).all()
    assert np.allclose(spsolve(sparse.eye(3,format='csr'),np.ones(3)),1.)
    v=np.array([[0.,0,0],[1.,0,0],[0.,0,1.]],dtype=np.float64);f=np.array([[0,1,2]],dtype=np.int64)
    p=np.array([[.2,.5,.2]],dtype=np.float64);tree=igl.AABB();tree.init(v,f)
    distance,face,closest=tree.squared_distance(v,f,p)
    assert np.allclose(distance,.25) and int(face[0])==0
    # Projected support/contact heights require this batched API, not only distance.
    origins=np.array([[.2,.5,.2],[2.,.5,2.]])
    directions=np.array([[0.,-1.,0.],[0.,-1.,0.]])
    hits,ray_distance,barycentric=tree.intersect_ray_first(v,f,origins,directions)
    assert np.array_equal(hits,[0,-1]) and np.isclose(ray_distance[0],.5)
    assert np.allclose(barycentric[0],[.2,.2])
    sys.path.insert(0,str(ROOT/'CurvedSupportGenerator/runtime'))
    import SupportGenerationCurved.native_point_cache as cache
    suffix='.dll' if sys.platform=='win32' else '.dylib' if sys.platform=='darwin' else '.so'
    base=ROOT/'CurvedSupportGenerator/runtime/SupportGenerationCurved/native_build'
    paths=[base/'v3_ordered'/('support_union_bvh'+suffix),base/'point_cache_v1'/('exact_point_cache'+suffix)]
    native={str(path.relative_to(ROOT)):path.is_file() for path in paths}
    for path in paths:
        if path.is_file():ctypes.CDLL(str(path))
    if require_native and not all(native.values()):raise RuntimeError('Build both platform accelerators with CurvedSupportGenerator/build_native.py, or explicitly choose --skip-native for slower exact fallbacks.')
    cache_test='not built'
    if paths[1].is_file():
        class Geometry:
            def evaluate(self,q):return q[:,0]+2*q[:,1]-q[:,2]
        wrapped=cache.NativePointCache(Geometry());points=np.array([[1.,2,3],[4.,5,6],[1.,2,3]])
        expected=Geometry().evaluate(points);a=wrapped.evaluate(points);b=wrapped.evaluate(points[::-1]);wrapped.close()
        assert np.array_equal(a,expected) and np.array_equal(b,expected[::-1]);cache_test='passed'
    return {'status':'passed','cuda_visible':cuda_visible,'cpu_second_derivatives':'passed','sparse_solve':'passed','libigl_aabb_distance':'passed','libigl_batched_ray':'passed','native_libraries':native,'native_cache_order_and_reuse':cache_test}


def probe(kind,require_cuda,gui_smoke,require_native=False):
    handles=configure()
    if kind=='gui':
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen');os.environ['QT_API']='pyqt5'
        for name in ('PyQt5.QtCore','PyQtAds','qtawesome','qtpy','pyqtgraph','pyvistaqt','pymeshlab','pydantic','tetgen','meshio','sklearn','fcl','potpourri3d'):
            print('[self-check] importing '+name, file=sys.stderr, flush=True)
            importlib.import_module(name)
            print('[self-check] imported '+name, file=sys.stderr, flush=True)
        from PyQt5.QtCore import QT_VERSION_STR
        report=dict(status='passed',qt=QT_VERSION_STR)
        if gui_smoke:
            from PyQt5.QtWidgets import QApplication,QMainWindow
            import PyQtAds
            print('[self-check] creating Qt application and dock manager', file=sys.stderr, flush=True)
            app=QApplication.instance() or QApplication([]);window=QMainWindow();dock=PyQtAds.CDockManager(window)
            app.processEvents();report['dock_manager_created']=True;window.close();app.processEvents()
        return report
    # Torch loads first in numerical workers, before VTK and geometry libraries.
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
    import torch
    for name in ('numpy','scipy','igl','pyvista','shapely','pymeshlab','matplotlib','einops','trimesh'):
        importlib.import_module(name)
    import numpy as np
    import pyvista as pv
    if not np.allclose(np.linalg.solve(np.eye(3),np.ones(3)),1.):
        raise RuntimeError('NumPy linear-solve native-library smoke check failed.')
    mesh=pv.UnstructuredGrid(np.array([4,0,1,2,3]),np.array([10],np.uint8),
        np.array([[0.,0,0],[1.,0,0],[0.,1,0],[0.,0,1]]))
    mesh['scalar']=mesh.points[:,2];surface=mesh.contour([.25],scalars='scalar')
    if surface.n_cells!=1:raise RuntimeError('VTK tetrahedral contour smoke check failed.')
    cuda=torch.cuda.is_available();report=dict(status='passed',torch=torch.__version__,cuda_available=cuda,
        cuda_runtime=torch.version.cuda,geometry_contour_cells=surface.n_cells)
    if require_cuda and not cuda:raise RuntimeError('CUDA is unavailable. Install a compatible NVIDIA driver and the CUDA Torch build from environment.yml.')
    if cuda:
        model=torch.nn.Sequential(torch.nn.Linear(3,8),torch.nn.Tanh(),torch.nn.Linear(8,1)).cuda()
        x=torch.ones((16,3),device='cuda',requires_grad=True);y=model(x)
        gradient=torch.autograd.grad(y.sum(),x,create_graph=True)[0]
        gradient.square().mean().backward();torch.cuda.synchronize()
        if not all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None):
            raise RuntimeError('CUDA gradient smoke produced non-finite values.')
        report.update(cuda_kernel_and_gradient='passed',gpu=torch.cuda.get_device_name())
    native={}
    for sub,name in (('v3_ordered','support_union_bvh'),('point_cache_v1','exact_point_cache')):
        suffix='.dll' if os.name=='nt' else '.dylib' if sys.platform=='darwin' else '.so'
        library=ROOT/'CurvedSupportGenerator/runtime/SupportGenerationCurved/native_build'/sub/(name+suffix)
        try:
            if not library.is_file():raise FileNotFoundError(str(library))
            loaded=ctypes.CDLL(str(library));native[name]=dict(available=True)
        except OSError as error:native[name]=dict(available=False,error=str(error))
    report['native_accelerators']=native
    report['cpu_numerics']=numeric_probe(require_native,os.environ.get('MULTIAXIS_SELECTED_DEVICE')=='cpu')
    return report

def run_probe(kind, flags):
    # First-use macOS native/plugin imports can exceed the old two-minute limit.
    # Keep a finite bound and retain the last import marker on failure.
    timeout=600 if sys.platform=='darwin' and kind=='gui' else 120
    print('[self-check] '+kind+' probe (limit '+str(timeout)+' seconds)', flush=True)
    command=[sys.executable,'-I','-B',str(Path(__file__).resolve()),'--probe',kind,*flags]
    try:
        run=subprocess.run(command, capture_output=True,text=True,encoding='utf8',errors='replace',timeout=timeout,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    except subprocess.TimeoutExpired as error:
        def decoded(value):return value.decode('utf8','replace') if isinstance(value,bytes) else (value or '')
        return dict(status='failed',kind=kind,timeout_seconds=timeout,
            error='Self-check timed out; see the last progress marker. The runtime is retained.',
            details=(decoded(error.stdout)+decoded(error.stderr))[-6000:])
    try:result=json.loads(run.stdout.strip().splitlines()[-1])
    except (ValueError,IndexError):result=dict(status='failed',error=(run.stdout+run.stderr)[-6000:])
    if run.returncode:result['status']='failed'
    if run.stderr.strip():result['diagnostics']=run.stderr[-6000:]
    return result


def main():
    restarted = restart_if_needed(__file__)
    if restarted is not None:
        return restarted
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-cuda',action='store_true');parser.add_argument('--gui-smoke',action='store_true')
    parser.add_argument('--require-native',action='store_true')
    parser.add_argument('--output',type=Path);parser.add_argument('--probe',choices=('gui','worker'),help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.probe:
        try:result=probe(args.probe,args.require_cuda,args.gui_smoke,args.require_native)
        except Exception:result=dict(status='failed',error=traceback.format_exc())
        print(json.dumps(result));return 0 if result['status']=='passed' else 1
    versions={}
    for name in PACKAGES:
        try:versions[name]=metadata.version(name)
        except metadata.PackageNotFoundError:versions[name]=None
    checks={}
    for kind in ('gui','worker'):
        flags=(['--require-cuda'] if args.require_cuda else [])+(['--gui-smoke'] if args.gui_smoke else [])+(['--require-native'] if args.require_native else [])
        checks[kind]=run_probe(kind, flags)
    consistency=subprocess.run([sys.executable,'-I','-B','-m','pip','check'],capture_output=True,
        text=True,encoding='utf8',errors='replace',timeout=60,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    checks['package_consistency']=dict(status='passed' if consistency.returncode==0 else 'failed',
        details=(consistency.stdout+consistency.stderr).strip())
    required_files=('runtime_support.py','setup.py','installation/profiles.json','MultiAxisPrinting-dev/src/main.py','ThreeAxisCollisionGenerator/__main__.py',
        'MultiAxisFieldGenerator/__main__.py','CurvedSupportGenerator/workflow.py',
        'external_projected_pipeline/pipeline_cli.py','external_projected_pipeline/bundle_manifest.json',
        'standalone_bambu_layer_slicer/a1_single_nozzle/run_pipeline.py',
        'standalone_bambu_layer_slicer/a1_single_nozzle/reference/A1_sample.gcode.3mf')
    bundles={name:(ROOT/name).is_file() for name in required_files}
    result=dict(status='passed' if all(c['status']=='passed' for c in checks.values()) and all(bundles.values()) else 'failed',
        python=sys.executable,python_version=sys.version,packages=versions,checks=checks,
        bundled_files=bundles,
        scope='Dependency imports, Qt docking, one tetra contour, CPU derivatives/sparse solve/batched libigl rays, optional native accelerators and CUDA derivatives.')
    if args.output:
        if args.output.exists():raise FileExistsError('Choose a fresh diagnostic output.')
        args.output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2));return 0 if result['status']=='passed' else 1

if __name__=='__main__':raise SystemExit(main())
