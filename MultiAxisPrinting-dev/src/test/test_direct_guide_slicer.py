"""The course route must interpolate its own surfaces without a volume mesher."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json,sys
import numpy as np
import pyvista as pv
from PyQt5.QtWidgets import QApplication,QMenu
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'MultiAxisPrinting-dev/src'),str(ROOT/'external_projected_pipeline/runtime')]
from algorithms.slicer.directGuideSlicer import DirectGuideSlicer
from algorithms.algorithmManager import AlgorithmManager
from components.meshView.meshTreeModel import MeshTreeModel
from utils.meshType import meshType
from utils.directGuideLayers import HeightGuide,common_mesh
from early_path_reduction import select
APP=QApplication.instance() or QApplication([])

def embossed():
    x,y,t=np.meshgrid(np.linspace(-2,2,9),np.linspace(-2,2,9),[0.,1.],indexing='ij')
    roof=2+.4*np.exp(-2*(x*x+y*y))
    return pv.StructuredGrid(x,y,t*roof).extract_surface(algorithm=None).triangulate()

class DirectGuideSlicerTests(TestCase):
    def run_slicer(self,mesh,**options):
        temp=TemporaryDirectory();self.addCleanup(temp.cleanup)
        return DirectGuideSlicer().run(DirectGuideSlicer.Parameters(output_folder=Path(temp.name),**options),mesh=SimpleNamespace(pv_mesh=mesh))

    def test_own_model_surfaces_need_no_tetgen_or_scalar_field(self):
        source=pv.Cube(bounds=(-2,2,-2,2,0,2)).triangulate();original=source.copy(deep=True)
        with patch('tetgen.TetGen',side_effect=AssertionError('TetGen must not run')):
            layers=self.run_slicer(source,sliceThickness=.4)
        self.assertEqual(len(layers),5)
        for i,layer in enumerate(layers):
            np.testing.assert_allclose(layer.points[:,2],.2+.4*i,atol=1e-10)
            self.assertAlmostEqual(layer.area,16.)
        np.testing.assert_array_equal(source.points,original.points)
        self.assertIn('interpolation_model_source',layers.field_data)
        self.assertEqual(json.loads(layers.field_data['direct_guide_report'][0])['tetgen_used'],False)

    def test_embossed_surface_is_interpolated_and_normals_follow_layers(self):
        source=embossed()
        layers=self.run_slicer(source,sliceThickness=.4,adaptive_tessellation=False,needRemesh=False)
        self.assertGreater(len(layers),4)
        for layer in layers:
            from scipy.spatial import cKDTree
            roof=source.points[source.points[:,2]>1.]
            distance,ids=cKDTree(layer.points[:,:2]).query(roof[:,:2])
            np.testing.assert_allclose(distance,0,atol=1e-8)
            t=float(layer.field_data['layer_scalar'][0])
            np.testing.assert_allclose(layer.points[ids,2],t*roof[:,2],atol=1e-8)
            self.assertTrue((layer.cell_data['field_gradient'][:,2]>0).all())
            self.assertEqual(int(layer.field_data['generator_axes'][0]),3)
        self.assertGreater(np.ptp(layers[-1].points[:,2]),.2)

    def test_through_hole_survives_own_surface_interpolation(self):
        model=pv.Disc(inner=.5,outer=2.,r_res=2,c_res=32).triangulate().extrude((0,0,2),capping=True).triangulate()
        layers=self.run_slicer(model,sliceThickness=.4,adaptive_tessellation=False,needRemesh=False)
        from utils.slicingRemesh import audit_module
        for layer in layers:
            topology,_=audit_module().topology(layer.points,layer.faces.reshape(-1,4)[:,1:])
            self.assertEqual(topology['boundary_loops'],2)

    def test_nonplanar_bottom_uses_corresponding_model_heights(self):
        x,y,t=np.meshgrid(np.linspace(-2,2,7),np.linspace(-2,2,7),[0.,1.],indexing='ij')
        bottom=.1*np.sin(x)*np.cos(y);roof=bottom+2+.2*np.exp(-x*x-y*y)
        source=pv.StructuredGrid(x,y,(1-t)*bottom+t*roof).extract_surface(algorithm=None).triangulate()
        layers=self.run_slicer(source,sliceThickness=.8,needRemesh=False)
        from scipy.spatial import cKDTree
        xy=np.column_stack((x[:,:,0].ravel(),y[:,:,0].ravel()))
        for layer in layers:
            distance,ids=cKDTree(layer.points[:,:2]).query(xy)
            np.testing.assert_allclose(distance,0,atol=1e-8)
            level=float(layer.field_data['layer_scalar'][0])
            expected=(1-level)*bottom[:,:,0]+level*roof[:,:,0]
            np.testing.assert_allclose(layer.points[ids,2],expected.ravel(),atol=1e-8)

    def test_uniform_remeshing_and_adaptive_tessellation_both_run(self):
        for adaptive in (True,False):
            with self.subTest(adaptive=adaptive):
                layers=self.run_slicer(pv.Cube(bounds=(-1,1,-1,1,0,1)).triangulate(),sliceThickness=.4,
                    adaptive_tessellation=adaptive,remeshIterations=2,targetEdgeLength=.5)
                self.assertGreater(len(layers),0)
                for layer in layers:self.assertIn('remesh_method',layer.field_data)

    def test_portable_project_keeps_matching_model_snapshot(self):
        from components.dataManager.projectIO import export_bundle,import_bundle,read_project
        from utils.bambuExport import read_export_path
        source=embossed();layers=self.run_slicer(source,sliceThickness=.8)
        model=MeshTreeModel();model.add_mesh(layers,'Curved layers',meshType.SLICED_LAYERS)
        with TemporaryDirectory() as tmp:
            root=Path(tmp);archive=root/'portable.zip';export_bundle(model,archive)
            project=import_bundle(archive,root/'relocated')
            restored=read_project(project);self.assertFalse(restored['missing_links'])
            restored_layers=restored['scene'][0]['data']
            filename=read_export_path(restored_layers,'interpolation_model_source')
            self.assertTrue(filename.is_relative_to(root/'relocated'))
            np.testing.assert_array_equal(pv.read(filename).points,source.points)

    def test_surface_only_course_report_and_dialog_accept_layers_without_field(self):
        from course_reporting.report import build_result,export_result,read_result
        from components.dataManager.courseExport import CourseExportDialog
        from PyQt5.QtWidgets import QDialog
        layers=self.run_slicer(embossed(),sliceThickness=.8)
        project=dict(scene=[dict(name='Curved layers',data=layers,mesh_type=int(meshType.SLICED_LAYERS),children=[])])
        dialog=CourseExportDialog(project,defaults=dict(participant_id='P01',case_id='emnbossed_Shape_interpolation'))
        self.addCleanup(dialog.close);self.assertEqual(dialog.selections['field'].currentData(),'none')
        dialog.origins['layers'].setCurrentIndex(dialog.origins['layers'].findData('participant'))
        values=dialog.values();dialog.accept();self.assertEqual(dialog.result(),QDialog.Accepted)
        with TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'meta').mkdir()
            (root/'meta/batch_paths.meta.json').write_text(json.dumps({'layers':[{'point_reduction':{'input_points':1000,'output_points':100}}]}))
            (root/'config.json').write_text(json.dumps({'paths':{'toolpaths':str(root/'meta')}}))
            path=pv.lines_from_points(np.array([[0.,0,.2],[1.,0,.2]]));path['height']=[.2,.2]
            path.field_data['pipeline_config']=[str(root/'config.json')]
            project['scene'].append(dict(name='Paths',data=path,mesh_type=int(meshType.POLY),children=[]))
            values['selections']['toolpaths']='Paths';values['origins']['toolpaths']='participant'
            exported=export_result(project,tmp,**values)
            report=read_result(exported['result'])
            self.assertEqual(report['model'],'emnbossed_Shape')
            self.assertEqual(report['stages']['field']['origin'],'not_completed')
            self.assertEqual(report['stages']['layers']['origin'],'participant')
            self.assertEqual(report['metrics']['layer_count'],len(layers))
            self.assertAlmostEqual(report['metrics']['linked_run_waypoint_reduction_fraction'],.9)

    def test_menu_opens_model_only_dialog_without_guide_selectors(self):
        model=MeshTreeModel();model.add_mesh(embossed(),'Embossed',meshType.POLY)
        manager=AlgorithmManager(model=model);menu=QMenu('Algorithm');manager.set_actions_for_menu(menu)
        def walk(menu):
            for action in menu.actions():
                if action.menu():yield from walk(action.menu())
                else:yield action
        actions=[a for a in walk(menu) if a.data()=='DirectGuideSlicer'];self.assertEqual(len(actions),1)
        actions[0].trigger();widget=manager.current_widget;self.addCleanup(widget.close)
        self.assertIsNone(widget.field_selector)
        self.assertNotIn('bottom_guide',widget.algorithmCls.Parameters.model_fields)
        self.assertFalse(widget.param_root.child('targetEdgeLength').opts['enabled'])
        widget.param_root.child('adaptive_tessellation').setValue(False)
        self.assertTrue(widget.param_root.child('targetEdgeLength').opts['enabled'])

    def test_waypoint_reduction_retains_curvature_and_reduces_flat_regions(self):
        x=np.linspace(0,15,601);flat=np.column_stack((x,x*0,x*0));curved=flat.copy();curved[:,1]=.3*np.sin(x*3)
        normal=np.tile([0.,1.,0.],(len(x),1));options=dict(max_spacing=1.5,chord_error=.005,normal_degrees=2.)
        a,_=select(flat,normal,np.ones(len(x)),np.repeat('model',len(x)),[],**options)
        b,_=select(curved,normal,np.ones(len(x)),np.repeat('model',len(x)),[],**options)
        self.assertLess(len(a),len(x)//10);self.assertGreater(len(b),len(a)*2)
        self.assertEqual((b[0],b[-1]),(0,len(curved)-1))
        for begin,end in zip(b[:-1],b[1:]):
            segment=curved[end]-curved[begin];relative=curved[begin:end+1]-curved[begin]
            projection=np.clip(relative@segment/(segment@segment),0,1)
            self.assertLessEqual(np.linalg.norm(relative-projection[:,None]*segment,axis=1).max(),.005+1e-10)
