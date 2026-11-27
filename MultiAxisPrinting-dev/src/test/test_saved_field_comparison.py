"""Common-cell comparisons must not project stresses or compare different geometry."""
import base64,json,os,sys,unittest,urllib.request,urllib.error
from pathlib import Path
from uuid import uuid4
import numpy as np
import pyvista as pv
from course_reporting.field_comparison import compare_fields,read_upload,compare_uploads
from course_reporting.field_comparison_server import FieldComparisonServer

@unittest.skipUnless(os.environ.get('CLEANUP_JOB_DIR'),'Use tracked validation')
class SavedFieldComparisonTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(os.environ['CLEANUP_JOB_DIR'])/'fixtures'/uuid4().hex;self.root.mkdir(parents=True)
        self.source=pv.ImageData(dimensions=(3,3,3)).cast_to_unstructured_grid().triangulate()
        self.source.cell_data['abs_max_principal_stress_direction']=np.tile([0.,0.,1.],(self.source.n_cells,1))
        self.source.cell_data['abs_max_principal_stress_signed']=np.arange(1,self.source.n_cells+1,dtype=float)
    def field(self,axis=0):
        f=self.source.copy();f['slicer_value']=np.asarray(f.points,dtype=float)[:,axis];return f
    def upload(self,mesh,name):
        path=self.root/(uuid4().hex+'.vtu');mesh.save(path)
        return dict(name=name,data=base64.b64encode(path.read_bytes()).decode())
    def test_analytic_errors_and_common_cell_count(self):
        result=compare_fields(self.source,[('x',self.field(0)),('z',self.field(2))],top_percent=20)
        self.assertAlmostEqual(result['results'][0]['mean_deg'],0)
        self.assertAlmostEqual(result['results'][1]['mean_deg'],90)
        self.assertEqual(len({r['cells'] for r in result['results']+[result['baseline']]}),1)
        self.assertEqual(sum(result['results'][0]['histogram_counts']),result['selection']['selected_cells'])
    def test_rigid_rotation_translation_invariance(self):
        f=self.field();rot=f.rotate_x(57,inplace=False).translate([10,30,-8],inplace=False)
        result=compare_fields(self.source,[('original',f),('posed',rot)])
        self.assertFalse(result['errors']);self.assertAlmostEqual(result['results'][0]['mean_deg'],result['results'][1]['mean_deg'],places=5)
    def test_scaled_or_changed_topology_is_rejected(self):
        scaled=self.field().scale(2,inplace=False)
        result=compare_fields(self.source,[('scaled',scaled),('subset',self.field().extract_cells([0]))])
        self.assertEqual(len(result['errors']),2);self.assertFalse(result['results'])
    def test_invalid_gradient_not_dropped_from_selected_cells(self):
        f=self.field();f['slicer_value']=np.zeros(f.n_points)
        result=compare_fields(self.source,[('constant',f),('valid',self.field())])
        self.assertEqual(len(result['errors']),1);self.assertEqual(result['results'][0]['cells'],self.source.n_cells)
    def test_compression_selection_ties_and_missing_stress(self):
        self.source.cell_data['abs_max_principal_stress_signed']=-np.ones(self.source.n_cells)
        result=compare_fields(self.source,[('x',self.field())],region='compressive',top_percent=10)
        self.assertEqual(result['selection']['selected_cells'],self.source.n_cells)
        with self.assertRaises(ValueError):compare_fields(self.source,[('x',self.field())],region='tensile')
        with self.assertRaises(ValueError):compare_fields(self.source,[('x',self.field())],direction_name='missing')
    def test_uploads_roundtrip_and_field_labels_are_not_identification(self):
        payload=dict(source=self.upload(self.source,'source'),fields=[self.upload(self.field(),'anything')])
        result=compare_uploads(payload)
        self.assertFalse(result['errors']);self.assertEqual(result['results'][0]['label'],'anything')
    def test_local_http_transport_and_wrong_token_host(self):
        server=FieldComparisonServer();self.addCleanup(server.close)
        url,token=server.url.split('#token=')
        self.assertIn(b'Compare saved scalar fields',urllib.request.urlopen(url).read())
        payload=dict(source=self.upload(self.source,'source'),fields=[self.upload(self.field(),'x')])
        request=urllib.request.Request(url+'api/compare',data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
        result=json.load(urllib.request.urlopen(request));self.assertAlmostEqual(result['results'][0]['mean_deg'],0)
        request.headers['Authorization']='Bearer wrong'
        with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
        self.assertEqual(error.exception.code,403)
    def test_menu_exists_and_uses_local_service(self):
        from components.mainWindow import MainWindow
        from PyQt5.QtWidgets import QMainWindow,QMenuBar
        class Window(QMainWindow):
            initToolMenu=MainWindow.initToolMenu
            def showToolGeometry(self):pass
            def showFieldComparison(self):pass
        w=Window();self.addCleanup(w.close);w.menu_bar=QMenuBar(w);w.initToolMenu()
        self.assertIn('Compare saved scalar fields',w.field_comparison_action.text())
    def test_course_pages_share_service_and_reject_path_traversal(self):
        server=FieldComparisonServer();self.addCleanup(server.close)
        page=urllib.request.urlopen(server.course_url).read().decode('utf8')
        self.assertIn('map-local-token',page)
        self.assertIn('Compare saved fields',page)
        base=server.course_url.rsplit('/',1)[0]
        self.assertIn('COURSE_LESSONS',urllib.request.urlopen(base+'/lessons.js').read().decode('utf8'))
        self.assertIn('map-local-token',urllib.request.urlopen(base+'/field-comparison.html').read().decode('utf8'))
        with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(base+'/%2e%2e/%2e%2e/AGENT_CONTEXT.md')
        self.assertEqual(error.exception.code,404)
    def test_saved_mesh_and_archive_responses_are_downloads(self):
        server=FieldComparisonServer();self.addCleanup(server.close)
        base=server.course_url.rsplit('/',1)[0]
        for name in ('A_half_FEA.vtu','A_half_FEA.vtu.zip'):
            with urllib.request.urlopen(base+'/lesson-assets/'+name) as response:
                self.assertEqual(response.headers['Content-Type'],'application/octet-stream')
                self.assertEqual(response.headers['Content-Disposition'],f'attachment; filename="{name}"')
                payload=response.read()
                asset=Path(__file__).resolve().parents[3]/'course_reporting/web/lesson-assets'/name
                self.assertEqual(payload,asset.read_bytes())
