"""Loss reporting must preserve numeric meaning, files, and diagnostic exports."""
import csv,json,os,sys,unittest,zipfile
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch
import torch

PACKAGE=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(PACKAGE/'MultiAxisPrinting-dev/scripts'),str(PACKAGE/'ThreeAxisCollisionGenerator/runtime')]
from optimization_reports import read_epochs,write_report,annotations,active_names,report_job,json_for_html
from trainingMetrics import EpochLossAccumulator,NAMES

@unittest.skipUnless(os.environ.get('CLEANUP_JOB_DIR'),'Use tracked loss-report validation')
class OptimizationReportTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(os.environ['CLEANUP_JOB_DIR'])/'fixtures'/uuid4().hex;self.root.mkdir(parents=True)
    def log(self,rows):
        path=self.root/'metrics.jsonl';path.write_text('\n'.join(json.dumps(row) for row in rows)+'\n');return path
    def rows(self):
        return [dict(event='train',epoch=e,total=.4+e*.01,learning_rate_used=.001 if e<3 else .0005,
            raw=dict(stress=.2/e,support_free=.1/e,collision=.0001/e,curvature=.02/e,disabled=10.),
            weights=dict(stress=2.,support_free=1.,collision=0. if e==1 else 1000.,curvature=.1,disabled=0.),
            weighted=dict(stress=.4/e,support_free=.1/e,collision=0. if e==1 else .1/e,curvature=.002/e,disabled=0.)) for e in range(1,5)]
    def test_report_csv_raw_weighted_controls_and_png(self):
        path=self.log(self.rows());before=path.read_bytes();result=write_report(path,self.root/'optimization')
        self.assertEqual(path.read_bytes(),before)
        self.assertTrue(Path(result['png']).read_bytes().startswith(b'\x89PNG'))
        with Path(result['csv']).open(newline='') as stream:rows=list(csv.DictReader(stream))
        self.assertAlmostEqual(float(rows[1]['raw.stress']),.1)
        self.assertAlmostEqual(float(rows[1]['weighted.stress']),.2)
        self.assertNotIn('raw.disabled',rows[0])
        page=Path(result['report']).read_text();self.assertIn('type="checkbox"',page)
        self.assertIn('Raw selected losses',page);self.assertIn('Weighted contributions',page)
        self.assertTrue(any('weight' in m['label'] for m in annotations(read_epochs(path)[0])))
        self.assertTrue(any('Learning rate' in m['label'] for m in annotations(read_epochs(path)[0])))
    def test_resets_and_missing_values_are_not_joined_or_invented(self):
        rows=self.rows();rows.append(dict(rows[0],epoch=1,total=float('nan')))
        path=self.log(rows)
        with path.open('a') as stream:stream.write('{incomplete')
        parsed,notes=read_epochs(path)
        self.assertEqual([r['segment'] for r in parsed],[0,0,0,0,1]);self.assertIsNone(parsed[-1]['total'])
        self.assertTrue(notes)
    def test_legacy_five_axis_weights_use_the_saved_configuration(self):
        (self.root/'config.json').write_text(json.dumps(dict(stress_weight=3,support_weight=.5)))
        rows,notes=read_epochs(self.log([dict(event='train',epoch=1,total=.8,stress=.2,support=.4)]))
        self.assertAlmostEqual(rows[0]['weighted']['stress'],.6);self.assertAlmostEqual(rows[0]['weighted']['support'],.2)
        self.assertTrue(notes);self.assertNotIn('anchor',rows[0]['raw'])
    def test_accumulator_detaches_and_stress_is_not_weighted_twice(self):
        x=torch.tensor(2.,requires_grad=True);terms={name:x*x for name in NAMES};terms['stress']=3*x*x
        rng=torch.random.get_rng_state().clone();acc=EpochLossAccumulator();acc.add(terms);acc.add(terms)
        self.assertFalse(acc.sums.requires_grad)
        weights={name:2. for name in NAMES};weights['stress']=3.
        row=acc.record(1,116.,weights,.001)
        self.assertEqual(row['raw']['stress'],4.);self.assertEqual(row['weighted']['stress'],12.)
        self.assertAlmostEqual(sum(row['weighted'].values()),116.)
        terms['stress'].backward();self.assertEqual(x.grad.item(),12.)
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
    def test_plotting_failure_remains_a_warning(self):
        (self.root/'bridge.json').write_text(json.dumps(dict(run_directory='run')))
        run=self.root/'run';run.mkdir();checkpoint=run/'field.pt'
        (run/'training_metrics.jsonl').write_text(json.dumps(self.rows()[0])+'\n')
        (run/'pipeline_manifest.json').write_text(json.dumps(dict(paths=dict(output_checkpoint=str(checkpoint)))))
        with patch('optimization_reports.write_report',side_effect=OSError('test permission')):
            self.assertIsNone(report_job(self.root,3))
    def test_embedded_plot_data_cannot_end_its_script_element(self):
        data={'label':'</script><input>&'};encoded=json_for_html(data)
        self.assertNotIn('<',encoded);self.assertNotIn('&',encoded)
        self.assertEqual(json.loads(encoded),data)
    def test_single_epoch_and_one_element_losses_are_supported(self):
        terms={name:torch.tensor([2.]) for name in NAMES};acc=EpochLossAccumulator();acc.add(terms)
        row=acc.record(1,28.,dict.fromkeys(NAMES,1.),.001)
        result=write_report(self.log([row]),self.root/'single')
        self.assertEqual(result['epochs'],1)
        self.assertIn("make(svg,'circle'",Path(result['report']).read_text())
    def test_legacy_post_scheduler_lr_is_not_labeled_as_used(self):
        row=self.rows()[0];row.pop('learning_rate_used');row['learning_rate']=.00001
        rows,notes=read_epochs(self.log([row]))
        self.assertIsNone(rows[0]['learning_rate']);self.assertTrue(any('post-scheduler' in n for n in notes))
    def test_saved_run_report_contains_only_named_plot_artifacts(self):
        from utils import runHistory
        output=self.root/'optimization';write_report(self.log(self.rows()),output)
        (self.root/'large_geometry.png').write_bytes(b'geometry');(self.root/'model.obj').write_text('mesh')
        row=dict(state='completed',label='Test optimization',roots={str(self.root):[]})
        archive=runHistory.export_report(row,self.root.parent/(uuid4().hex+'.zip'))
        with zipfile.ZipFile(archive) as z:
            names=z.namelist();self.assertTrue(any(n.endswith('optimization/losses.csv') for n in names))
            self.assertTrue(any(n.endswith('optimization/losses.png') for n in names))
            self.assertFalse(any(n.endswith(('model.obj','large_geometry.png')) for n in names))
    def test_run_report_names_the_graph_link_clearly(self):
        from types import SimpleNamespace
        from utils import runHistory
        plots=self.root/'optimization';plots.mkdir();(plots/'report.html').write_text('plots')
        row=dict(state='completed',label='Optimization',started_utc='test',roots={str(self.root):[]})
        run=SimpleNamespace(root=self.root,row=row,report=self.root/'report.html',settings={})
        runHistory.Run._report(run)
        self.assertIn('Optimization loss plots',run.report.read_text())

if __name__=='__main__':unittest.main()
