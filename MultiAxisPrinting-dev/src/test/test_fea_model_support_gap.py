"""A layer job's clearance must also drive the contact-height correction."""
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from workspace_fixture import legacy_workspace
ROOT=legacy_workspace('fea_print_job.py')
PACKAGE=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('fea_gap_driver',ROOT/'model_screening/fea_print_job.py')
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
sys.path.insert(0,str(ROOT/'model_screening'))


class GapTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.temp.cleanup)
        self.job=Path(self.temp.name).resolve()

    def record_gap(self,gap):
        driver.save(self.job/'job_config.json',dict(model_support_gap_mm=gap))
        driver.save(self.job/'print_job.json',dict(contact_gap_mm=gap,side_gap_mm=gap))

    def test_legacy_job_keeps_point_three(self):
        self.assertEqual(driver.model_support_gap(self.job),.3)

    def test_inconsistent_metadata_is_rejected(self):
        self.record_gap(.4)
        driver.save(self.job/'print_job.json',dict(contact_gap_mm=.3))
        with self.assertRaisesRegex(ValueError,'disagree'):driver.model_support_gap(self.job)

    def test_invalid_saved_gap_is_rejected(self):
        for gap in (-.1,float('nan'),float('inf')):
            self.record_gap(gap)
            with self.assertRaisesRegex(ValueError,'Invalid'):driver.model_support_gap(self.job)

    def test_new_paths_use_the_layers_gap(self):
        self.record_gap(.4)
        (self.job/'paired').mkdir();driver.save(self.job/'paired/compatible_export.json',{})
        args=SimpleNamespace(job=self.job,resume=False,workers=10,height_query_threads=2)
        with patch.object(driver.subprocess,'run'),redirect_stdout(StringIO()):driver.paths(args)
        saved=driver.read(self.job/'paths/config.json')
        self.assertEqual(saved['heights_3axis']['contact_support_height']['gap'],.4)
        self.assertTrue(saved['heights_3axis']['contact_support_height']['enabled'])
        # An interrupted run cannot silently reuse a different height correction.
        saved['heights_3axis']['contact_support_height']['gap']=.3
        driver.save(self.job/'paths/config.json',saved);args.resume=True
        with patch.object(driver.subprocess,'run') as launch:
            with self.assertRaisesRegex(ValueError,'differs'):driver.paths(args)
            launch.assert_not_called()

    def test_layer_job_records_gap_without_rewriting_field_provenance(self):
        import time_tree_to_layers as timed
        source=self.job/'source';source.mkdir()
        driver.save(source/'job_config.json',dict(input_protocol=dict(model_gap_mm=.3)))
        driver.save(source/'tree_source.json',dict(folder='saved_tree'))
        target=self.job/'new_job'
        args=SimpleNamespace(job=target,workers=10,platform_cap=8.,model_support_gap=.4)
        with patch.object(driver,'SOURCE',source),patch.object(driver,'check'), \
             patch.object(timed,'stream_stage') as launch,redirect_stdout(StringIO()):
            driver.layers(args)
        saved=driver.read(target/'job_config.json')
        self.assertEqual(saved['model_support_gap_mm'],.4)
        self.assertEqual(saved['input_protocol']['model_gap_mm'],.3)
        self.assertEqual(driver.model_support_gap(target),.4)
        self.assertEqual([c.args[1] for c in launch.call_args_list],['layers','export'])

    def test_geometry_and_accelerator_apply_the_requested_uniform_gap(self):
        import numpy as np
        import pyvista as pv
        import generate_widened_support_layers as base
        from exact_support_bvh import ExactSupportBVH
        # A vertical sweep crosses a model cube. Its surviving solid must be
        # trimmed at distance 0.4, using the same accelerated route as production.
        model=pv.Cube(bounds=(-1,1,2,4,-1,1)).triangulate()
        rows=np.array([[0,0,0,0,6,0,2,2,0]],dtype=float)
        with patch.object(base,'load_skeleton',return_value=(None,dict(seed_count=1))), \
             patch.object(base,'sweep_rows',return_value=(rows,np.array([[0,1,0]]),np.empty((0,3)),{})), \
             patch.object(base.pv,'read',return_value=model):
            shape,_,_=base.geometry(dict(mesh='unused'),geometry_threads=1,model_support_gap=.4)
        self.assertEqual((shape.side_gap,shape.contact_gap),(.4,.4))
        bvh=ExactSupportBVH(shape,threads=1)
        try:
            points=np.array([[1.35,3,0],[1.45,3,0]])
            values=bvh.evaluate(points)
            self.assertAlmostEqual(values[0],.05,places=6)
            # Outside the clearance band the accelerator may return the sweep
            # distance directly; the zero set/sign, not its magnitude, matters.
            self.assertLess(values[1],0.)
            np.testing.assert_allclose(values,shape.evaluate(points),atol=1e-6)
        finally:bvh.close()


if __name__=='__main__':unittest.main()
