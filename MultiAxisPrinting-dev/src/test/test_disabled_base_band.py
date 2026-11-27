"""Nonpositive bands disable the region, not just one base-loss weight."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
import torch
import numpy as np
import pyvista as pv

SRC=Path(__file__).resolve().parents[1]
PRODUCT=SRC.parent.parent
sys.path[:0]=[str(SRC),str(PRODUCT/'MultiAxisFieldGenerator/runtime'),str(PRODUCT/'ThreeAxisCollisionGenerator/runtime')]
from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField
from algorithms.neuralSlicing.fiveAxisStressField import FiveAxisStressField
from utils.lossPresets import effective_parameters,recipe_values
from utils.multiAxisField import constraint_region_surface,base_band_mm
from run_model import prepare_data,surface_losses

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class DisabledBaseBandTests(unittest.TestCase):
    def test_effective_weights_zero_without_erasing_configured_weights(self):
        for cls,axis in ((ThreeAxisNeuralField,3),(FiveAxisStressField,5)):
            for band in (0.,-2.,1.):
                p=cls.Parameters(base_band_mm=band,base_alignment_loss=True,base_alignment_weight=5.,
                    **(dict(base_anchor_loss=True,base_anchor_weight=.2,support_on_base=False) if axis==5 else {}))
                e=effective_parameters(p,axis)
                self.assertEqual(e.base_band_mm,max(0.,band))
                self.assertEqual(e.base_alignment_weight,5. if band>0 else 0.)
                self.assertEqual(p.base_alignment_weight,5.)
                if axis==5:
                    self.assertEqual(e.base_anchor_weight,.2 if band>0 else 0.)
                    self.assertEqual(e.support_on_base,band<=0)
                    self.assertEqual(base_band_mm([100,200,300],p),max(0.,band))
        self.assertEqual(recipe_values(5,'Support-friendly')['base_band_mm'],2.)

    def test_preview_and_five_axis_data_have_no_base_and_keep_bottom_surface(self):
        mesh=pv.Box(bounds=(0,4,0,4,0,4)).triangulate()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);mesh.save(root/'cube.obj')
            for i,band in enumerate((0.,-1.,.25)):
                p=FiveAxisStressField.Parameters(base_band_mm=band,up_axis='z')
                _,base,outside,resolved=constraint_region_surface(mesh,p)
                self.assertEqual(len(base),2 if band>0 else 0)
                self.assertEqual(len(outside),10 if band>0 else 12)
                out=root/str(i);out.mkdir()
                data,meta=prepare_data(root/'cube.obj',1.,42,4,'cpu',out,
                    up_axis='z',base_band_mm=band,support_on_base=False)
                self.assertEqual(len(data['base']),2 if band>0 else 0)
                self.assertEqual(meta['surface_train_faces']+meta['surface_validation_faces'],10 if band>0 else 12)
                if band<=0:
                    class Plane(torch.nn.Module):
                        def forward(self,x,compute_grads=True):
                            return dict(scalars=x[:,2:3],grads=x*0+x.new_tensor([0,0,1]))
                    # Full-pass mode supplies a dummy base index when the loss is off.
                    result=surface_losses(Plane(),data,4,135.,base_indices=torch.tensor([0]),
                        compute_base=True,compute_anchor=True)
                    self.assertEqual(result[1].item(),0.)
                    self.assertEqual(result[2].item(),0.)
                    self.assertTrue(torch.isfinite(result[0]))

    def test_three_axis_selection_and_resampling_cannot_reintroduce_base(self):
        runtime=PRODUCT/'ThreeAxisCollisionGenerator/runtime'
        module=load('disabled_base_convex',runtime/'experiments/convex_hard_collision/convex_surface_quality.py')
        pipeline=load('disabled_base_pipeline',runtime/'runBandedSurfaceQualityPipeline.py')
        mesh=pv.Box(bounds=(0,4,0,4,0,4)).triangulate()
        up=np.array([0.,0.,1.])
        for band in (0.,-2.,.25):
            points,targets=module.compute_base_constraints(mesh,up,band,1.)
            self.assertEqual(len(points),4 if band>0 else 0)
            points,targets=pipeline.resample_base_constraints(mesh,points,targets,up,band,40.,1.,
                SimpleNamespace(surface_sample_density=0.,base_sample_density=None))
            self.assertEqual(len(points),4 if band>0 else 0)
            support,_=module.compute_support_free_surface_constraints(mesh,up,band)
            self.assertEqual(len(support),4 if band>0 else 8)


if __name__=='__main__':unittest.main()
