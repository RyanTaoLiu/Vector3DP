"""CPU reload and NumPy-1-compatible contour refinement regression."""
from pathlib import Path
import subprocess
import sys
import unittest

RUNTIME=Path(__file__).resolve().parents[3]/'ThreeAxisCollisionGenerator/runtime'


class PortableFieldRuntimeTests(unittest.TestCase):
    def test_cpu_sdf_checkpoint_reload_uses_requested_device(self):
        code = """
import sys,tempfile
from pathlib import Path
from unittest.mock import patch
import torch
sys.path.insert(0,sys.argv[1])
import sdfField
with tempfile.TemporaryDirectory(dir=sys.argv[2]) as folder:
 source=sdfField.sdfModel(device='cpu')
 checkpoint=Path(folder)/'sdf.pt'
 torch.save({'model_state_dict':source.model.state_dict()},checkpoint)
 original=torch.load
 with patch.object(torch,'load',wraps=original) as load:
  restored=sdfField.sdfModel(device='cpu',model_load_path=str(checkpoint))
  assert load.call_args.kwargs['map_location']=='cpu'
 for a,b in zip(source.model.parameters(),restored.model.parameters()):
  assert b.device.type=='cpu' and torch.equal(a,b)
print('CPU SDF reload passed')
"""
        run=subprocess.run([sys.executable,'-B','-c',code,str(RUNTIME),str(Path(__file__).parent)],
                           capture_output=True,text=True,timeout=90)
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)

    def test_refinement_uses_numpy_126_supported_vector_norm(self):
        sys.path.insert(0,str(RUNTIME))
        import exportIsoSurfaces as module
        import numpy as np
        import pyvista as pv
        from unittest.mock import patch
        mesh=pv.Plane(i_resolution=1,j_resolution=1)
        def values(net,points,*args):
            return points[:,2],np.tile([0.,0.,1.],(len(points),1))
        with patch.object(module,'evaluate_neural_values_and_world_gradients',side_effect=values):
            result,_,_=module.project_surface_to_neural_iso(mesh,.1,None,np.zeros(3),
                np.ones(3),'cpu',16,1,1.)
        np.testing.assert_allclose(result.points[:,2],.1,atol=1e-7)


if __name__=='__main__':
    unittest.main()
