"""GUI path loading must work when only the src directory is importable."""
from pathlib import Path
import os,subprocess,sys,tempfile,unittest
APP=Path(__file__).resolve().parents[3]


class ProjectedRuntimeLaunchTests(unittest.TestCase):
    def test_load_and_export_policies_from_a_separate_working_folder(self):
        program="""import sys,json
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,sys.argv[1])
assert not any(str(Path(p).resolve())==sys.argv[2] for p in sys.path if p)
from utils.projectedPipeline import load_toolpaths
from utils.projectedRuntime import check_height_outliers
root=Path.cwd()
np.savetxt(root/'0_0.txt',[[0,0,0,0,1,0,.2],[1,0,0,0,1,0,.2]])
(root/'batch_5axis.meta.json').write_text(json.dumps(dict(experimental=True,planning_approach='surface_field',layers=[dict(layer_main=0,layer_sub=0,output_path_file='0_0.txt')])))
paths=load_toolpaths(root)
assert len(paths)==1 and paths[0].n_lines==1
assert int(paths.field_data['machine_export_supported'][0])==0
try:
    check_height_outliers(dict(support_validation=dict(support_normal_over_limit_points=1)))
except ValueError:
    pass
else:
    raise AssertionError('The launch fix must preserve height guards')
print('outside-folder load and export policy passed')
"""
        with tempfile.TemporaryDirectory() as temp:
            script=Path(temp)/'launch_probe.py';script.write_text(program)
            env=os.environ.copy();env.pop('PYTHONPATH',None)
            result=subprocess.run([sys.executable,str(script),str(APP/'MultiAxisPrinting-dev/src'),str(APP)],
                cwd=temp,env=env,capture_output=True,text=True,timeout=90)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertIn('outside-folder load and export policy passed',result.stdout)


if __name__=='__main__':unittest.main()

