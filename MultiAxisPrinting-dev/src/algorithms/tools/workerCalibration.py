"""Run MAP's isolated CPU worker calibration without changing job geometry."""
from datetime import datetime
import json
from pathlib import Path
from typing import Literal
from uuid import uuid4
from pydantic import BaseModel,ConfigDict,Field
from algorithms.algorithmBase import AlgorithmBase
from algorithms.toolpathGeneration.projectedToolpaths import _BUNDLE,_JOBS,default_pipeline_python
from utils.projectedPipeline import run_cli
from utils.workerCalibration import CalibrationResult


class WorkerCalibration(AlgorithmBase):
    cooperativeCancellation=True

    class Parameters(BaseModel):
        model_config=ConfigDict(allow_inf_nan=False,validate_default=True)
        mode: Literal['Quick','Thorough']=Field(default='Quick',title='Workload',description='Quick uses 24 layers; Thorough uses 64. Both run repeated fresh-process comparisons and can take several minutes. Larger real models may have a different optimum.')
        maximum_processes: int=Field(default=8,ge=1,le=32,title='Maximum processes to test')
        reserve_cpus: int=Field(default=2,ge=0,title='Logical CPUs to leave available')
        repeats: int=Field(default=2,ge=2,le=5,title='Repeated runs per configuration')
        timeout: float=Field(default=180.,gt=0,title='Maximum seconds per trial')
        keep_artifacts: bool=Field(default=False,title='Keep benchmark geometry/path files')
        output_folder: Path=Field(default=_JOBS/'worker_calibration',title='Report folder',json_schema_extra={'fileMode':'Directory'})

    def run(self,params,**kwargs):
        job=params.output_folder.resolve()/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
        arguments=[job,'--mode',params.mode,'--maximum-processes',params.maximum_processes,
            '--reserve-cpus',params.reserve_cpus,'--repeats',params.repeats,'--timeout',params.timeout]
        if params.keep_artifacts:arguments.append('--keep-artifacts')
        self.progress_changed.emit(5)
        def progress(line):
            try:row=json.loads(line)
            except ValueError:return
            if isinstance(row,dict) and row.get('total',0)>0 and 'calibration_progress' in row:
                self.progress_changed.emit(min(99,5+int(94*row['calibration_progress']/row['total'])))
        run_cli(_BUNDLE,default_pipeline_python(),*arguments,entrypoint='calibration.py',label='Worker calibration',on_output=progress)
        self.progress_changed.emit(100)
        return CalibrationResult(job/'report.json')

    @classmethod
    def present_result(cls,widget,result):
        if not isinstance(result,CalibrationResult):return False
        from utils.workerCalibration import show_report
        show_report(widget,result);return True

    @classmethod
    def name(cls):return 'Worker Calibration'
    @classmethod
    def introduction(cls):return 'Benchmark existing MAP CPU kernels on an isolated representative batch. Inspect the measured report and optionally apply worker settings to future dialogs.'
    @classmethod
    def help(cls):return 'Run on AC power with other heavy jobs closed. No model selection is required. Repeats compare full invocation time, including process startup and file I/O; inconsistent or different-output configurations cannot supply a recommendation. Production Windows VTK safety limits are retained while independent support-BVH and libigl native budgets can still be compared. GPU training and surface-field planning are outside this calibration. Closing the running dialog cancels the benchmark process family.'
    @classmethod
    def inputMeshTypes(cls):return None
    @classmethod
    def inputFieldTypes(cls):return None
