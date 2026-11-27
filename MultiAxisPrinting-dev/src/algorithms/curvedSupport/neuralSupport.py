"""Experimental neural support actions; numerical imports stay in the worker."""
from pathlib import Path
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field
from algorithms.algorithmBase import AlgorithmBase
from utils.curvedSupport import JOBS,new_job,export_tetra,support_collision_mode
from utils.meshType import meshType


class OptimizeNeuralSupportField(AlgorithmBase):
    cooperativeCancellation=True
    class Parameters(BaseModel):
        model_config=ConfigDict(allow_inf_nan=False,validate_default=True)
        build_axis: Literal['z','y']=Field(default='z',title='Build axis')
        collision_mode: Literal['auto','fixed_axis','field_gradient']=Field(default='auto',title='Collision tool motion')
        collision_training: bool=Field(default=True,title='Optimize for collision',description='Off disables the loss and mining; final collision diagnostics still run.')
        tool_preset: Literal['From model','3.6 mm','4 mm','8 mm']=Field(default='From model',title='Collision head preset')
        custom_tool: Path=Field(default=Path(),title='Custom nominal tool JSON',json_schema_extra={'fileMode':'ExistingFile','nameFilter':'Tool JSON (*.json)'})
        spacing: float=Field(default=4.,gt=0,title='Domain grid (mm)',description='Used to prepare the shadow and reference extension. The optimized field itself is a neural network.')
        clearance: float=Field(default=.4,ge=0,title='Model–support gap (mm)')
        lateral_allowance: float=Field(default=6.,ge=0,title='Shadow allowance (mm)')
        rounds: int=Field(default=4,ge=1,title='Training rounds')
        steps_per_round: int=Field(default=400,ge=1,title='Adam steps per round')
        cpu_threads: int=Field(default=4,ge=1,title='CPU numerical threads')
        device: Literal['auto','cpu','cuda']=Field(default='auto',title='Training device')
        seed: int=Field(default=42,ge=0,title='Random seed')
        detach_model_collision: bool=Field(default=True,title='Detach model values in collision loss',description='Stops direct collision gradients through model values; shared network updates can still change them. Preservation remains differentiable.')
        model_value_weight: float=Field(default=1000.,gt=0,title='Model value preservation weight')
        model_gradient_weight: float=Field(default=20.,ge=0,title='Model gradient preservation weight')
        gradient_fit_weight: float=Field(default=1.,ge=0,title='Support gradient-fit weight')
        gradient_upper_weight: float=Field(default=.2,ge=0,title='Support gradient upper-bound weight')
        smoothness_weight: float=Field(default=.05,ge=0,title='Support Hessian weight')
        collision_weight: float=Field(default=200.,ge=0,title='Collision weight')
        learning_rate: float=Field(default=2e-4,gt=0,title='Training learning rate')
        round_decay: float=Field(default=.6,gt=0,le=1,title='Learning-rate multiplier per round')
        affine_steps: int=Field(default=500,ge=1,title='Initial extension-fit steps')
        initialization_steps: int=Field(default=1000,ge=1,title='Initial model-preservation steps')
        batch_size: int=Field(default=512,ge=1,title='Samples per model/support group')
        smooth_batch: int=Field(default=128,ge=1,title='Hessian samples per step')
        model_samples: int=Field(default=8192,ge=1,title='Interior model training pool')
        validation_samples: int=Field(default=8192,ge=1,title='Independent model sample pool')
        width: int=Field(default=64,ge=1,title='Network width')
        layers: int=Field(default=3,ge=1,title='Sine hidden layers')
        frequency: float=Field(default=5.,gt=0,title='SIREN frequency')
        anchor_spacing: float=Field(default=4.,gt=0,title='Model surface sample spacing (mm)')
        upward_length: float=Field(default=5.,gt=0,title='Reference upward-blend length (mm)')
        maximum_points: int=Field(default=100000,ge=100,title='Maximum domain points')
        maximum_model_samples: int=Field(default=200000,ge=100,title='Maximum collision model samples')
        output_folder: Path=Field(default=JOBS,title='Output folder',json_schema_extra={'fileMode':'Directory'})

    def run(self,params,**kwargs):
        from utils.neuralSupport import train_neural_support
        from utils.toolGeometry import support_tool_path
        from utils.bambuExport import read_export_path
        source=kwargs['mesh'].pv_mesh;mode=support_collision_mode(params.collision_mode,source)
        tool=support_tool_path(dict(params.model_dump(),collision_mode=mode),source)
        job=new_job(params.output_folder);inputs=export_tetra(source,kwargs['field_name'],params.build_axis,job)
        inputs['tool']=str(tool.resolve())
        if 'generator_axes' in source.field_data:inputs['model_generator_axes']=int(source.field_data['generator_axes'][0])
        for name in ('five_axis_field_job','three_axis_field_job'):
            if name in source.field_data:inputs['model_field_provenance']=str(read_export_path(source,name));break
        settings=params.model_dump(exclude={'build_axis','tool_preset','custom_tool','output_folder'})
        settings.update(collision_mode=mode,display_axis=params.build_axis)
        self.progress_changed.emit(5)
        result=train_neural_support(dict(input=inputs,settings=settings),job)
        self.progress_changed.emit(100);return result

    @classmethod
    def name(cls):return 'Optimize Neural Support Field (Experimental)'
    @classmethod
    def introduction(cls):return 'Train one neural field across model and support with soft model preservation. Produces a checkpoint, drift/collision diagnostics and previews; not yet a grid-router input.'
    @classmethod
    def help(cls):
        return ('Select the original tetrahedral model and slicing scalar. The unified SIREN learns model values/gradients while optimizing support regularity and optional collision ordering. Detaching model collision values does not freeze model predictions; inspect the independent drift report. Defaults reproduce the stronger-preservation prototype recipe, not a production acceptance threshold. Auto reads tool-motion provenance and From model uses its saved nominal tool. Fixed or gradient-following checks use the actual selected nominal geometry. Outputs include direct-query checkpoint, sampled model/support previews, settings and diagnostics. Model preview contours are P1 approximations of vertex samples, not direct neural slicing. The production tree/router and shared-layer adapters still require the grid method; these previews are explicitly blocked there. Original model files and existing grid jobs remain unchanged. Load Neural Support Field reopens a completed prototype without training. No collision-free or physical-print certification is implied.')
    @classmethod
    def inputMeshTypes(cls):return [meshType.TETRA]
    @classmethod
    def inputFieldTypes(cls):return 'point_scalar'


class LoadNeuralSupportField(AlgorithmBase):
    class Parameters(BaseModel):
        folder: Path=Field(default=Path(),title='Completed neural support job',json_schema_extra={'fileMode':'Directory'})
    def run(self,params,**kwargs):
        from utils.neuralSupport import load_neural_support
        return load_neural_support(params.folder)
    @classmethod
    def name(cls):return 'Load Neural Support Field (Experimental)'
    @classmethod
    def introduction(cls):return 'Reopen a completed neural prototype and its previews without retraining. The saved build frame is restored automatically.'
    @classmethod
    def help(cls):return OptimizeNeuralSupportField.help()
