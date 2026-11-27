"""Experimental joint layer and path optimization using the MAP backend."""
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

from algorithms.algorithmBase import AlgorithmBase
from utils.meshType import meshType
from utils.multiAxisField import default_python
from utils.jointPathBeta import JOBS, prepare_job, run_job, load_result


def advanced(default, title, **limits):
    return Field(default=default, title=title, json_schema_extra={'advanced': True}, **limits)


class JointLayerPathBeta(AlgorithmBase):
    cooperativeCancellation = True
    qualifiedFieldNames = True

    class Parameters(BaseModel):
        model_config = ConfigDict(allow_inf_nan=False, extra='forbid')
        action: Literal['Train and load beta result', 'Prepare job only'] = 'Train and load beta result'
        initializer_mode: Literal['Build planar', 'Load saved'] = Field(default='Build planar', title='Layer-field initialization')
        initializer_checkpoint: Path = Field(default=Path(), title='Saved initializer / field',
            description='Used with Load saved. Requires a MultiAxisFieldGenerator checkpoint with matching normalization; its stored network size/frequency are preserved.',
            json_schema_extra={'fileMode': 'ExistingFile', 'nameFilter': 'PyTorch checkpoint (*.pt)'})
        up_axis: Literal['z', 'y', 'x'] = Field(default='z', title='Planar initial direction', description='Initialization only: the joint layer field can subsequently bend and rotate.')
        epochs: int = Field(default=180, ge=1, title='Training epochs')
        stress_region: Literal['tensile', 'compressive', 'all'] = Field(default='tensile', title='Stress region')
        stress_top_percent: float = Field(default=100., gt=0, le=100, title='Align top stress (%)')
        device: Literal['auto', 'cuda', 'cpu'] = Field(default='auto', title='Compute device')
        preview_layers: int = Field(default=40, ge=1, le=500, title='Preview scalar levels', description='Even scalar samples for inspection; these are not a physical layer-height schedule.')
        preview_path_contours: int = Field(default=40, ge=1, le=1000, title='CCF contour levels per layer (preview)', description='Intersect each layer f=c with path-field contours g=d. Scalar contour count, not physical bead spacing; no walls, bead heights, extrusion or machine planning.')
        stress_delay: int = Field(default=5, ge=0, title='Path stress delay (epochs)')
        stress_ramp: int = Field(default=15, ge=0, title='Path stress ramp (epochs)')
        joint_start: int = Field(default=20, ge=0, title='Keep layer field fixed for N epochs')
        curvature_delay: int = Field(default=30, ge=0, title='Geodesic ramp starts after epoch')
        curvature_ramp: int = Field(default=90, ge=0, title='Geodesic ramp duration (epochs)')
        path_cross_weight: float = Field(default=10., ge=0, title='Path stress cross-product weight', description='Uses the unnormalized path tangent, as in the tested Neural3DP formulation.')
        path_dot_weight: float = Field(default=10., ge=0, title='Path stress dot-product weight', description='Uses the unnormalized path-field gradient. Together with cross loss, this couples direction fitting and gradient magnitude.')
        layer_stress_weight: float = Field(default=10., ge=0, title='Layer stress weight')
        geodesic_weight: float = Field(default=1., ge=0, title='Final geodesic curvature weight')
        geodesic_radius_mm: float = Field(default=5., gt=0, title='Path geodesic radius (mm)', description='Soft excess-curvature threshold; low-gradient extremes are reported rather than certified away.')
        geodesic_initial_weight: float = advanced(.001, 'Initial geodesic weight', ge=0)
        path_spacing_weight: float = advanced(2., 'Path gradient / spacing weight', ge=0)
        layer_learning_rate: float = Field(default=1e-6, gt=0, title='Layer learning rate', json_schema_extra={'advanced': True, 'decimals': 8, 'step': 1e-6, 'minStep': 1e-8})
        path_learning_rate: float = Field(default=5e-5, gt=0, title='Path learning rate', json_schema_extra={'advanced': True, 'decimals': 8, 'step': 1e-6, 'minStep': 1e-8})
        decay_every: int = advanced(150, 'Learning-rate decay every N epochs (0 off)', ge=0)
        decay_factor: float = advanced(.4, 'Learning-rate decay factor', gt=0, le=1)
        stress_samples: int = advanced(14000, 'Fixed stress FPS training pool', ge=8)
        holdout_samples: int = advanced(3000, 'Held-out stress samples', ge=1)
        batch_size: int = advanced(512, 'Training batch size', ge=1)
        network_width: int = advanced(128, 'Layer network width', ge=8)
        network_layers: int = advanced(10, 'Layer hidden layers', ge=1)
        frequency_coefficient: float = advanced(.1, 'Layer frequency coefficient (times model half-extent)', gt=0)
        initializer_steps: int = advanced(1000, 'Planar initializer fitting steps', ge=1)
        path_width: int = advanced(128, 'Path network width', ge=8)
        path_layers: int = advanced(15, 'Path hidden layers', ge=1)
        path_frequency: float = advanced(10., 'Path hidden-layer frequency', gt=0)
        path_initial_frequency: float = advanced(7., 'Path first-layer frequency', gt=0)
        variation_weight: float = advanced(2., 'Layer gradient variation weight', ge=0)
        small_gradient_weight: float = advanced(1., 'Layer small-gradient penalty', ge=0)
        layer_curvature_weight: float = advanced(.2, 'Layer curvature weight', ge=0)
        layer_curvature_radius_mm: float = advanced(35., 'Layer curvature radius (mm)', gt=0)
        gradient_clip: float = advanced(5., 'Maximum parameter gradient norm', gt=0)
        stress_threshold: float = advanced(0., 'Minimum absolute selected stress', ge=0)
        native_threads: int = advanced(4, 'CPU native threads', ge=1)
        python_executable: Path = Field(default_factory=default_python, title='Worker Python', json_schema_extra={'advanced': True})
        output_folder: Path = Field(default=JOBS, title='Job output folder', json_schema_extra={'advanced': True, 'fileMode': 'Directory'})

    def run(self, params, **kwargs):
        folder = prepare_job(kwargs['mesh'].pv_mesh, kwargs.get('field_name'), params)
        self.progress_changed.emit(5)
        print(f'[Joint beta] Job: {folder/"joint_job.json"}', flush=True)
        if params.action == 'Prepare job only':
            return None
        result = run_job(folder, params, self.progress_changed.emit)
        self.progress_changed.emit(100)
        return result

    @classmethod
    def name(cls):
        return 'Joint Layer and Path Fields (Beta)'

    @classmethod
    def introduction(cls):
        return 'Beta: optimize layer and path neural fields jointly for stress alignment, then preview their intersecting contours.'

    @classmethod
    def help(cls):
        return ('Select the tetrahedral FEA model and an original principal-stress vector. '
                'The MAP backend learns f for layers and g for paths; their cross-gradient defines path tangents. '
                'Defaults reproduce the delayed T-bracket beta recipe: planar initialization, layer 128x10, path 128x15, '
                'five path warm-up epochs, stress ramp through epoch 20, joint refinement from epoch 21, '
                'and geodesic ramp from epoch 30 to 120. Z is an initialization only; no source anchor is applied. '
                'FPS selects original stress rows once after a separate holdout split; no target interpolation. '
                'This beta regularizes the selected stress locations and omits collision/support objectives. '
                'It returns a mesh with slicer_value and neural_path_value, plus layer and CCF path inspection previews. '
                'CCF curves are intersections f=c and g=d, distinct from the standard contour/infill toolpath planners. '
                'Preview levels are evenly spaced scalars, not a manufactured layer-height schedule. '
                'Preview paths have no bead heights, perimeter planning, extrusion or machine checks; machine export is blocked. '
                'All final checkpoints, progress, held-out metrics and loss-gradient diagnostics remain in the job folder. '
                'The backend is provided by https://github.com/neelotpal-d/MAP.')

    @classmethod
    def suffix(cls):
        return 'joint_beta'

    @classmethod
    def inputMeshTypes(cls):
        return meshType.TETRA

    @classmethod
    def inputFieldTypes(cls):
        return ['cell_vector', 'point_vector']


class LoadJointLayerPathBeta(AlgorithmBase):
    class Parameters(BaseModel):
        job: Path = Field(default=Path(), title='Saved joint_job.json', json_schema_extra={'fileMode': 'ExistingFile', 'nameFilter': 'Joint beta job (joint_job.json)'})

    def run(self, params, **kwargs):
        return load_result(params.job)

    @classmethod
    def name(cls):
        return 'Open Joint Layer and Path Beta Result'

    @classmethod
    def introduction(cls):
        return 'Reopen a completed joint layer/path beta result without retraining.'

    @classmethod
    def help(cls):
        return 'Choose joint_job.json from a completed beta job to reload its scalar fields and inspection previews.'

    @classmethod
    def suffix(cls):
        return 'joint_beta'

    @classmethod
    def inputMeshTypes(cls):
        return None

    @classmethod
    def inputFieldTypes(cls):
        return None
