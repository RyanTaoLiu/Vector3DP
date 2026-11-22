"""Fixed-axis neural slicing using the standalone three-axis generator."""
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from algorithms.algorithmBase import AlgorithmBase
from utils.meshType import meshType
from utils.threeAxisField import JOBS, default_python, prepare_job, execute_job


class ThreeAxisNeuralField(AlgorithmBase):
    cooperativeCancellation = True
    qualifiedFieldNames = True
    optionalFieldSelection = True

    class Parameters(BaseModel):
        model_config = ConfigDict(allow_inf_nan=False)
        recipe: Literal['Custom / saved settings', 'Strength', 'Support-friendly', 'Combined', 'Surface quality'] = Field(default='Custom / saved settings', title='Recipe to apply', description='Select a recipe then press Apply selected recipe. Selecting Custom preserves all current values; editing a recipe marks it modified.')
        stress_loss: bool = Field(default=True, title='Stress alignment')
        support_loss: bool = Field(default=False, title='Support-friendly surfaces')
        surface_quality_loss: bool = Field(default=False, title='Preserve selected surface directions')
        surface_scalar_loss: bool = Field(default=True, title='Surface scalar consistency')
        spacing_loss: bool = Field(default=True, title='Layer-spacing regularization')
        surface_direction_weight: float = Field(default=100., ge=0, json_schema_extra={'advanced':True})
        curvature_loss: bool = Field(default=True, title='Limit layer curvature')
        base_alignment_loss: bool = Field(default=True, title='Base alignment', description='Enabled only when its Advanced weight is also positive.')

        @model_validator(mode='before')
        @classmethod
        def migrate_loss_switches(cls, values):
            if isinstance(values, dict):
                from utils.lossPresets import migrate_switches
                return migrate_switches(values, 3)
            return values

        action: Literal['Train and load field', 'Prepare job only'] = 'Train and load field'
        workflow: Literal['strength', 'support-free', 'surface-quality', 'combined'] = Field(default='strength', title='Legacy workflow (saved compatibility)', json_schema_extra={'advanced':True})
        python_executable: Path = Field(default_factory=default_python, title='Generator Python')
        device: Literal['auto', 'cuda', 'cpu'] = 'auto'
        epochs: int = Field(default=50, ge=1)
        batch_size: int = Field(default=500, ge=1)
        learning_rate: float = Field(default=1e-5, gt=0, json_schema_extra={'decimals':8, 'step':1e-6, 'minStep':1e-8})
        learning_rate_decay_every_epochs: int = Field(default=250, ge=0, title='Learning-rate decay every N epochs',
            description='Main field optimizer only. Zero keeps a constant learning rate. The existing backend default is 250 epochs, so shorter runs do not decay.')
        learning_rate_decay_factor: float = Field(default=.1, gt=0, le=1, title='Learning-rate decay factor',
            description='Main field optimizer only. Each decay multiplies its current learning rate by this factor; separate from the collision SDF schedule.',
            json_schema_extra={'decimals':4,'step':.1,'minStep':.001})
        input_spacing_mm: float = Field(default=2.5, gt=0, title='Interior sample spacing (mm)')
        max_input_points: int = Field(default=150000, ge=8, title='Interior sample cap',
            description='All retained interior points and all boundary curvature points are visited each epoch.')
        stress_weight: float = Field(default=1., ge=0)
        stress_region: Literal['Tensile', 'All signs'] = 'Tensile'
        signed_stress_field: str = Field(default='Auto', description='Matching signed principal scalar in the same association as the selected vector. Auto recognizes the built-in FEA fields. No interpolation.')
        stress_threshold: float = Field(default=0., ge=0, title='Tensile stress threshold')
        support_weight: float = Field(default=200., ge=0)
        support_angle_deg: float = Field(default=45., gt=0, lt=90, title='Allowed overhang (degrees)',
            description='Support-free and combined only; the package uses angle beyond 90 degrees.')
        surface_angle_deg: float = Field(default=40., gt=0, lt=90, title='Surface preservation angle (degrees)')
        curvature_weight: float = Field(default=.1, ge=0)
        curvature_radius_mm: float = Field(default=35., gt=0)
        base_band_mm: float = Field(default=1., title='Base band (mm)', description='Positive values select the base region. Zero or negative disables the base region and base constraints.')
        base_alignment_weight: float = Field(default=0., ge=0, description='Optional soft base-direction alignment. Zero matches the bundled strength preset; it does not guarantee a flat or connected start.')
        max_height_ratio: float = Field(default=2., ge=1, title='Layer spacing ratio target')
        scalar_consistency_mode: Literal['local-edge','group'] = Field(default='local-edge', title='Surface scalar consistency')
        local_edge_scalar_weight: float = Field(default=50., ge=0)
        surface_scalar_delay_epochs: int = Field(default=20, ge=0)
        training_seed: int = Field(default=42, ge=0)
        native_threads: int = Field(default=4, ge=1, title='Training CPU threads')
        network_layers: int = Field(default=10, ge=1)
        automatic_frequency: bool = Field(default=True, description='Use maximum model extent in mm / 20.')
        network_frequency: float = Field(default=7., gt=0, title='Manual SIREN frequency')
        initializer_mode: Literal['Build new','Load saved'] = Field(default='Build new',title='Initializer source')
        initializer_orientation: Literal['Stress-informed planar','Build axis planar'] = Field(default='Stress-informed planar',
            title='New initializer orientation',description='Choose the starting field from stress directions. Geometry-only workflows use a build-axis plane.')
        tool_alignment: Literal['Initializer normal','Fixed +Z'] = Field(default='Initializer normal',title='Fixed tool direction',
            description='Initializer normal aligns one constant tool frame to the initial plane before optimization. Results are posed together into printer +Z. Fixed +Z keeps the input build axis; global yaw is set separately.')
        initializer_checkpoint: Path = Field(default=Path(),title='Saved initializer (.pt)',json_schema_extra={'fileMode':'ExistingFile','nameFilter':'PyTorch checkpoint (*.pt)'})
        tool_yaw_degrees: float = Field(default=0., ge=-180, le=180, title='Initial global yaw θ (degrees)',
            description='Rotate the tool/platform frame about its fixed normal relative to the original part. Positive is right-hand rotation; printer export applies the opposite part yaw.')
        tool_yaw_policy: Literal['Fixed','Optimize at intervals','Optimize for collision'] = Field(default='Fixed', title='Global yaw θ',
            description='Intervals freezes yaw during field training and freezes the field during brief yaw-only updates. Optimize for collision retains continuous joint updates. One angle is shared by the entire print.')
        tool_yaw_learning_rate: float = Field(default=.01, gt=0, title='Yaw learning rate (radians)',
            json_schema_extra={'decimals':6, 'step':.001})
        tool_yaw_update_progress: str = Field(default='30, 60, 80',title='Yaw update milestones (%)',
            description='Intervals only: after these percentages of completed field epochs, run a short yaw-only burst. A final field epoch is always retained.')
        tool_yaw_update_steps: int = Field(default=10,ge=1,le=10000,title='Yaw steps per milestone')
        initializer_steps: int = Field(default=1000, ge=1)
        initializer_learning_rate: float = Field(default=1e-4, gt=0,json_schema_extra={'decimals':8,'step':1e-5})
        initializer_gradient_weight: float = Field(default=.1, ge=0)
        initializer_samples: int = Field(default=32768, ge=4)
        initializer_stress_grid_spacing_mm: float = Field(default=2.5,gt=0,title='Initializer stress-selection grid (mm)',description='Sampling for the stress-informed starting plane; independent of the main optimizer grid.')
        collision_training: bool = True
        collision_weight: float = Field(default=1e6, gt=0, description='Attached root-gradient normalization is enabled, matching the updated package preset.')
        collision_roots: int = Field(default=256, ge=1, title='Collision poses per step')
        sdf_mode: Literal['Build new','Load saved'] = Field(default='Build new',title='Collision SDF source')
        sdf_checkpoint: Path = Field(default=Path(),title='Saved collision SDF (.pt)',json_schema_extra={'fileMode':'ExistingFile','nameFilter':'PyTorch checkpoint (*.pt)'})
        sdf_steps: int = Field(default=10000, ge=1)
        sdf_sampling: Literal['Grid and spaced surface','Random mixed'] = 'Grid and spaced surface'
        sdf_volume_spacing: float = Field(default=2.5,gt=0,title='SDF volume spacing (mm)')
        sdf_surface_spacing: float = Field(default=2.,gt=0,title='SDF surface spacing (mm)')
        sdf_resample_every: int = Field(default=1000,ge=0)
        sdf_learning_rate: float = Field(default=1e-4,gt=0,json_schema_extra={'decimals':8,'step':1e-5})
        sdf_lr_decay_step: int = Field(default=5000,ge=0)
        sdf_lr_decay_factor: float = Field(default=.2,gt=0,le=1)
        sdf_validate_every: int = Field(default=500,ge=1)
        sdf_checkpoint_selection: Literal['Best validation','Final'] = 'Best validation'
        sdf_gradient_weight: float = Field(default=.1,ge=0)
        tool_profile: Path = Field(default=Path(), title='Tool profile', description='Managed by the tool editor; empty uses rectangular dimensions.', json_schema_extra={'advanced':True})
        tool_width_mm: float = Field(default=57., gt=0, title='Rectangular head width (mm)')
        tool_depth_mm: float = Field(default=76.6, gt=0, title='Rectangular head depth (mm)')
        tool_offset_u_mm: float = Field(default=0., title='Head footprint U offset (mm)')
        tool_offset_v_mm: float = Field(default=-22.7,title='Head footprint V offset (mm)',description='Tested asymmetric footprint: V spans -61 to +15.6 mm.')
        tool_clearance_mm: float = Field(default=4., gt=0, title='Nominal head underside above tip (mm)',description='With the 0.4 mm training margin, training uses the tested 3.6 mm underside plane.')
        tool_top_mm: float = Field(default=100., gt=0, title='Head top above tip (mm)')
        training_margin_mm: float = Field(default=.4, ge=0)
        tool_samples_x: int = Field(default=20, ge=2)
        tool_samples_y: int = Field(default=22, ge=2)
        check_after_training: bool = Field(default=True, description='Run the independent point-sampled nominal tool-shape check after optimization. This reports collisions; it does not certify continuous motion.')
        check_spacing_mm: float = Field(default=1., gt=0, title='Collision check sample spacing (mm)')
        generate_layers: bool = True
        layer_height_mm: float = Field(default=.2, gt=0, title='Approximate layer spacing (mm)')
        max_layers: int = Field(default=1000, ge=2)
        layer_grid_spacing_mm: float = Field(default=1., gt=0, description='Volume sampling for surface-only input. Tetrahedral inputs use their original volume mesh.')
        max_layer_grid_points: int = Field(default=2000000, ge=64)
        output_folder: Path = Field(default=JOBS, json_schema_extra={'fileMode':'Directory'})

        @model_validator(mode='after')
        def validate_tool(self):
            if self.tool_profile != Path() and self.tool_yaw_policy != 'Fixed':
                raise ValueError('Axisymmetric tools use fixed yaw; rotation about their axis does not change their shape.')
            if self.tool_yaw_policy != 'Fixed' and not self.collision_training:
                raise ValueError('Yaw optimization requires Collision training enabled.')
            if self.tool_yaw_policy == 'Optimize at intervals':
                from utils.toolGeometry import yaw_update_epochs
                yaw_update_epochs(self.tool_yaw_update_progress,self.epochs)
            if self.tool_top_mm <= self.tool_clearance_mm:
                raise ValueError('Head top must be above its underside.')
            if self.training_margin_mm >= self.tool_clearance_mm:
                raise ValueError('Training margin must be smaller than the nominal clearance.')
            for mode, checkpoint, label in ((self.initializer_mode,self.initializer_checkpoint,'initializer'),
                                           (self.sdf_mode,self.sdf_checkpoint,'SDF')):
                if label == 'SDF' and not self.collision_training:
                    continue
                if mode == 'Load saved' and not checkpoint.is_file():
                    raise ValueError(f'Choose an existing {label} checkpoint, or Build new.')
            return self

    def run(self, params, **kwargs):
        folder = prepare_job(kwargs['mesh'].pv_mesh, kwargs.get('field_name'), params)
        self.progress_changed.emit(5)
        if params.action == 'Prepare job only':
            print(f'Prepared 3-axis job: {folder / "job.json"}', flush=True)
            return None
        result = execute_job(folder, params.python_executable, train=True,
            layer_height=params.layer_height_mm if params.generate_layers else 0., max_layers=params.max_layers,
            grid_spacing=params.layer_grid_spacing_mm, max_grid_points=params.max_layer_grid_points, device=params.device)
        self.progress_changed.emit(100)
        return result

    @classmethod
    def name(cls): return '3-Axis Neural Scalar Field'
    @classmethod
    def introduction(cls): return 'Fixed-axis neural slicing; align the constant tool to the initializer and export a consistent Z-up printing pose.'
    @classmethod
    def help(cls):
        return ('Select a tetrahedral FEA result and its principal-stress vector for strength/combined, or a closed surface/tetra mesh for geometry-only modes. '
                'The tested recipe builds a stress-informed planar initializer and a grid/surface SDF; Load saved requires checkpoints for the same mesh, pose and normalization. '
                'By default the constant tool direction is chosen once from the initializer normal, then stays fixed during optimization. '
                'The output model, stress fields, gradients and layers share one rigid pose mapping that tool to printer +Z. The source model is preserved. '
                'FPS uses original stress locations and directions, then applies tensile filtering; it performs no stress projection or interpolation. '
                'Fixed +Z is available for an already chosen input printing pose. The example head is a configurable rectangular enclosure; fit it to your machine. '
                'Collision training and the nominal checker use the same constant frame; layers may curve without changing the tool direction. '
                'The base alignment weight is a soft penalty and does not guarantee connected layer growth. '
                'Advanced contains the main field learning rate and decay schedule: every 250 epochs by 0.1 by default; interval zero disables decay. Collision SDF decay is configured separately. '
                'The result contains slicer_value and optional layer surfaces; these still require toolpaths and machine validation. '
                'Jobs, logs and collision reports are retained in the output folder. Closing the running dialog cancels its subprocess tree.')
    @classmethod
    def inputMeshTypes(cls): return [meshType.TETRA, meshType.POLY]
    @classmethod
    def inputFieldTypes(cls): return ['point_vector', 'cell_vector']


class LoadThreeAxisFieldJob(AlgorithmBase):
    cooperativeCancellation = True

    class Parameters(BaseModel):
        model_config = ConfigDict(allow_inf_nan=False)
        job_folder: Path = Field(default=Path(), title='Saved 3-axis job folder', json_schema_extra={'fileMode':'Directory'})
        python_executable: Path = Field(default_factory=default_python, title='Generator Python')
        device: Literal['auto', 'cuda', 'cpu'] = 'auto'
        generate_layers: bool = True
        layer_height_mm: float = Field(default=.2, gt=0)
        max_layers: int = Field(default=1000, ge=2)
        layer_grid_spacing_mm: float = Field(default=1., gt=0)
        max_layer_grid_points: int = Field(default=2000000, ge=64)

    def run(self, params, **kwargs):
        folder = Path(params.job_folder).expanduser().resolve()
        if not (folder/'bridge.json').is_file():
            raise ValueError('Select a 3-axis interface job folder containing bridge.json and the saved run.')
        return execute_job(folder, params.python_executable, train=False,
            layer_height=params.layer_height_mm if params.generate_layers else 0., max_layers=params.max_layers,
            grid_spacing=params.layer_grid_spacing_mm, max_grid_points=params.max_layer_grid_points, device=params.device)

    @classmethod
    def name(cls): return 'Load 3-Axis Field Job'
    @classmethod
    def introduction(cls): return 'Reload a saved 3-axis interface field and regenerate layers without training.'
    @classmethod
    def help(cls): return 'Choose the output job folder containing bridge.json; change layer spacing and reload. The field is not retrained.'
    @classmethod
    def inputMeshTypes(cls): return None
    @classmethod
    def inputFieldTypes(cls): return None
