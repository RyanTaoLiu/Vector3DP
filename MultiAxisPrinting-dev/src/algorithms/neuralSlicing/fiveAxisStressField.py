"""Neural slicing family: train and reload stress-aligned five-axis layer fields."""
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from algorithms.algorithmBase import AlgorithmBase
from utils.meshType import meshType
from utils.multiAxisField import JOBS, default_python, prepare_job, train_job, build_initializer_job, validate_sdf_job


class FiveAxisStressField(AlgorithmBase):
    cooperativeCancellation = True
    qualifiedFieldNames = True
    optionalFieldSelection = True

    class Parameters(BaseModel):
        model_config = ConfigDict(allow_inf_nan=False)
        recipe: Literal['Custom / saved settings', 'Strength', 'Support-friendly', 'Combined'] = Field(default='Custom / saved settings', title='Recipe to apply', description='Select a recipe then press Apply selected recipe. Selecting Custom preserves all current values; editing a recipe marks it modified.')
        stress_loss: bool = Field(default=True, title='Stress alignment')
        support_loss: bool = Field(default=False, title='Support-friendly surfaces')
        curvature_loss: bool = Field(default=True, title='Limit layer curvature')
        base_alignment_loss: bool = Field(default=True, title='Base alignment', description='Enabled only when its Advanced weight is also positive.')

        @model_validator(mode='before')
        @classmethod
        def migrate_loss_switches(cls, values):
            if isinstance(values, dict):
                from utils.lossPresets import migrate_switches
                return migrate_switches(values, 5)
            return values


        @model_validator(mode="before")
        @classmethod
        def preserve_custom_tool_selection(cls, values):
            if isinstance(values, dict) and 'collision_tool_preset' not in values:
                if any(str(values.get(key, '.')) not in ('', '.') for key in ('training_tool', 'validation_tool')):
                    values = dict(values, collision_tool_preset='Custom JSON files')
            return values

        @model_validator(mode="after")
        def validate_orientation_schedule(self):
            if self.orientation_start_fraction + self.orientation_ramp_fraction > 1:
                raise ValueError("Orientation constraint start plus ramp fraction must not exceed 1.")
            return self

        action: Literal["Train and load field", "Build initializer only", "Build / validate SDF", "Prepare job only"] = "Train and load field"
        python_executable: Path = Field(default_factory=default_python, title="Generator Python",
                                       description="Python environment with Torch, libigl, NumPy, SciPy and PyVista.")
        objective: Literal["stress", "combined", "support_free"] = Field(default="stress", title="Legacy objective (saved compatibility)", json_schema_extra={"advanced":True})
        variation_loss: bool = Field(default=True, title='Gradient variation')
        small_gradient_loss: bool = Field(default=True, title='Avoid vanishing gradients')
        gradient_norm_loss: bool = Field(default=True, title='Unit-gradient warmup', description='Only active with a positive Advanced warmup weight.')
        orientation_loss: bool = Field(default=True, title='Late support-growth orientation')
        base_anchor_loss: bool = Field(default=True, title='Base scalar anchoring')
        check_after_training: bool = Field(default=True, title='Check nominal tool collisions after training', description='Independent of Collision training; performs the geometric nominal checker even when that loss is disabled.')
        up_axis: Literal["z", "y", "x"] = "z"
        device: Literal["auto", "cuda", "cpu"] = "auto"
        native_threads: int = Field(default=0, ge=0, title='CPU threads (0 = existing automatic limits)', description='Caps native threads for training/builders/checking. Zero retains the tested automatic limits (up to 4 for builders and 8 for training).')
        epochs: int = Field(default=70, ge=1)
        epoch_mode: Literal['full-pass','sampled-steps'] = Field(default='sampled-steps',title='Epoch batching',
            description='Full-pass shuffles and batches each fixed dataset to cover it each epoch; shorter streams cycle when batch counts differ. Sampled-steps uses the fixed Steps per epoch budget and random batch draws.')
        steps_per_epoch: int = Field(default=50, ge=1,
            description='Used only with Epoch batching = sampled-steps. Full-pass derives this from the fixed dataset sizes and batch sizes.')
        learning_rate: float = Field(default=4e-6, gt=0, title="Learning rate",
            json_schema_extra={"decimals":8,"step":1e-6,"minStep":1e-8})
        learning_rate_decay_every_epochs: int = Field(default=50, ge=0, title="Learning-rate decay every N epochs",
            description="Main field optimizer only. Set zero to keep a constant learning rate.")
        learning_rate_decay_factor: float = Field(default=.4, gt=0, le=1, title="Learning-rate decay factor",
            description="Main field optimizer only. Each decay multiplies the current learning rate by this factor.",
            json_schema_extra={"decimals":4,"step":.1,"minStep":.001})
        stress_weight: float = Field(default=1., ge=0, title="Stress alignment weight", description="Zero disables the stress loss; magnitudes are not per-sample weights.")
        stress_region: Literal["all", "tensile", "compressive"] = Field(default="tensile",
            description="Restrict alignment to tetrahedra where the selected principal stress is positive (tensile) or negative (compressive). Other regions retain geometric regularization.")
        stress_threshold: float = Field(default=0., ge=0,
            description="Exclude selected principal stresses with absolute magnitude at or below this threshold, in the FEA stress units. Used only for restricted regions.",
            json_schema_extra={"decimals":8,"step":.001,"minStep":1e-8})
        stress_top_percent: float = Field(default=100., gt=0, le=100, title="Align top stress (%)",
            description="Align only the highest-magnitude percentage of FEA cells within the selected stress region and above its threshold. For tensile + 30, use the top 30% of tensile cells. 100 retains the whole region. Equal cell counts; cutoff ties are included. Other regions still use the geometric, support and collision objectives. Also applies to new stress-informed initialization.",
            json_schema_extra={"decimals":2,"step":5.,"minStep":.01})
        variation_weight: float = Field(default=.02, ge=0, title="Gradient variation weight")
        small_gradient_weight: float = Field(default=1., ge=0, title="Small-gradient penalty weight")
        curvature_weight: float = Field(default=.1, ge=0, title="Curvature penalty weight")
        curvature_radius_mm: float = Field(default=35., gt=0, title="Curvature radius (mm)", description="Soft penalty for curvature above 1 / radius. Larger radius encourages flatter layers; this is not a hard radius guarantee.")
        topology_regularization_ramp_epochs: int = Field(default=20, ge=0, title="Topology adaptation ramp (epochs)",
            description="At the start of training, linearly restores the variation, small-gradient, and curvature penalties. This allows critical points needed for topology changes to form. Zero keeps those penalties at full strength from epoch one.")
        topology_regularization_start_factor: float = Field(default=.05, ge=0, le=1, title="Topology adaptation start factor",
            description="Initial fraction of the variation, small-gradient, and curvature penalties during the topology adaptation ramp. Stress, support, base, anchor, collision, and late-orientation losses are unchanged.",
            json_schema_extra={"decimals":3,"step":.05,"minStep":.001})
        gradient_norm_warmup_epochs: int = Field(default=10, ge=0, title="Unit-gradient warmup (epochs)",
            description="Fully disables gradient variation and small-gradient penalties for these initial main-training epochs and uses mean((norm(gradient)-1)^2) instead. Zero disables this substitution. Curvature still follows the topology adaptation ramp.")
        gradient_norm_transition_epochs: int = Field(default=10, ge=0, title="Unit-gradient transition (epochs)",
            description="After warmup, linearly restores gradient variation and small-gradient penalties and fades out the unit-norm penalty. Zero switches immediately. The topology adaptation factor also multiplies the restored penalties.")
        gradient_norm_weight: float = Field(default=0., ge=0, title="Unit-gradient warmup weight",
            description="Weight of mean((norm(gradient)-1)^2) in normalized training coordinates. This is a soft target; it also discourages critical points, so reduce the weight if it impedes topology changes.",
            json_schema_extra={"decimals":4,"step":.1,"minStep":.001})
        orientation_constraint_weight: float = Field(default=1., ge=0, title="Late orientation constraint weight",
            description="Applied only in the late stage. It penalizes inward surface gradients outside their inferred reference cone; zero disables it.")
        orientation_max_angle_deg: float = Field(default=75., gt=0, lt=90, title="Late orientation cone (degrees)",
            description="Maximum angle from the inferred inward-surface reference. After Support Generation Orientation aligns that reference to +Z, a satisfied cone below 90 degrees makes -gradient descend toward the platform.")
        orientation_start_fraction: float = Field(default=.70, ge=0, le=1, title="Orientation start (training fraction)",
            description="The field first fits stress and regularity objectives. The orientation penalty starts at this fraction of epochs.")
        orientation_ramp_fraction: float = Field(default=.15, ge=0, le=1, title="Orientation ramp (training fraction)",
            description="Fraction of all epochs used to ramp the late orientation penalty to its full weight.")
        orientation_reference_samples: int = Field(default=4096, ge=1, title="Orientation reference samples",
            description="Inward surface gradients averaged at each late-stage reference update. The inferred sign is retained for later model orientation.")
        orientation_reference_update_every: int = Field(default=5, ge=1, title="Orientation reference update every N epochs",
            description="Refreshes the inferred inward-surface reference from the current field at this interval, starting at the late-stage onset.")
        support_weight: float = Field(default=5., ge=0, title="Support penalty weight", description="Active when Support-friendly surfaces is checked and this weight is positive.")
        support_angle_deg: float = Field(default=132., gt=0, lt=180, title="Support angle (degrees)", description="Angle between layer and model surface normals in the generator's convention.")
        save_every_epochs: int = Field(default=1, ge=1, title="Save latest every N epochs", description="Refresh run/latest.pt at this interval and always at the final epoch.")
        snapshot_every_epochs: int = Field(default=10, ge=0, title="Keep snapshot every N epochs", description="Numbered files under run/checkpoints, plus the final epoch. Zero disables numbered snapshots.")
        validate_every_epochs: int = Field(default=10, ge=1, title="Validate every N epochs", description="Also evaluates before training and at the final epoch.")
        stress_sampling: Literal["resampled", "fps"] = Field(default="fps", title="Stress sampling",
            description="FPS selects original stress samples once at setup to match the interior training-point count before stress-region filtering, then keeps that set fixed for batching. Resampled instead interpolates new interior targets each epoch.")
        stress_samples: int = Field(default=4096, ge=8,
            description="Requested queries per epoch for resampled mode. Ignored in FPS: its count matches interior points before stress-region filtering.")
        stress_batch: int = Field(default=500, ge=1, title="Stress batch size")
        interior_batch: int = Field(default=500, ge=1, title="Interior batch size",
            description="Regularization points evaluated per optimization step.")
        generate_layers: bool = True
        layer_height_mm: float = Field(default=.2, gt=0, description="Approximate spacing from the neural gradient; inspect the saved spacing report.")
        max_layers: int = Field(default=1000, ge=2)
        grid_spacing_mm: float = Field(default=3., ge=0,
            description="Interior regularization grid spacing in mm; default 3 matches the standalone generator. Zero explicitly requests maximum model extent / 20.")
        base_band_mm: float = Field(default=0., title="Base band (mm)",
            description="Shared band for base alignment, scalar anchoring and optional support exclusion. Zero or negative disables the base region, alignment, anchoring and base-band support exclusion.")
        support_on_base: bool = Field(default=True, title="Apply support penalty in base band",
            description="Turn off to exclude the base band from the support loss when the support penalty is enabled.")
        base_alignment_weight: float = Field(default=0., ge=0, description="Zero permits free five-axis orientation. Use a positive weight for an aligned first layer at a build plate.")
        base_anchor_weight: float = Field(default=0., ge=0, description="Zero disables the planar zero-valued base constraint; it is optional for five-axis work.")
        initializer_mode: Literal["Build new", "Load saved"] = "Build new"
        initializer_orientation: Literal["Build axis planar", "Stress-informed planar"] = Field(
            default="Stress-informed planar", title="New initializer orientation",
            description="Build new only. Build axis planar follows Up axis. Stress-informed planar chooses a flat field whose normal minimizes the selected training stress-alignment loss. Uses normalized, sign-invariant stress directions, the chosen stress region, and training split; Up axis resolves sign and ties. Load saved retains its existing field.")
        initializer_checkpoint: Path = Field(default=Path(), title="Saved initializer (.pt)", description="Used with Load saved; geometry normalization and build axis are checked.")
        initializer_save_path: Path = Field(default=Path(), title="Save built initializer as (.pt)",
            description="Optional additional reusable copy. Always also saved in the job folder. Existing files are protected.",
            json_schema_extra={"fileMode": "AnyFile", "acceptMode": "AcceptSave", "nameFilter": "PyTorch checkpoint (*.pt)"})
        initializer_steps: int = Field(default=1000, ge=1)
        initializer_learning_rate: float = Field(default=1e-4, gt=0, title="Initializer learning rate",
            json_schema_extra={"decimals":8,"step":1e-5,"minStep":1e-8})
        initializer_gradient_weight: float = Field(default=.1, ge=0, title="Initializer gradient weight", description="Relative to the height-fitting loss. Used only when building a new initializer.")
        network_width: int = Field(default=128, ge=4)
        network_layers: int = Field(default=10, ge=1)
        frequency_mode: Literal["Automatic from size", "Manual"] = Field(default="Automatic from size",
            description="New initializers only. Automatic uses coefficient times half the largest bounding-box dimension. Loaded checkpoints retain their stored frequency.")
        frequency_coefficient: float = Field(default=.1, gt=0, title="Frequency coefficient",
            description="Automatic: omega = coefficient * max extent (mm) / 2. Paper default is 0.1.",
            json_schema_extra={"decimals":6,"step":.01,"minStep":1e-6})
        network_frequency: float = Field(default=7., gt=0, title="Manual network frequency",
            description="Used only for new initializers with Frequency mode = Manual.")
        collision_training: bool = Field(default=True, description="Optimize sampled tool clearance. Checking after training is controlled separately.")
        collision_tool_preset: Literal["Bundled ABB enclosure (approximate)", "Custom JSON files"] = Field(
            default="Bundled ABB enclosure (approximate)", title="Collision tool preset",
            description="Bundled uses the legacy ABB extrusion-head enclosure, not measured tool CAD and not a Bambu A1 head. Custom uses the two JSON files below. Used only with Collision training enabled.")
        collision_weight: float = Field(default=50000., gt=0, title="Collision penalty weight", description="Final weight after the tested training ramp. Used only when Collision training is enabled.")
        collision_initial_weight: float = Field(default=1000.,ge=0,title='Initial collision weight')
        normalize_collision_by_gradient: bool = Field(default=True,title='Normalize collision loss by field gradient')
        collision_sparse_gradients: bool = Field(default=True, title="Sparse collision backpropagation",
            description="Checks every sample, then builds tool-query derivative graphs only for potential nonzero penalties. Saves memory when most samples are collision-free. Disable to use full collision backpropagation.")
        collision_roots: int = Field(default=256, ge=4, title="Collision poses per step",
            description="Training poses checked per optimization step. Smaller values reduce work per step but also reduce collision coverage per epoch.")
        collision_retain_witnesses: bool = Field(default=True, title="Remember detected collisions",
            description="Retain the root and local tool sample that detected a violation. Recheck them under the current tool orientation alongside broad sampling; remove pairs when resolved. Used only with Collision training enabled.")
        collision_witness_batch: int = Field(default=64, ge=1, title="Remembered collision pairs per step")
        collision_witness_capacity: int = Field(default=4096, ge=1, title="Remembered collision pair capacity",
            description="Maximum retained pairs. Increasing capacity preserves more discoveries without increasing the per-step revisit batch.")
        field_query_batch: int = Field(default=32768, ge=1, title="Collision field query chunk",
            description="Maximum points per field-network call. Changes memory and throughput while retaining all collision samples.")
        sdf_query_batch: int = Field(default=32768, ge=1, title="Collision SDF query chunk",
            description="Maximum points per SDF-network call. Larger chunks can improve throughput; smaller chunks reduce peak memory. All samples are retained.")
        training_tool: Path = Field(default=Path(), title="Training tool JSON", description="Used with Custom JSON files.",
            json_schema_extra={"fileMode": "ExistingFile", "nameFilter": "Tool profile (*.json)"})
        validation_tool: Path = Field(default=Path(), title="Validation tool JSON", description="Used with Custom JSON files.",
            json_schema_extra={"fileMode": "ExistingFile", "nameFilter": "Tool profile (*.json)"})
        sdf_mode: Literal['Build new','Load saved'] = Field(default='Build new',title='Collision SDF source',
            description='Reuse a saved SDF for the same source geometry and coordinates, independently of layer-field initialization. Geometry and normalization are checked before reuse.')
        sdf_checkpoint: Path = Field(default=Path(),title='Saved collision SDF (.pt)',
            description='Used with Collision SDF source = Load saved.',
            json_schema_extra={'fileMode':'ExistingFile','nameFilter':'PyTorch checkpoint (*.pt)'})
        sdf_save_path: Path = Field(default=Path(),title='Save built SDF as (.pt)',
            description='Optional reusable copy when building a new SDF. Existing files are protected.',
            json_schema_extra={'fileMode':'AnyFile','acceptMode':'AcceptSave','nameFilter':'PyTorch checkpoint (*.pt)'})
        sdf_validation_samples: int = Field(default=16384,ge=8,title='SDF validation samples',
            description='Independent mesh-distance samples used by Build / validate SDF; no layer-field training.')
        sdf_preview_resolution: int = Field(default=64,ge=16,le=256,title='SDF preview grid resolution',
            description='Cells for displaying the fitted zero surface. Validation metrics use independent points rather than this grid.')
        sdf_steps: int = Field(default=10000, ge=1)
        sdf_sampling: Literal['Random mixed','Grid and spaced surface'] = Field(default='Grid and spaced surface',
            title='SDF training sampling', description='Grid and spaced surface uses geometric spacing instead of a fixed random point count. Applies only when building a new SDF.')
        sdf_volume_spacing: float = Field(default=2.5, gt=0, title='SDF volume spacing (mm)')
        sdf_surface_spacing: float = Field(default=2., gt=0, title='SDF surface spacing (mm)',
            description='Minimum Euclidean separation of Poisson-disk samples on the mesh surface; separate from perturbation distance.')
        sdf_resample_every: int = Field(default=1000, ge=0, title='SDF boundary resampling interval',
            description='Grid and spaced surface: refresh surface samples and their perturbed copies every N optimizer steps. Zero keeps them fixed. Volume grid stays fixed.')
        sdf_learning_rate: float = Field(default=1e-4, gt=0, title="SDF learning rate",
            json_schema_extra={"decimals":8,"step":1e-5,"minStep":1e-8})
        sdf_lr_decay_step: int = Field(default=5000, ge=0, title='SDF LR decay after step',
            description='Reduce the learning rate after this many optimizer steps. Zero disables decay.')
        sdf_lr_decay_factor: float = Field(default=.2, gt=0, le=1, title='SDF LR decay factor')
        sdf_validate_every: int = Field(default=500, ge=1, title='SDF validation interval (steps)')
        sdf_checkpoint_selection: Literal['Best validation','Final'] = Field(default='Best validation',
            title='SDF checkpoint selection', description='Best validation selects the lowest held-out distance MAE and retains final weights in a separate .final.pt file.')
        sdf_gradient_weight: float = Field(default=.1, ge=0, title="SDF Eikonal weight", description="Gradient-norm regularizer when fitting the collision SDF.")
        output_folder: Path = Field(default=JOBS, json_schema_extra={"fileMode": "Directory"})

    @staticmethod
    def preview_constraints(parent, params, mesh):
        from components.meshView.constraintRegionDialog import show_constraint_regions
        show_constraint_regions(parent, params, mesh)

    def run(self, params, **kwargs):
        folder = prepare_job(kwargs["mesh"].pv_mesh, kwargs.get("field_name"), params)
        self.progress_changed.emit(5)
        if params.action == "Prepare job only":
            print(f"Prepared job: {folder / 'job.json'}. No training launched.", flush=True)
            return None
        if params.action == 'Build / validate SDF':
            result = validate_sdf_job(folder,params.python_executable,params.device,
                                      params.sdf_validation_samples,params.sdf_preview_resolution)
            self.progress_changed.emit(100)
            return result
        if params.action == "Build initializer only":
            build_initializer_job(folder, params.python_executable)
            self.progress_changed.emit(100)
            return None
        output = train_job(folder, params.python_executable, params.device,
                           params.layer_height_mm if params.generate_layers else 0., params.max_layers)
        self.progress_changed.emit(100)
        return output

    @classmethod
    def name(cls):
        return "5-Axis Stress Aligned Scalar Field"

    @classmethod
    def displayName(cls):
        return "5-Axis Neural Scalar Field"

    @classmethod
    def introduction(cls):
        return "Generate a five-axis field for strength, support-friendly surfaces, or a custom combination of losses. Stress alignment requires FEA directions; geometry-only objectives do not."

    @classmethod
    def help(cls):
        return ("Choose a recipe and Apply selected recipe, or choose Custom and select the loss functions individually. "
                "For stress alignment, select the FEA tetrahedral output and a principal stress VECTOR, preferably c:abs_max_principal_stress_vector. "
                "The generator makes stress tangent to layers without the 3-axis global nozzle cone. "
                "It uses normalized directions, not stress-magnitude weighting. Auto device uses CUDA when available. "
                "Build new can save a reusable initializer; Load saved skips fitting after coordinate/axis checks. "
                "New initializer orientation can use the build axis or a stress-informed planar normal fitted to the selected training directions. "
                "New initializers default to frequency = largest model extent in mm / 20; loaded initializers keep their stored frequency. "
                "Build initializer only saves the initial field without stress training. Both base weights default to zero "
                "for free five-axis orientation. Enable them when an aligned planar build-plate base is required. "
                "Clear Apply support penalty in base band to share that region with the support exclusion. "
                "Preview base and support regions shows the selected surface triangles. "
                "The late orientation constraint starts after the requested early training fraction, refreshes the inferred signed average "
                "inward-surface gradient every requested number of epochs, and penalizes those gradients outside its one-sided cone. Its saved validation reports the "
                "remaining cone violations and gradients that would make -gradient support growth go upward. "
                "Collision training is optional and needs fitted cone/cylinder tool profiles; it does not check robot kinematics. "
                "Collision SDF source = Load saved reuses a fitted SDF for the same mesh and coordinates. "
                "Build / validate SDF shows its zero surface, distance-error slices and wrong-sign samples without training a layer field. "
                "Output slicer_value feeds Slicer or curved-support generation. Gradient normals define local tool axes. "
                "Layers still need spacing, support and tool/machine validation; extrusion paths are not stress-aligned infill. "
                "Closing this job requests cancellation of its subprocess tree. Prepared jobs and logs remain in the output folder.")

    @classmethod
    def inputMeshTypes(cls):
        return meshType.TETRA

    @classmethod
    def inputFieldTypes(cls):
        return ["point_vector", "cell_vector"]


class LoadFiveAxisFieldJob(AlgorithmBase):
    cooperativeCancellation = True

    class Parameters(BaseModel):
        model_config = ConfigDict(allow_inf_nan=False)
        job_file: Path = Field(default=Path(), title="Saved field job JSON")
        python_executable: Path = Field(default_factory=default_python, title="Generator Python")
        device: Literal["auto", "cuda", "cpu"] = "auto"
        generate_layers: bool = True
        layer_height_mm: float = Field(default=.2, gt=0)
        max_layers: int = Field(default=1000, ge=2)

    def run(self, params, **kwargs):
        job = Path(params.job_file).resolve()
        if not job.is_file() or job.name != "job.json":
            raise ValueError("Choose job.json from a prepared FEA five-axis field job folder with a trained run/latest.pt.")
        return train_job(job.parent, params.python_executable, params.device,
                         params.layer_height_mm if params.generate_layers else 0., params.max_layers, train=False)

    @classmethod
    def name(cls):
        return "Load 5-Axis Field Job"

    @classmethod
    def introduction(cls):
        return "Load a trained field job and regenerate its curved layers without retraining."

    @classmethod
    def help(cls):
        return "Choose the saved job.json, change the layer height if needed, and load the field and layers. This does not resume training."

    @classmethod
    def inputMeshTypes(cls):
        return None

    @classmethod
    def inputFieldTypes(cls):
        return None
