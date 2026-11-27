"""Menu actions for the separately bundled curved-support runtime."""
from pathlib import Path
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from algorithms.algorithmBase import AlgorithmBase
from utils.curvedSupport import JOBS, execute_job, execute_skeleton, export_tetra, load_job, load_tree_preview, new_job, validate_inputs
from utils.bambuExport import read_export_path
from utils.meshType import MESH_INPUT, meshType


class OptimizeConservativeSupportField(AlgorithmBase):
    cooperativeCancellation=True

    class Parameters(BaseModel):
        model_config=ConfigDict(allow_inf_nan=False,validate_default=True)
        build_axis: Literal['z','y']=Field(default='z',title='Build axis')
        collision_training: bool=Field(default=True,title='Optimize for collision',description='Include the collision loss and replay mining. Off makes its effective weight zero even if the Advanced weight is nonzero; the saved weight is retained. Final collision diagnostics still run, with independent samples controlled below.')
        five_axis_pose: Literal['Check support-oriented pose','Use current pose']=Field(default='Check support-oriented pose',title='Five-axis print placement',description='For five-axis tool motion, check the current model against Estimate support-oriented pose before optimization. Run that orientation action first. Use current pose is an explicit choice for an intentionally placed imported model; this stage does not rotate it silently.')
        collision_mode: Literal['auto','fixed_axis','field_gradient']=Field(default='auto',title='Tool motion for collision',description='auto reads the selected model provenance; fixed_axis keeps a 3-axis head fixed; field_gradient follows each model/support gradient for 5-axis. Imported fields without provenance require an explicit choice. Saved old jobs without this setting retain fixed-axis behavior in the runtime.')
        tool_preset: Literal['From model','3.6 mm','4 mm','8 mm']=Field(default='From model',title='Collision head preset',description='From model reuses the saved nominal tool, including 5-axis cone/cylinder profiles. A 5-axis model without a saved tool requires an explicit choice. Rectangular preset labels identify underside height.')
        custom_tool: Path=Field(default=Path(),title='Custom tool JSON (optional)',json_schema_extra={'fileMode':'ExistingFile','nameFilter':'Tool JSON (*.json)'})
        spacing: float=Field(default=2,gt=0,title='Support field grid spacing (mm)')
        anchor_spacing: float=Field(default=2,gt=0,title='Model surface sample spacing (mm)')
        lateral_allowance: float=Field(default=6,ge=0,title='Support shadow lateral allowance (mm)')
        clearance: float=Field(default=.4,ge=0,title='Model–support gap (mm)')
        upward_length: float=Field(default=5,gt=0,title='Upward field blending length (mm)')
        maximum_points: int=Field(default=500000,ge=100,title='Maximum grid points')
        maximum_model_samples: int=Field(default=200000,ge=100,title='Maximum collision model samples')
        rounds: int=Field(default=4,ge=1,title='Collision replay rounds')
        iterations: int=Field(default=200,ge=1,title='Iterations per round')
        collision_weight: float=Field(default=200,gt=0,title='Collision weight')
        hessian_smoothing: float=Field(default=.05,ge=0,title='Field smoothness weight')
        interface_value: float=Field(default=100,gt=0,title='Model interface scalar weight')
        interface_gradient: float=Field(default=2,ge=0,title='Model interface gradient weight')
        device: Literal['auto','cpu','cuda']=Field(default='auto',title='Optimization device')
        independent_validation: bool=Field(default=True,title='Validate independent sample pool')
        output_folder: Path=Field(default=JOBS,title='Output folder',json_schema_extra={'fileMode':'Directory'})

    def run(self,params,**kwargs):
        from utils.curvedSupport import optimize_support_field,support_collision_mode
        mode=support_collision_mode(params.collision_mode,kwargs['mesh'].pv_mesh)
        if mode=='field_gradient' and params.five_axis_pose=='Check support-oriented pose':
            from types import SimpleNamespace
            from algorithms.supportGeneration.supportGenerationOrientation import SupportGenerationOrientation
            check=SupportGenerationOrientation()
            inspected=kwargs['mesh'].pv_mesh.copy(deep=True)
            if params.build_axis=='y':inspected.rotate_x(90.,inplace=True)
            candidate=check.run(check.Parameters(**check.pose_check_parameters(inspected)),
                mesh=SimpleNamespace(pv_mesh=inspected),field_name=kwargs['field_name'],_pose_check=True)
            angle=float(candidate.field_data['orientation_rotation_angle_deg'][0])
            if angle>.25:
                raise ValueError(f'Five-axis model needs support-oriented placement ({angle:.3f} degrees from +{params.build_axis.upper()}). Run Post-processing > Field orientation > Estimate support-oriented pose and select its output before support-field optimization. For an intentional manual placement, explicitly choose Use current pose.')
        job=new_job(params.output_folder)
        inputs=export_tetra(kwargs['mesh'].pv_mesh,kwargs['field_name'],params.build_axis,job)
        source=kwargs['mesh'].pv_mesh
        if 'generator_axes' in source.field_data:inputs['model_generator_axes']=int(source.field_data['generator_axes'][0])
        for key in ('five_axis_field_job','three_axis_field_job'):
            if key in source.field_data:
                inputs['model_field_provenance']=str(read_export_path(source,key));break
        from utils.toolGeometry import support_tool_path
        tool=support_tool_path(dict(params.model_dump(),collision_mode=mode), kwargs['mesh'].pv_mesh)
        inputs['tool']=str(tool.resolve())
        settings=params.model_dump(exclude={'build_axis','five_axis_pose','tool_preset','custom_tool','output_folder'})
        settings['display_axis']=params.build_axis
        settings['collision_mode']=mode
        self.progress_changed.emit(5)
        result=optimize_support_field(dict(input=inputs,settings=settings),job,params.build_axis)
        self.progress_changed.emit(100);return result

    @classmethod
    def name(cls):return 'Optimize Conservative Support Field'
    @classmethod
    def introduction(cls):return 'Optimize a grid support field with fixed-head (3-axis) or gradient-following (5-axis) collision checks. Auto reads model provenance. This creates a field, not printable support geometry.'
    @classmethod
    def help(cls):
        return ('Select a tetrahedral model and slicing scalar. Five-axis placement is checked before creating the support job; first use Estimate support-oriented pose, or explicitly choose Use current pose for intentional placement. Tool motion auto reads saved model provenance; choose fixed_axis or field_gradient explicitly for an imported field without provenance. The original model stays fixed. Optimize for collision can disable the collision objective and replay mining while retaining final diagnostics and the stored Advanced weight. Five-axis checks orient the original nominal box or cone/cylinders along the root gradient, using original model gradients and current support gradients. Box U is the projected saved reference U (saved V fallback); axisymmetric tools do not depend on roll. Geometry membership is refreshed during scalar-order optimization and new pairs are mined between solves. This is an active-set solve, not differentiable tool-rotation optimization. Model-to-model collisions are reported and cannot be repaired here. The output model carries the optimized-field link for tree/layer generation. Extend Scalar Into Support Envelope is not a prerequisite. Finite potential-volume samples, a downward support shadow, and no machine kinematics or swept-motion audit limit this check; actual solids, paths and export require separate verification.')
    @classmethod
    def inputMeshTypes(cls):return [meshType.TETRA]
    @classmethod
    def inputFieldTypes(cls):return 'point_scalar'


class LoadConservativeSupportField(AlgorithmBase):
    class Parameters(BaseModel):
        folder: Path=Field(default=Path(),title='Saved optimized field',json_schema_extra={'fileMode':'Directory'})
        build_axis: Literal['z','y']=Field(default='z',title='Display build axis')
    def run(self,params,**kwargs):
        from utils.curvedSupport import load_support_field
        return load_support_field(params.folder,params.build_axis)
    @classmethod
    def name(cls):return 'Load Conservative Support Field'
    @classmethod
    def introduction(cls):return 'Load the saved exterior field and its matching model for tree generation.'
    @classmethod
    def inputMeshTypes(cls):return None
    @classmethod
    def inputFieldTypes(cls):return None


class LoadPairedSupportLayers(AlgorithmBase):
    class Parameters(BaseModel):
        folder: Path=Field(default=Path(),title='Paired layer export',json_schema_extra={'fileMode':'Directory'})
        build_axis: Literal['z','y']=Field(default='z',title='Display build axis')
    def run(self,params,**kwargs):
        from utils.curvedSupport import load_results
        return load_results(params.folder,params.build_axis)
    @classmethod
    def name(cls):return 'Load Model + Support Layers'
    @classmethod
    def introduction(cls):return 'Load an existing compatible paired layer export, preserving roles and shared indices.'
    @classmethod
    def inputMeshTypes(cls):return None
    @classmethod
    def inputFieldTypes(cls):return None


class CreateCurvedSupportTree(AlgorithmBase):
    cooperativeCancellation = True

    class Parameters(BaseModel):
        model_config = ConfigDict(allow_inf_nan=False, validate_default=True)
        routing_strategy: Literal['platform-first','progressive','separated-posts'] = Field(default='platform-first',
            title='Routing strategy',description='Separated posts is an experimental preview of one plate-visible overhang with 0.5 mm radius tips, 1.2 mm necks and 1.5 mm minimum spacing. It requires a matching saved support field.')
        support_field_folder: Path = Field(default=Path(),title='Optimized support field folder (optional override)',description='For Platform-first, select the matching tetrahedral model returned by Optimize Conservative Support Field or Load Conservative Support Field, and its slicing scalar. An explicit folder overrides the model link; leave empty to use that link automatically. Only when neither is available does routing fall back to model-local directions and physical-height ordering, without an optimized exterior scalar. Extend envelope output is not a compatible optimized-field folder. Separated posts requires a saved optimized field.',json_schema_extra={'fileMode':'Directory'})
        minimum_bend_radius: float = Field(default=5,gt=0,title='Minimum routing bend radius (mm)')
        maximum_merge_radius: float = Field(default=24,ge=6,title='Maximum lower-trunk merge radius (mm)')
        stronger_merging: bool = Field(default=True,title='Merge lower trunks more strongly')
        routing_threads: int = Field(default=4,ge=1,title='Routing native threads')
        adaptive_contact_tips: bool = Field(default=True,title='Size contact tips for sampled surface coverage',description='Fit once per platform-first tree, on connected surface patches with compatible normals. Does not change contact routes or the 3 + 3 mm contact stages.')
        minimum_tip_radius: float = Field(default=.6,gt=0,title='Minimum contact tip radius (mm)')
        maximum_tip_radius: float = Field(default=2.5,gt=0,title='Maximum contact tip radius (mm)',description='The later model-footed diameter cap must accommodate these saved radii.')
        tip_transition_length: float = Field(default=5,gt=0,title='Tip radius transition length (mm)',description='Radius taper only; the protected routing lengths are separate controls.')
        build_axis: Literal['z','y'] = Field(default='z', title='Build axis')
        platform_height: float = Field(default=0, title='Platform height (mm)')
        overhang_angle: float = Field(default=60, gt=0, lt=90, title='Overhang threshold (degrees)')
        contact_spacing: float = Field(default=2, gt=0, title='Contact sampling spacing (mm)', description='One face-centre seed per occupied spatial bucket; this is not a complete roof coverage guarantee.')
        maximum_contacts: int = Field(default=5000, ge=1, title='Maximum contacts')
        minimum_support_height: float = Field(default=.6, ge=0, title='Minimum support height (mm)')
        clearance: float = Field(default=.4, ge=0, title='Centerline model clearance (mm)')
        step: float = Field(default=.6, gt=0, title='Growth step (mm)')
        angle: float = Field(default=45, gt=0, lt=90, title='Routing cone angle (degrees)', description='Maximum segment deviation from local downhill field, not the previous branch. Contact stages additionally restrict steering: fixed contact direction first, then a gradually opening cone.')
        merge_distance: float = Field(default=6, gt=0, title='Branch merge distance (mm)')
        platform_downward_bias: float = Field(default=.5, ge=0, le=1, title='Platform downward bias', description='Blend the steered growth direction toward platform-down after merge attraction, including on merged trunks. 0 disables this extra bias; 1 requests down before clearance steering and cone projection. Disabled in the fixed contact section and gradually enabled during transition. Does not force platform attachment or bypass model clearance.')
        prefer_platform: bool = Field(default=True, title='Prefer platform routes', description='Avoid modelward merges when a valid downward step offers more clearance. Try explicit downward retries and platform recovery before model attachments. Contact stages, local angle and clearance checks remain required.')
        contact_gradient_length: float = Field(default=3, ge=0, title='Fixed contact gradient length (mm)', description='Initial branch length along the fixed downhill gradient at the contact. No merge attraction or downward bias in this section; clearance and descent checks remain active.')
        contact_transition_length: float = Field(default=3, ge=0, title='Contact transition length (mm)', description='Following branch length over which the axis transitions to the local gradient and the steering cone opens. Merging starts after both sections. Set both lengths to zero for legacy growth.')
        max_steps: int = Field(default=450, ge=1, title='Maximum growth steps')
        near_band: float = Field(default=5, ge=0, title='Near-model direction band (mm)', description='Distance from the model over which the routing cone follows the model gradient. Steering and merging remain allowed inside that cone; this is not a straight branch length.')
        vertical_distance: float = Field(default=7, gt=0, title='Vertical direction distance (mm)', description='Distance from the model where the routing cone becomes vertical. Must exceed the near-model band; transition is smooth between these distances.')
        clearance_escape_band: float = Field(default=1.5, ge=0, title='Clearance escape band (mm)', description='Near-model band for outward steering within the requested cone; zero disables.')
        clearance_escape_weight: float = Field(default=.45, ge=0, le=1, title='Clearance escape weight')
        reroute_stalled: bool = Field(default=True, title='Try stalled branch recovery')
        reroute_search: Literal['local','wide'] = Field(default='local', title='Recovery search')
        reroute_radius: float = Field(default=1.5, gt=0, title='Recovery search radius (mm)')
        reroute_time_budget: float = Field(default=5, gt=0, title='Recovery time budget (seconds)', description='Soft budget checked between search batches. Wide search usually needs a larger radius and time budget.')
        output_folder: Path = Field(default=JOBS, title='Output folder', json_schema_extra={'fileMode':'Directory'})

    def run(self, params, **kwargs):
        posts = params.routing_strategy == 'separated-posts'
        if not posts and params.near_band >= params.vertical_distance:
            raise ValueError('Vertical direction distance must exceed the near-model band.')
        if not posts and params.maximum_tip_radius<params.minimum_tip_radius:raise ValueError('Maximum contact radius must be at least the minimum.')
        if params.routing_strategy!='progressive' and abs(params.platform_height)>1e-8:
            raise ValueError('This routing strategy requires a zero-height platform. Translate the model to the zero platform, or select Progressive.')
        job = new_job(params.output_folder)
        inputs = export_tetra(kwargs['mesh'].pv_mesh, kwargs['field_name'], params.build_axis, job)
        source=kwargs['mesh'].pv_mesh
        if params.support_field_folder!=Path():inputs['support_field_source']=str(params.support_field_folder.resolve())
        elif 'support_field_source' in source.field_data:
            inputs['support_field_source']=str(read_export_path(source,'support_field_source').resolve())
        if posts:
            arguments = []
            for key in ('clearance','overhang_angle','minimum_support_height','maximum_contacts'):
                arguments.extend(['--'+key.replace('_','-'), getattr(params,key)])
            self.progress_changed.emit(5)
            tree = execute_skeleton({'input':inputs},job,params.build_axis,arguments,strategy=params.routing_strategy)
            self.progress_changed.emit(100)
            return tree
        arguments = []
        for key, value in params.model_dump(exclude={'build_axis','output_folder','routing_strategy','support_field_folder','minimum_bend_radius','maximum_merge_radius','stronger_merging','routing_threads','adaptive_contact_tips','minimum_tip_radius','maximum_tip_radius','tip_transition_length'}).items():
            key = 'plate' if key == 'platform_height' else key
            if isinstance(value, bool):
                if key == 'prefer_platform':
                    arguments.append('--prefer-platform' if value else '--no-prefer-platform')
                    continue
                if value:
                    arguments.append('--'+key.replace('_','-'))
                continue
            arguments.extend(['--'+key.replace('_','-'), value])
        self.progress_changed.emit(5)
        tip_settings={k:getattr(params,k) for k in ('adaptive_contact_tips','minimum_tip_radius','maximum_tip_radius','tip_transition_length')}
        tree = execute_skeleton({'input':inputs, 'settings':tip_settings}, job, params.build_axis, arguments,strategy=params.routing_strategy,
            router_settings=dict(minimum_bend_radius=params.minimum_bend_radius,maximum_merge_radius=params.maximum_merge_radius,
                stronger_merging=params.stronger_merging,routing_threads=params.routing_threads,recovery_budget=params.reroute_time_budget))
        self.progress_changed.emit(100)
        return tree

    @classmethod
    def name(cls):
        return 'Create Curved Support Tree'

    @classmethod
    def introduction(cls):
        return 'For Platform-first, select the matching tetrahedral model returned by Optimize Conservative Support Field (or Load Conservative Support Field) and its slicing scalar. With no folder override or saved model link, routing falls back to model-local guidance without a collision-optimized exterior field.'

    @classmethod
    def help(cls):
        return ('Recommended Platform-first workflow: select the matching tetrahedral model returned by Optimize Conservative Support Field or Load Conservative Support Field, and the slicing scalar used for that optimization. Do not select the envelope preview or an unrelated/reoriented model. The optimized folder is optional because its link is carried by that returned model. An explicit folder overrides the link; a mismatched or invalid saved field raises an error rather than silently using a fallback. Platform-first is the default: preserve the contact necks, '
                'batch descent toward the bed, use shared obstacle corridors, then consolidate lower trunks with smooth '
                'field-cone and clearance checks. A matching model returned by Optimize Conservative Support Field carries '
                'its exterior scalar automatically. Only if neither an explicit folder nor a model link is available, the router uses model-local directions blended toward vertical and physical-height '
                'ordering; this fallback retains routing cone/clearance checks but does not supply collision-optimized exterior scalar ordering. Extend Scalar Into Support Envelope is a separate diagnostic reconstruction, not the saved optimized-field input for this workflow. Current platform-first routing '
                'requires platform height zero. Inspect routing_audit.json and tip_sizing_report.json; a failed route audit '
                'blocks saved-field layers. Adaptive tips fit once per tree, and the later sweep must accommodate their '
                'saved radii. Model-footed and unresolved contacts remain reported. Select the tree in Generate Curved '
                'Support Layers next. The older Progressive option uses '
                'the supplied progressive growth/merge algorithm with model-local directions transitioning toward vertical. '
                'Separated posts previews one broad plate-visible overhang using the matching saved support field. '
                'Select the result in Generate Curved Support Layers to see the partial support geometry. '
                'Tetrahedral boundary gradients supply an explicit direction guide; exterior Taylor scalar jumps are not used as descent barriers. No FEM values are '
                'queried outside their volume. Platform height is in the selected build axis. This creates only centerlines, '
                'contact diagnostics and reports, with no layer reconstruction. Inspect node_kind: 1 contacts, 2 roots, '
                '3 stalled, 4 junctions. Select this result in Generate Curved Support Layers next; its field, source, '
                'clearance and orientation carry forward. Stalled contacts are kept for inspection and block normal layer '
                'generation. Sampled centerline checks do not certify branch-volume clearance or full overhang coverage. '
                'The full routing cone and clearance escape are provided by the updated planner. Bounded stalled recovery '
                'runs when enabled; it retains unresolved contacts and reports search outcomes. '
                'Contact stages default to a 3 mm fixed contact-gradient neck and 3 mm smooth transition to the local field, '
                'measured along the branch from its offset seed. Contact sampling checks the fixed neck and trials both protected sections before growth; it tries other original surface samples in the same contact bucket when needed. If no feasible alternative is found, retain the original contact for stalled-contact reporting; the layer stage can explicitly skip it. Merging starts after both sections. '
                'Clearance and descent remain required; blocked protected sections are reported and recovery cannot bypass them. '
                'Prefer platform routes avoids modelward detours when a valid downward alternative offers more clearance, and tries complete platform recovery before model landing searches.')

    @classmethod
    def inputMeshTypes(cls):
        return [meshType.TETRA]

    @classmethod
    def inputFieldTypes(cls):
        return 'point_scalar'


class PreviewCurvedSupportTree(AlgorithmBase):
    class Parameters(BaseModel):
        skeleton_folder: Path = Field(default=Path(), title="Saved progressive skeleton", json_schema_extra={"fileMode":"Directory"})
        display_build_axis: Literal["z", "y"] = Field(default="z", title="Display build axis",
            description="Saved centerlines are Y-up. Choose Z for the usual application display.")

    def run(self, params, **kwargs):
        return load_tree_preview(params.skeleton_folder, params.display_build_axis)

    @classmethod
    def name(cls):
        return "Preview Curved Support Tree"

    @classmethod
    def introduction(cls):
        return "View saved support centerlines first, before reconstructing the field or generating layers."

    @classmethod
    def help(cls):
        return ("Select a saved skeleton folder containing support_centerlines.vtp. This loads only the existing "
                "tree for inspection, including stalled branches; no model field, layer schedule or reconstruction "
                "is required. It does not plan a new skeleton. The source file stays unchanged. For the next stage, "
                "open Generate Curved Support Layers and select this result in Tree preview; its source folder "
                "and display axis are carried forward automatically. Layer generation uses the original saved "
                "skeleton, not edits to the displayed copy, and performs the full compatibility checks.")

    @classmethod
    def inputMeshTypes(cls):
        return None

    @classmethod
    def inputFieldTypes(cls):
        return None


class ExtendSupportField(AlgorithmBase):
    cooperativeCancellation = True

    class Parameters(BaseModel):
        model_config = ConfigDict(allow_inf_nan=False, validate_default=True)
        build_axis: Literal["z", "y"] = Field(default="z", title="Build axis")
        envelope_mode: Literal["gradient", "convex"] = Field(default="gradient", title="Envelope algorithm")
        trajectory_region: Literal["overhang", "all"] = Field(default="overhang", title="Trajectory starting region")
        support_threshold_angle: float = Field(default=60, gt=0, lt=90, title="Overhang threshold (degrees)")
        spacing: float = Field(default=2, gt=0, title="Envelope grid spacing (mm)")
        padding: float = Field(default=4, gt=0, title="Envelope padding (mm)")
        maximum_points: int = Field(default=500000, ge=100, title="Maximum grid points")
        geometry_threads: int = Field(default=1, ge=1, title="VTK / SDF threads",
            description="VTK thread count for envelope and geometry distance sampling.")
        sample_count: int = Field(default=6000, ge=10, title="Model surface samples")
        layer_spacing: float = Field(default=0.2, gt=0, title="Approximate layer spacing (mm)",
            description="Used to derive a scalar schedule; not an exact physical thickness guarantee.")
        preview_layers: int = Field(default=5, ge=1, title="Model preview layer count")
        all_layers: bool = Field(default=False, title="Export all model layers")
        output_folder: Path = Field(default=JOBS, title="Output folder", json_schema_extra={"fileMode": "Directory"})

    def run(self, params, **kwargs):
        source = kwargs["mesh"].pv_mesh
        job = new_job(params.output_folder)
        inputs = export_tetra(source, kwargs["field_name"], params.build_axis, job)
        settings = params.model_dump(exclude={"build_axis", "output_folder"})
        settings.update(build_direction=[0, 1, 0], support_field_mode="relaxed", model_query_backend="vtk",
                        export_compatible_layers=True, export_envelope_layers=False, layer_workers=1)
        self.progress_changed.emit(10)
        result = execute_job({"input": inputs, "settings": settings}, job, params.build_axis)
        self.progress_changed.emit(100)
        return result

    @classmethod
    def name(cls):
        return "Extend Scalar Into Support Envelope"

    @classmethod
    def introduction(cls):
        return "Diagnostic field-transfer preview: smooth boundary gradients through an envelope and fit an exterior scalar, without a head-collision objective or printable supports. For the optimized 3-axis tree workflow, start with Optimize Conservative Support Field."

    @classmethod
    def help(cls):
        return ("Use this action to inspect field extension, not as a prerequisite for Optimize Conservative Support Field. Select a closed tetrahedral volume and a varying point scalar. Gradient mode traces field-guided "
                "trajectories toward the build plate; convex mode uses a hull envelope. The runtime reconstructs "
                "an exterior scalar field by FEM vector diffusion and a least-squares gradient fit with fixed model-interface scalar anchors. This is a smoothing/reconstruction solve, not an absence of optimization; optional runtime upward guidance is also supported, but no conservative fixed-head collision objective is solved. The output is useful for inspecting transfer continuity and layer behavior, and is not a drop-in optimized-field folder for Platform-first routing. Z-up inputs are rotated to Y-up and results rotated back. "
                "Outputs are a diagnostic envelope field and model layers; this action does not generate a support "
                "skeleton or printable support solid. No-overhang gradient jobs may need trajectory region=all or "
                "convex mode. For supported 3-axis printing, use Optimize Conservative Support Field, then Create Curved Support Tree and Generate Curved Support Layers. Advanced saved-skeleton workflows can use Run Curved Support Job with a matching saved "
                "progressive skeleton. Input OBJ/VTU, editable job JSON and reports remain in a unique job folder. Actual support and toolpath collision checks remain separate. "
                "The schedule is approximate; a saved job can supply an exact input.layer_values schedule.")

    @classmethod
    def inputMeshTypes(cls):
        return [meshType.TETRA]

    @classmethod
    def inputFieldTypes(cls):
        return "point_scalar"


class RunCurvedSupportJob(AlgorithmBase):
    cooperativeCancellation = True

    class Parameters(BaseModel):
        config_file: Path = Field(default=Path(), title="Curved support job JSON",
            json_schema_extra={"nameFilter": "JSON job (*.json)", "fileMode": "ExistingFile"})
        display_build_axis: Literal["z", "y"] = Field(default="z", title="Display build axis",
            description="Job inputs must already be Y-up. This rotates returned geometry only.")
        output_folder: Path = Field(default=JOBS, title="Output folder", json_schema_extra={"fileMode": "Directory"})

    def run(self, params, **kwargs):
        if not Path(params.config_file).is_file():
            raise ValueError("Select an existing CurvedSupportGenerator job JSON.")
        pipeline = load_job(params.config_file)
        validate_inputs(pipeline)
        self.progress_changed.emit(5)
        result = execute_job(pipeline, new_job(params.output_folder), params.display_build_axis)
        self.progress_changed.emit(100)
        return result

    @classmethod
    def name(cls):
        return "Run Curved Support Job"

    @classmethod
    def introduction(cls):
        return "Run a saved curved-support job, including skeleton sweep, clearance trimming and compatible layer export."

    @classmethod
    def help(cls):
        return ("Use the package's public job JSON (pipeline.input/network/settings). Relative inputs resolve beside "
                "the original JSON. Inputs stay Y-up in mm; display build axis affects results only. All algorithm "
                "settings remain in the JSON, including exact scalar schedules, clearance, branch sizing and caps. "
                "Actual support geometry needs the original matching model and a saved progressive skeleton with "
                "support_centerlines.vtp, module_report.json and summary.json; native app skeletons are not interchangeable. "
                "Set export_compatible_layers=true to return model/support layer collections with restored role metadata. "
                "Torch/einops are needed only for neural checkpoints; Fourier checkpoints require a missing runtime module. "
                "Every run uses a new output folder and preserves inputs. Code/interpreter paths are implicit. "
                "Envelope geometry is diagnostic, not a printable support solid. Inspect summary.json validation and limits.")

    @classmethod
    def inputMeshTypes(cls):
        return None

    @classmethod
    def inputFieldTypes(cls):
        return None


class GenerateCurvedSupportLayers(AlgorithmBase):
    cooperativeCancellation = True

    class Parameters(BaseModel):
        model_config = ConfigDict(allow_inf_nan=False, validate_default=True)
        tree_preview: MESH_INPUT | None = Field(default=None, title="Tree preview (optional)",
            description="Select the result of Preview Curved Support Tree to reuse its saved source and display axis.",
            json_schema_extra={"mesh_type":meshType.SUPPORT_SKELETON, "optional":True})
        skeleton_folder: Path = Field(default=Path(), title="Saved progressive skeleton", description="Used when no tree preview is selected.", json_schema_extra={"fileMode":"Directory"})
        skip_unrooted_contacts: bool = Field(default=True, title="Skip unrooted contacts and continue",
            description="Generate layers from rooted branches only. Omit unfinished branches without changing the saved tree. Skipped contacts remain unsupported and are recorded in the report.")
        tetrahedral_volume: Path = Field(default=Path(), title="Matching model field (Y-up VTU)",
            description="Carried forward automatically for a tree made by Create Curved Support Tree. Otherwise choose its matching Y-up all-tetra volume.",
            json_schema_extra={"fileMode":"ExistingFile", "nameFilter":"Tetrahedral field (*.vtu)"})
        scalar_name: str = Field(default="scalar", min_length=1, title="Point scalar array")
        layer_values: Path = Field(default=Path(), title="Scalar bounds / sampled schedule (optional)",
            description="Leave unset for automatic bounds. Online stepping uses a supplied schedule's endpoints; sampled stepping refines its levels for support. Saved refinement jobs can supply an explicit shared schedule.",
            json_schema_extra={"fileMode":"ExistingFile", "nameFilter":"Scalar schedule (*.txt);;All files (*)"})
        shared_layer_values: Path = Field(default=Path(), title="Exact shared scalar schedule (optional)",
            description="Use every supplied scalar level for BOTH model and support, without automatic stepping. Only reuse a schedule with its matching field and pose. Normal-height and backing checks remain active.",
            json_schema_extra={"fileMode":"ExistingFile", "nameFilter":"Scalar schedule (*.txt);;All files (*)"})
        reinforcement_posts_file: Path = Field(default=Path(), title="Bed reinforcement posts (optional JSON)",
            description="Load checked bed-connected posts. File frame must be support-internal-y-up-mm. Each post specifies center_xz, top_y and radius. Whole-post model clearance is checked before extraction.",
            json_schema_extra={"fileMode":"ExistingFile", "nameFilter":"Bed reinforcements (*.json)"})
        clearance: float = Field(default=.4, ge=0, title="Model clearance (mm)", description="A selected tree supplies its saved clearance automatically. For folder input, must match clearance_mm in the report.")
        branch_diameter: float = Field(default=2.4, gt=0, title="Minimum branch diameter (mm)")
        gradual_widening: bool = Field(default=True, title="Gradually widen branches toward bed",
            description="Combine contact-count sizing with Bambu-style widening by vertical distance below the highest contributing contact. The maximum trunk diameter still applies.")
        branch_diameter_angle: float = Field(default=5, ge=0, le=15, title="Branch widening angle (degrees)",
            description="Used only when gradual widening is enabled. Zero adds no widening; larger values reach the trunk diameter cap sooner.")
        maximum_trunk_diameter: float = Field(default=5, gt=0, title="Model-footed trunk diameter cap (mm)",
            description="Cap for branches ending on the model. Must be at least the minimum branch diameter. Contact tips keep their separate radius.")
        maximum_platform_trunk_diameter: float = Field(default=8, gt=0, title="Platform trunk diameter cap (mm)",
            description="Separate cap for branches rooted at the build plate. Actual thickness follows contact count and optional gradual widening; this does not force every branch to this diameter.")
        tip_radius: float = Field(default=.6, gt=0, title="Contact tip radius (mm)")
        contact_layers_below: int = Field(default=3, ge=0, title="Extra contact layers below tips",
            description="Extend the contact treatment this many preceding scalar layers, only on nearby connected support patches.")
        platform_base_radius_factor: float = Field(default=1.8, ge=0, title="Platform base radius multiplier",
            description="Multiply the local trunk radius at platform roots only. Zero disables the added feet; model-contact roots are unchanged.")
        platform_base_height: float = Field(default=.6, gt=0, title="Platform base height (mm)",
            description="Height of the plate-clipped base primitive. The lower face stays horizontal at the build plate.")
        planar_platform_bases: bool = Field(default=True,title="Print platform bases as flat layers",
            description="Slice platform feet in physical horizontal planes, separately from the support scalar field. Print these bases before the field-following layers.")
        platform_base_layer_height: float = Field(default=.2,gt=0,title="Platform base layer height (mm)")
        smooth_support_field_upward: bool = Field(default=True,title="Smooth support field toward build-up",
            description="Keep model anchors and smoothly attract the exterior field toward the build direction; also constrain non-model platform vectors upward.")
        field_upward_length: float = Field(default=5,gt=0,title="Upward field length (mm)",
            description="Smaller values pull more strongly upward away from the part.")
        field_upward_ramp: float = Field(default=5,ge=0,title="Upward transition distance (mm)",
            description="Smoothly introduce upward attraction over this distance from model anchors.")
        envelope_mode: Literal["gradient","convex"] = Field(default="gradient", title="Envelope algorithm")
        support_threshold_angle: float = Field(default=60, gt=0, lt=90, title="Overhang threshold (degrees)")
        spacing: float = Field(default=2, gt=0, title="Envelope grid spacing (mm)")
        tree_spacing: float = Field(default=1, gt=0, title="Support preview grid spacing (mm)",
            description="Resolution of the displayed support solid only. Layer extraction uses the transferred field mesh and independent adaptive refinement.")
        adaptive_layer_tolerance: float = Field(default=.05,gt=0,title="Adaptive layer detail (mm)",
            description="Local outline detail target. Smaller values refine thin features and curved trim boundaries more; model clearance checks remain active.")
        trim_boundary_tolerance_mm: float = Field(default=.025,ge=0,title="Support trimming tolerance (mm)",
            description="Retain a residual cut triangle with a warning only when an inside point certifies its entire area is within this physical distance of valid support. At a 0.4 mm gap, 0.025 mm permits a bound of 0.375 mm minimum gap. Zero restores strict trimming. Does not change layer spacing or the requested gap.")
        correct_layer_scalar: bool = Field(default=False,title='Correct layers onto saved scalar field',
            json_schema_extra={'advanced':True},description='Advanced saved-grid correction. Off keeps the extracted and clearance-trimmed mesh, records scalar approximation error and proceeds to mesh-based paths. On refines/projects to the saved field and enforces its accuracy; use when exact field-backed reconstruction is needed. Geometry, height and backing checks remain active either way.')
        trim_pair_pruning: bool = Field(default=True, title="Accelerate support trimming",
            description="Skip branches whose conservative bounds cannot contain each query point. Retains checked clipping and clearance validation.")
        padding: float = Field(default=4, gt=0, title="Envelope padding (mm)")
        layer_spacing: float = Field(default=.2, gt=0, title="Approximate layer spacing (mm)")
        slicing_mode: Literal['online','sampled'] = Field(default='online',title='Layer stepping',
            description='Online: use current model/support contours and harmonic gradient magnitude to choose the next shared scalar/index, with a sampled support-spacing guard. Sampled: pre-sample support gradients.')
        include_support_gradients: bool = Field(default=True, title="Use support gradients for slicing",
            description="Include actual support gradients in choosing the step. Online mode extracts model/support at each shared scalar; sampled mode preserves the model schedule.")
        support_layer_spacing: float = Field(default=.2, gt=0, title="Target support layer spacing (mm)")
        maximum_support_layer_height: float = Field(default=.5, gt=0, title="Maximum estimated support layer spacing (mm)",
            description="Sampled gradient guard; actual normal intersections and printed backing still need checking.")
        all_layers: bool = Field(default=True, title="Export all layers")
        preview_layers: int = Field(default=5, ge=1, title="Preview layer count (when not all)")
        layer_workers: int = Field(default=8, ge=1, title="Layer workers",
            description="Separate processes handling different layers.")
        vtk_threads_per_worker: int = Field(default=1, ge=1, title="VTK / SDF threads per worker",
            description="VTK threads in each layer process. Windows uses one for reliable native geometry; independent layers still run in parallel. Other systems use the requested budget.")
        display_build_axis: Literal["z","y"] = Field(default="z", title="Display build axis", description="Saved inputs must be Y-up; affects returned geometry only.")
        output_folder: Path = Field(default=JOBS, title="Output folder", json_schema_extra={"fileMode":"Directory"})

        @model_validator(mode='before')
        @classmethod
        def migrate_thread_budget(cls, values):
            if isinstance(values, dict) and 'geometry_threads' in values:
                values = dict(values)
                budget = int(values.pop('geometry_threads'))
                if budget < 1:
                    raise ValueError('Legacy geometry thread budget must be positive.')
                values.setdefault('layer_workers', 1)
                workers = max(1, int(values.get('layer_workers', 1)))
                values.setdefault('vtk_threads_per_worker', max(1, budget // workers))
            return values

        @model_validator(mode='after')
        def validate_trunk_diameter(self):
            if self.include_support_gradients and self.maximum_support_layer_height < self.support_layer_spacing:
                raise ValueError('Maximum support layer spacing must be at least its target spacing.')
            if self.maximum_trunk_diameter < self.branch_diameter:
                raise ValueError('Maximum trunk diameter must be at least the minimum branch diameter.')
            if self.maximum_platform_trunk_diameter < self.branch_diameter:
                raise ValueError('Platform trunk diameter cap must be at least the minimum branch diameter.')
            return self

    def run(self, params, **kwargs):
        folder = params.skeleton_folder.expanduser().resolve()
        display_axis = params.display_build_axis
        clearance = params.clearance
        if params.tree_preview is not None:
            tree = getattr(params.tree_preview, "pv_mesh", None)
            if tree is None or "curved_support_skeleton_source" not in tree.field_data:
                raise ValueError("Select a Curved support tree preview with saved-source metadata, or leave Tree preview empty and select a folder.")
            folder = read_export_path(tree, "curved_support_skeleton_source").resolve()
            display_axis = str(tree.field_data["curved_support_display_axis"][0])
            if display_axis not in ("y", "z"):
                raise ValueError("The selected tree preview has an invalid display axis.")
            if 'curved_support_clearance' in tree.field_data:
                clearance = float(tree.field_data['curved_support_clearance'][0])
        summary_path = folder / "summary.json"
        if not summary_path.is_file():
            raise ValueError("Choose a saved progressive skeleton folder containing summary.json and module_report.json.")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not summary.get("mesh"):
            raise ValueError("Saved skeleton summary.json has no original model mesh path.")
        mesh = Path(summary["mesh"])
        if not mesh.is_absolute():
            raise ValueError("Saved skeleton summary must identify the original model with an absolute mesh path.")
        field_volume = params.tetrahedral_volume
        scalar_name = params.scalar_name
        if field_volume == Path() and summary.get('input', {}).get('field_mode') == 'tetrahedral':
            field_volume = Path(summary['input']['tetrahedral_volume'])
            scalar_name = summary['input'].get('tetrahedral_scalar', 'scalar')
        if not field_volume.is_file():
            raise ValueError("Choose the matching Y-up tetrahedral model field VTU.")
        volume = str(field_volume.resolve())
        inputs = dict(field_mode="tetrahedral", mesh=str(mesh), skeleton_source=str(folder), tree_source=str(folder),
                      tetrahedral_volume=volume, model_volume=volume, tetrahedral_scalar=scalar_name)
        saved_field=summary.get('support_field_source') or summary.get('input',{}).get('support_field_source')
        if saved_field:inputs['support_field_source']=saved_field
        if params.layer_values != Path():
            inputs["layer_values"] = str(params.layer_values.resolve())
        if params.shared_layer_values != Path():
            if params.layer_values != Path():raise ValueError("Choose either an exact shared schedule or scalar bounds, not both.")
            inputs['shared_layer_values']=str(params.shared_layer_values.resolve())
        posts=[]
        if params.reinforcement_posts_file != Path():
            record=json.loads(params.reinforcement_posts_file.read_text(encoding='utf-8-sig'))
            if record.get('frame')!='support-internal-y-up-mm' or not isinstance(record.get('posts'),list):
                raise ValueError('Bed reinforcement JSON needs frame=support-internal-y-up-mm and a posts array.')
            posts=record['posts']
        settings = params.model_dump(exclude={"tree_preview","skeleton_folder","tetrahedral_volume","scalar_name","layer_values",
            "shared_layer_values","reinforcement_posts_file","clearance","display_build_axis","output_folder","gradual_widening","smooth_support_field_upward"})
        if posts:settings['reinforcement_posts']=posts
        settings['branch_sizing'] = 'bambu' if params.gradual_widening else 'preserved'
        settings['field_platform_upward']=params.smooth_support_field_upward
        if not params.smooth_support_field_upward:
            settings.update(field_upward_length=0.,field_upward_ramp=0.)
        settings.update(side_clearance=clearance, contact_gap=clearance, terminal_cap="rounded",
                        support_field_mode="relaxed", export_compatible_layers=True, export_envelope_layers=False,
                        model_query_backend="vtk", build_direction=[0,1,0],
                        geometry_threads=params.layer_workers * params.vtk_threads_per_worker)
        if saved_field:settings['support_preview_spacing']=params.tree_spacing
        if summary.get('input') and summary.get('arguments', {}).get('plate') is not None:
            settings['plate'] = float(summary['arguments']['plate'])
        pipeline = {"input":inputs, "settings":settings}
        validate_inputs(pipeline)
        self.progress_changed.emit(5)
        results = execute_job(pipeline, new_job(params.output_folder), display_axis)
        self.progress_changed.emit(100)
        return results

    @classmethod
    def name(cls):
        return "Generate Curved Support Layers"

    @classmethod
    def introduction(cls):
        return "Sweep a saved tree and export shared model/support layers, reusing its optimized field when available."

    @classmethod
    def help(cls):
        return ("Select a Tree preview from the previous stage, or choose a saved progressive skeleton folder. "
                "An optimized support field linked to the tree is reused as original trilinear voxels, without reconstruction. "
                "Envelope spacing and upward reconstruction controls apply only to older jobs without that field. "
                "and supply its matching Y-up tetrahedral model field if it is not already recorded. A created tree supplies its field, clearance, folder "
                "and display axis automatically; generation uses the original saved skeleton rather than edits to its display copy. The original model "
                "path is read from the skeleton summary. This reuses validated skeleton branches; it does not plan a new tree. "
                "Clearance must match the saved module report. Rounded ends and uniform clearance are required by this "
                "workflow. Branch diameter and tip radius control the sweep, envelope spacing controls field reconstruction, "
                "and support preview spacing controls only the displayed solid. Layers use the transferred field mesh directly with local adaptive refinement; "
                "Adaptive layer detail controls outline refinement. Leave Layer values empty to derive a shared "
                "schedule covering both model and transferred support fields. A supplied scalar schedule must also "
                "cover the support field below/above the model range. Returns the support solid, diagnostic field and separate compatible model/support "
                "layer collections. Every run retains JSON manifests and OBJ files for the projected toolpath pipeline. "
                "Enable Skip unrooted contacts and continue to omit unfinished components and slice the rooted forest. "
                "The saved tree is preserved and excluded contact ids are recorded; those contacts remain unsupported. "
                "For checkpoint fields or research settings, use Run Curved Support Job. Saved inputs "
                "must already be Y-up; display build axis rotates only the results. This pipeline is experimental.")

    @classmethod
    def inputMeshTypes(cls):
        return None

    @classmethod
    def inputFieldTypes(cls):
        return None
