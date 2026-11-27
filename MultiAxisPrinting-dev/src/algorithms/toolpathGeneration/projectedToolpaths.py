"""Projected pipeline menu actions; numerical work stays in its own interpreter."""
import json
from pathlib import Path
import importlib.util
import sys
from typing import Literal

import pyvista as pv
from pydantic import BaseModel, ConfigDict, Field, model_validator

from algorithms.algorithmBase import AlgorithmBase
from utils.globalVars import BASE_DIR
from utils.meshType import meshType
from utils.projectedPipeline import export_layers, load_toolpaths, run_cli, transform_vectors
from utils.toolpathRetention import create_job, managed_run, KEEP_TWO
from utils.sessionStorage import job_folder
from utils.layerHeight import AUTO_HEIGHT, detected_height, resolve_nominal_height


_BUNDLE = Path(BASE_DIR).resolve().parent / "external_projected_pipeline"
_JOBS = job_folder('projected_jobs')
AUTO_APPROACH = "Automatic (from layer job)"
AMBIGUOUS_HEIGHT_POLICIES = {'Use nominal height and warn':'nominal_warn',
    'Use threshold and warn':'threshold_warn'}


def interpolation_layers(layers):
    """Recognize analytic curved layers without inventing machine-axis metadata."""
    if layers is None:
        return False
    if 'slicing_method' in layers.field_data and 'guide_interpolation' in layers.field_data['slicing_method']:
        return True
    return isinstance(layers, pv.MultiBlock) and any(interpolation_layers(block) for block in layers if block is not None)


def resolve_planning(params, layers):
    """Resolve the automatic policy at execution too (including non-GUI callers)."""
    if params.planning_approach != AUTO_APPROACH:
        return params
    from utils.fieldProvenance import generator_axes
    surface = generator_axes(layers) == 5 or interpolation_layers(layers)
    return params.model_copy(update=dict(
        planning_approach="Surface-field (experimental)" if surface else "Projected",
        tool_motion="Layer-normal (experimental)" if surface else "Fixed-axis"))


def configure_surface_workflow(config, params):
    """Use one numerical contract for model-only and paired surface planning."""
    document = json.loads(config.read_text(encoding="utf8"))
    document['draft_paths_only'] = getattr(params,'generation_mode','Paths and heights') == 'Draft: paths only'
    if params.tool_motion != "Layer-normal (experimental)":
        config.write_text(json.dumps(document, indent=2), encoding="utf8")
        return
    document.update(
        planning_approach="surface_field" if params.planning_approach.startswith("Surface-field") else "projected",
        tool_motion="layer_normal", height_mode="5axis", model_pattern=params.pattern,
        surface_field=dict(
            infill_backend=params.surface_infill_backend, maximum_normal_height=params.maximum_normal_height,
            waypoint_sampling=dict(chord_error_mm=params.surface_waypoint_error,
                normal_angle_degrees=params.surface_waypoint_normal_angle,
                maximum_spacing_mm=params.surface_waypoint_max_spacing),
            remesh=dict(enabled=params.surface_remesh and params.planning_approach.startswith("Surface-field"),
                target_edge_mm=params.remesh_target_edge, iterations=params.remesh_iterations,
                maximum_deviation_mm=params.remesh_maximum_deviation, feature_angle_deg=params.remesh_feature_angle),
            normal_orientation={"Field gradient (auto)":"field_gradient", "Mesh winding":"mesh_winding",
                                "Reverse winding":"reverse_winding"}[params.normal_orientation]))
    config.write_text(json.dumps(document, indent=2), encoding="utf8")


def default_pipeline_python():
    """Resolve the combined runtime independently of any Conda environment name."""
    from utils.runtimePython import worker_python
    return str(worker_python(('shapely','igl','pymeshlab','numpy','scipy','pyvista')))


def infill_direction_settings(direction, custom_angle=45.0):
    """Use the same layer orientation for dense raster and sparse zig-zag."""
    choices = {
        "Alternate 0° / 90°": ("auto_tangent_alternating", 0.0, 90.0),
        "Alternate 45° / 135°": ("alternating_angle", 45.0, 135.0),
        "Single direction 0°": ("fixed_angle", 0.0, None),
        "Single direction 45°": ("fixed_angle", 45.0, None),
        "Single direction 90°": ("fixed_angle", 90.0, None),
        "Single custom angle": ("fixed_angle", custom_angle, None),
    }
    return choices[direction]


class _PipelineParameters(BaseModel):
    """Code and interpreter locations are application configuration, not job inputs."""

    @property
    def pipeline_folder(self):
        return _BUNDLE

    @property
    def python_executable(self):
        return Path(default_pipeline_python())


def snapshot_model_solid(path, job, build_axis):
    if path == Path():
        return None
    original = pv.read(path)
    if not isinstance(original, (pv.PolyData, pv.UnstructuredGrid)):
        original = original.extract_surface(algorithm='dataset_surface')
    original.points = transform_vectors(original.points, build_axis)
    target = job / ('model_solid.vtu' if isinstance(original, pv.UnstructuredGrid) else 'model_solid.vtp')
    original.save(target)
    return target


class ProjectedToolpaths(AlgorithmBase):
    cooperativeCancellation = True

    class Parameters(_PipelineParameters):
        model_config = ConfigDict(allow_inf_nan=False, validate_default=True)
        generation_mode: Literal['Paths and heights', 'Draft: paths only'] = Field(default='Paths and heights',
            title='Generation mode', description='Draft generates viewable paths and normals without heights, contact-height correction, backing checks or final tool-clearance audits. Machine export is blocked. Run Paths and heights in a new job when ready to finalize. No placeholder heights are created.')
        planning_approach: Literal["Automatic (from layer job)", "Projected", "Surface-field (experimental)"] = Field(default=AUTO_APPROACH, title="Planning approach",
            description="Automatic selects Surface-field and layer-normal heights for recorded 5-axis layers; otherwise Projected and fixed-axis heights. Explicit choices and saved settings are retained. Surface-field is experimental, model-only and machine-export guarded.")
        tool_motion: Literal["Fixed-axis", "Layer-normal (experimental)"] = Field(default="Fixed-axis", title="Tool motion / heights", description="Layer-normal uses nearest earlier surfaces for close points and backward local-normal rays for larger separations. Inspect normals, height limits and travel; machine export is blocked for this experimental workflow.")
        normal_orientation: Literal["Field gradient (auto)", "Mesh winding", "Reverse winding"] = Field(default="Field gradient (auto)", title="Normal direction",description="Use saved slicing-field gradients to orient the layer normals toward increasing scalar. No adjacent-layer guessing. Imported geometry without field gradients requires an explicit winding choice. Uses gradients of the sampled tetrahedral field, not fresh neural-network queries.")

        @classmethod
        def migrate_saved_parameters(cls, values):
            values = dict(values)
            if values.get('ambiguous_height_policy')=='Stop for review':
                values['ambiguous_height_policy']='Use nominal height and warn'
            if values.get('normal_orientation') == 'Layer order (auto)':
                values['normal_orientation'] = 'Field gradient (auto)'
            return values

        @model_validator(mode='before')
        @classmethod
        def migrate_normal_orientation(cls, values):
            return cls.migrate_saved_parameters(values) if isinstance(values, dict) else values
        surface_infill_backend: Literal["vector_heat_stripe", "signed_heat"] = Field(default="vector_heat_stripe", title="Surface infill solver",
            description="Vector heat restores the tested Layer2Gcode surface/hybrid recipe: fast-marching boundary contours plus vector-heat infill. Signed heat remains an explicit alternative. Projected planning ignores this control.")
        surface_remesh: bool = Field(default=False, title="Remesh before Surface-field planning",
            description="Optional isotropic remeshing of copies of the layer meshes. Checks sampled surface/boundary displacement, topology counts and normal signs. Uses remeshed layers for both paths and heights. Does not repair an incorrect neural isosurface or certify collision freedom.")
        remesh_target_edge: float = Field(default=.5, gt=0, title="Remesh target edge length (mm)")
        remesh_iterations: int = Field(default=20, ge=1, title="Remesh iterations")
        remesh_maximum_deviation: float = Field(default=.02, gt=0, title="Remesh maximum sampled deviation (mm)", description="Checks vertices/centroids against original surfaces in both directions and boundary vertices/midpoints against original boundaries. Stops on excess deviation; not a continuous or neural-field error bound.")
        remesh_feature_angle: float = Field(default=30., ge=0, le=180, title="Remesh feature angle (degrees)")
        maximum_normal_height: float = Field(default=.5,gt=0,title="Normal height limit (mm)",description="Experimental height estimates above this value remain reported and unresolved; no clamping.")
        pattern: Literal["hybrid", "sparse", "contours", "raster"] = Field(default="hybrid", title="Toolpath pattern")
        infill_direction: Literal[
            "Alternate 0° / 90°", "Alternate 45° / 135°", "Single direction 0°",
            "Single direction 45°", "Single direction 90°", "Single custom angle",
        ] = Field(default="Alternate 0° / 90°", title="Infill direction",
                  description="Orientation across layers for dense and sparse infill. Alternation uses original main-layer index parity. Contours-only ignores this setting.")
        custom_angle: float = Field(default=45.0, ge=-180, le=180, title="Custom infill angle (degrees)",
                                    description="Used only for Single custom angle. Measured from +X in the host XY plane for Z-up, or XZ plane for Y-up.")
        spacing: float = Field(default=0.5, gt=0, title="Toolpath spacing / width (mm)",
                               description="Contour offset spacing and nominal bead width for contours and infill. Sparse infill pitch is width / density.")
        resample_spacing: float = Field(default=0.5, gt=0, title="Waypoint spacing (mm)",
                                        description="Initial sampling along contours and infill. Projected reduction uses the advanced maximum straight waypoint span and error limits. Surface-field reduction uses its separate maximum-spacing and error limits; curved details retain closer points.")
        order_nearby_patches: bool = Field(default=True, title='Order nearby patches',
            description='Standard planning step: complete each connected patch and order nearby patches within the same scalar/main/part group. Preserve bases, repair anchors and internal wall/infill order. All viewers and exporters follow the saved sequence.')
        reduce_waypoints: bool = Field(default=True,title="Reduce redundant waypoints",
            description="Adapt waypoint density before height calculation. Surface-field paths use the advanced chord-error, normal-interpolation and maximum-spacing limits. Preserve corners, seams, widths and print/travel transitions.")
        waypoint_max_spacing: float = Field(default=1.5,gt=0,le=2.,title='Maximum straight waypoint span (mm)',
            description='Projected paths: longer spans on nearly straight regions; curvature and normal changes retain more points.',json_schema_extra={'advanced':True})
        waypoint_chord_error: float = Field(default=.005,gt=0,title='Waypoint chord error (mm)',json_schema_extra={'advanced':True})
        waypoint_normal_angle: float = Field(default=2.,gt=0,lt=90,title='Waypoint normal tolerance (degrees)',json_schema_extra={'advanced':True})
        surface_waypoint_error: float = Field(default=.005, gt=0, allow_inf_nan=False,
            title="Surface waypoint chord error (mm)",
            json_schema_extra={'advanced': True},
            description="Maximum deviation of a reduced chord from the original surface path. Independent of mesh edge size and bead spacing.")
        surface_waypoint_normal_angle: float = Field(default=2., gt=0, lt=90, allow_inf_nan=False,
            title="Surface waypoint normal tolerance (degrees)",
            json_schema_extra={'advanced': True},
            description="Normal interpolation error at removed waypoints. Retains detail where stored normals change rapidly.")
        surface_waypoint_max_spacing: float = Field(default=1., gt=0, allow_inf_nan=False,
            title="Surface maximum waypoint spacing (mm)",
            json_schema_extra={'advanced': True},
            description="Maximum original path length spanned by a reduced segment. Shorter spacing is retained wherever geometry or normals require it.")
        boundary_count: int = Field(default=3, ge=0, title="Number of contours",
                                    description="Requested perimeter count; small regions may fit fewer. Raster-only pattern uses zero.")
        model_half_width_inset: bool = Field(default=False, title="Inset model walls by half bead width",
            description="Move model contour centres inward by half their bead width so the outer bead edge follows the model boundary. Hole contours move into the material too. Infill follows the shifted walls and retains its selected overlap. Inset is measured in the selected planning geometry; raster-only ignores this option.")
        density: float = Field(default=0.25, gt=0, le=1, title="Model sparse infill density (0–1)",
                               description="Model only. Used when Toolpath pattern is sparse, outside solid base/top bands. Inactive for hybrid, contours and raster. 0.25 means 25%. Support contact infill has its own density control.")
        model_infill_wall_overlap: float = Field(default=.1,ge=0,title='Model infill–wall overlap (mm)',description='Requested bead overlap in the selected planning geometry at hatch ends; must not exceed half the wall width.')
        solid_base_layers: int = Field(default=4, ge=0, title="Solid base layers",
                                       description="Number of dense base layers in sparse mode. Set to zero for sparse infill from the first layer.")
        solid_top_layers: int = Field(default=4, ge=0, title="Solid top layers",
                                      description="Number of dense top layers in sparse mode. Set to zero to disable the solid top band.")
        output_folder: Path = Field(default=_JOBS, title="Output folder", description="Each run creates a new job folder here",
                                    json_schema_extra={"fileMode": "Directory"})
        build_axis: Literal["z", "y"] = Field(default="z", title="Build axis")
        layer_workers: int = Field(default=8, ge=1, title="Layer workers")
        native_threads_per_worker: int = Field(default=0, ge=0, le=32,
            title="Native threads per process (0 = automatic)",
            json_schema_extra={'advanced': True},
            description="Projected planner/query thread budget inside each process. Calibration can set this explicitly. Keep processes × threads within the available CPU budget. Zero retains the pipeline's automatic policy.")
        previous_main_window: int = Field(default=2, ge=1, title="Lower layers for height calculation",
                                          description="Search this many preceding main layers for supporting surfaces. Includes all patches within those layers; early layers use those available, then platform fallback where needed.")
        nominal_height_source: Literal['Automatic (from layers)', 'Manual'] = Field(default=AUTO_HEIGHT,
            title='Nominal height source',description='Read the physical nominal target saved by the layer extractor or paired export. No scalar-step or geometric-distance inference. Choose Manual to override; missing metadata leaves the numeric value editable.')
        nominal_layer_height: float = Field(default=0.2, gt=0, title="Nominal slicing height (mm)",
            description="Physical target thickness scales general fallback and platform limits (1.5×). Verified support-normal hits have a separate limit. Do not enter a scalar-field interval.")
        ambiguous_height_policy: Literal['Use nominal height and warn','Use threshold and warn'] = Field(
            default='Use nominal height and warn',title='Missing supporting-layer height',
            description='When no lower surface or nearby platform hit is found, use nominal extrusion height (default) or the general 1.5× nominal cap. Height findings warn and continue; this does not create supporting geometry. Unusable numeric heights use nominal fallback. Coordinates, normals and widths must remain valid.')
        max_verified_support_height: float = Field(default=.5, gt=0, title="Verified support normal height limit (mm)",
            description="Use actual support-to-support normal spacing up to this physical limit. Larger gaps use the selected outlier policy; clamping changes extrusion, not the physical gap. Ambiguous estimates retain the nominal-height fallback.")
        height_outlier_policy: Literal['Clamp and warn','Require layer refinement'] = Field(default='Clamp and warn',
            title='Support height outliers',description='Clamp and warn caps measured support-normal extrusion heights and retains gap diagnostics without automatically inserting layers. Backing and invalid-height checks remain active. Require layer refinement keeps the strict export guard.')
        max_height: float = Field(default=0.0, ge=0, title="Platform fallback cap override (mm; 0 = automatic)",
            description="Zero uses 1.5× nominal slicing height. A positive value is an explicit absolute override. Distant floating regions are still flagged.")
        model_solid: Path = Field(default=Path(), title="Original model solid (optional)",
            description="Closed original mesh or VTU volume for rejecting cross-air fork associations. Model + support exports supply this automatically when available.",
            json_schema_extra={"fileMode": "ExistingFile"})
        platform_value: float = Field(default=0.0, title="Platform height (mm)", description="Build-platform height in the host build axis")

    @classmethod
    def configure_dialog(cls, widget):
        root=widget.param_root
        def refresh(*_):
            automatic=root.child("planning_approach").value()==AUTO_APPROACH
            message=""
            axes=None
            interpolation=False
            if automatic:
                from utils.fieldProvenance import generator_axes
                source=widget.model.get_mesh(widget.mesh_selector.currentText())
                try:
                    axes=generator_axes(source.pv_mesh) if source is not None else None
                    interpolation=interpolation_layers(source.pv_mesh) if source is not None else False
                    message=("Detected guide-interpolation layers: Surface-field + layer-normal heights. " if interpolation else
                             "Detected 5-axis job: Surface-field + layer-normal heights. " if axes==5 else
                             "Detected 3-axis job: Projected + fixed-axis heights. " if axes==3 else
                             "No axis provenance: defaulting to Projected + fixed-axis heights. Choose explicitly if this is a 5-axis job. ")
                except ValueError as error:
                    message=str(error)+" "
                motion="Layer-normal (experimental)" if axes==5 or interpolation else "Fixed-axis"
                if root.child("tool_motion").value()!=motion:
                    root.child("tool_motion").setValue(motion)
            surface=(axes==5 or interpolation if automatic else root.child("planning_approach").value()=="Surface-field (experimental)")
            paired="compatible_folder" in cls.Parameters.model_fields
            if paired and not surface and root.child("tool_motion").value()!="Fixed-axis":
                root.child("tool_motion").setValue("Fixed-axis")
            if surface and root.child("tool_motion").value()!="Layer-normal (experimental)":
                root.child("tool_motion").setValue("Layer-normal (experimental)")
            normal=root.child("tool_motion").value()=="Layer-normal (experimental)"
            root.child("native_threads_per_worker").setOpts(enabled=not surface and not normal)
            root.child("tool_motion").setOpts(enabled=not (surface or automatic or paired))
            root.child("surface_infill_backend").setOpts(enabled=surface)
            root.child("surface_remesh").setOpts(enabled=surface)
            for key in ("surface_waypoint_error", "surface_waypoint_normal_angle", "surface_waypoint_max_spacing"):
                root.child(key).setOpts(enabled=surface and root.child("reduce_waypoints").value())
            for key in ("remesh_target_edge", "remesh_iterations", "remesh_maximum_deviation", "remesh_feature_angle"):
                root.child(key).setOpts(enabled=surface and root.child("surface_remesh").value())
            for key in ('waypoint_max_spacing','waypoint_chord_error','waypoint_normal_angle'):
                root.child(key).setOpts(enabled=not surface and root.child('reduce_waypoints').value())
            root.child("maximum_normal_height").setOpts(enabled=normal)
            root.child("normal_orientation").setOpts(enabled=normal)
            root.child("density").setOpts(enabled=root.child("pattern").value()=="sparse")
            for key in ("nominal_layer_height","ambiguous_height_policy","max_verified_support_height","height_outlier_policy","max_height","model_solid"):
                root.child(key).setOpts(enabled=not normal)
            height_auto=root.child('nominal_height_source').value()==AUTO_HEIGHT
            root.child('nominal_height_source').setOpts(enabled=not normal)
            nominal=None
            if height_auto:
                source=widget.model.get_mesh(widget.mesh_selector.currentText()) if widget.mesh_selector is not None else None
                folder=root.child('compatible_folder').value() if paired else None
                try:
                    nominal=detected_height(getattr(source,'pv_mesh',None),folder)
                    if nominal is not None:
                        if root.child('nominal_layer_height').value()!=nominal:
                            root.child('nominal_layer_height').setValue(nominal)
                        message+=f'Nominal height from layer metadata: {nominal:g} mm. '
                    else:
                        message+='No nominal-height metadata; enter the numeric slicing height or choose Manual. '
                except (ValueError,OSError) as error:
                    message+=str(error)+' Choose Manual to override. '
            root.child('nominal_layer_height').setOpts(enabled=not normal and (not height_auto or nominal is None))
            for key in ("repair_small_support_holes", "support_hole_repair_method", "check_support_backing", "refine_support_heights",
                        "maximum_refinement_passes", "refinement_subdivisions"):
                if key in cls.Parameters.model_fields:root.child(key).setOpts(enabled=not normal)
            if 'check_support_backing' in cls.Parameters.model_fields:
                root.child('repair_support_backing').setOpts(enabled=not normal and root.child('check_support_backing').value())
            if 'support_hole_repair_method' in cls.Parameters.model_fields:
                repair=root.child('repair_small_support_holes').value()
                root.child('support_hole_repair_method').setOpts(enabled=repair and not normal)
                root.child('support_repair_field_source').setOpts(enabled=repair and not normal and
                    root.child('support_hole_repair_method').value()=='Saved field (advanced)')
            draft=root.child('generation_mode').value()=='Draft: paths only'
            root.child('previous_main_window').setOpts(enabled=not draft)
            if draft:
                for key in ('maximum_normal_height','nominal_height_source','nominal_layer_height','ambiguous_height_policy','max_verified_support_height','height_outlier_policy','max_height',
                            'previous_main_window','check_support_backing','repair_support_backing','refine_support_heights',
                            'maximum_refinement_passes','refinement_subdivisions'):
                    if key in cls.Parameters.model_fields:root.child(key).setOpts(enabled=False)
                widget.intro.setText(message+'Draft paths only: heights, contact-height correction, backing and final tool clearance are not evaluated. Save/view paths and normals; machine export is blocked.')
            elif normal:widget.intro.setText(message+"Experimental surface paths and nearest-first heights. Inspect geometry, normals and unresolved heights; no machine export or swept-tool validation. Paired jobs retain roles and order; projected hole/backing repair and automatic gap refinement are unavailable in this mode.")
            else:widget.intro.setText(message+cls.introduction())
        root.child("planning_approach").sigValueChanged.connect(refresh)
        root.child('nominal_height_source').sigValueChanged.connect(refresh)
        if 'compatible_folder' in cls.Parameters.model_fields:
            root.child('compatible_folder').sigValueChanged.connect(refresh)
        root.child('generation_mode').sigValueChanged.connect(refresh)
        root.child("tool_motion").sigValueChanged.connect(refresh)
        root.child("surface_remesh").sigValueChanged.connect(refresh)
        root.child("reduce_waypoints").sigValueChanged.connect(refresh)
        root.child("pattern").sigValueChanged.connect(refresh)
        for key in ('repair_small_support_holes','support_hole_repair_method','check_support_backing'):
            if key in cls.Parameters.model_fields:root.child(key).sigValueChanged.connect(refresh)
        widget.mesh_selector.currentTextChanged.connect(refresh)
        refresh()

    @managed_run
    def run(self, params, **kwargs):
        source = kwargs.get("mesh")
        if source is None or not isinstance(getattr(source, "pv_mesh", None), pv.MultiBlock):
            raise ValueError("Select a sliced-layer collection before generating toolpaths.")
        params = resolve_nominal_height(params,source.pv_mesh)
        params = resolve_planning(params, source.pv_mesh)
        if params.planning_approach=="Surface-field (experimental)" and params.tool_motion!="Layer-normal (experimental)":
            raise ValueError("Surface-field planning currently requires Layer-normal (experimental) heights.")
        if params.model_infill_wall_overlap>params.spacing*.5:raise ValueError('Model overlap must not exceed half the wall width.')
        bundle, python = params.pipeline_folder, params.python_executable
        if params.planning_approach.startswith("Surface-field"):
            from utils.runtimePython import worker_python
            python=Path(worker_python(("shapely","igl","pymeshlab","numpy","scipy","pyvista","potpourri3d")))
        # Snapshot input geometry so GUI edits cannot mutate a running job.
        layers = source.pv_mesh.copy(deep=True)
        run_cli(bundle, python, "doctor")
        job = create_job(params)
        print(f"Projected toolpath job: {job}")
        export_layers(layers, job / "input_layers", params.build_axis, require_projection=params.planning_approach=="Projected",
                      preserve_field_gradients=params.tool_motion=="Layer-normal (experimental)")
        solid_input=params.model_solid
        if solid_input==Path() and 'interpolation_model_source' in layers.field_data:
            from utils.bambuExport import read_export_path
            solid_input=read_export_path(layers,'interpolation_model_source')
        solid = snapshot_model_solid(solid_input, job, params.build_axis) if params.tool_motion=="Fixed-axis" and params.generation_mode!='Draft: paths only' else None
        config = job / "config.json"
        axis_mode, angle, alternate = infill_direction_settings(params.infill_direction, params.custom_angle)
        # The Z-up adapter reflects the projected plane: host +XY angle maps to -XZ.
        if params.build_axis == "z":
            angle = -angle
            alternate = -alternate if alternate is not None else None
        run_cli(bundle, python, "init-config", "--config", config, "--input-surfaces", job / "input_layers",
                "--output-root", job / "outputs", "--model-pattern", params.pattern,
                "--spacing", params.spacing, "--resample-spacing", params.resample_spacing,
                "--boundary-count", params.boundary_count, "--density", params.density,
                "--layer-workers", params.layer_workers,
                "--axis-mode", axis_mode, "--hatch-angle-degrees", angle,
                # Sparse scans start along Z; dense angled scans start along X.
                "--set", f"hybrid_contours.planar_infill.angle_degrees={angle - 90.0}",
                "--set", f"hybrid_contours.planar_infill.alternate_angle_degrees={alternate - 90.0 if alternate is not None else 'null'}",
                "--set", f"hybrid_contours.parallel_spacing={params.spacing}",
                "--set", f"hybrid_contours.parallel_resample_spacing={params.resample_spacing}",
                "--set", f"hybrid_contours.planar_infill.solid_base_main_layers={params.solid_base_layers}",
                "--set", f"hybrid_contours.planar_infill.solid_top_main_layers={params.solid_top_layers}",
                "--set", f"hybrid_contours.infill_wall_overlap={params.model_infill_wall_overlap}",
                "--set", f"hybrid_contours.model_half_width_inset={json.dumps(params.model_half_width_inset)}",
                "--set", f"hybrid_contours.point_reduction.enabled={json.dumps(params.reduce_waypoints)}",
                "--set", f"hybrid_contours.point_reduction.max_spacing_factor={params.waypoint_max_spacing/params.resample_spacing}",
                "--set", f"hybrid_contours.point_reduction.chord_error_mm={params.waypoint_chord_error}",
                "--set", f"hybrid_contours.point_reduction.normal_angle_degrees={params.waypoint_normal_angle}",
                "--set", f"toolpath_ordering.enabled={json.dumps(params.order_nearby_patches)}",
                "--set", f"heights_3axis.previous_main_window={params.previous_main_window}",
                "--set", f"heights_3axis.nominal_layer_height={params.nominal_layer_height}",
                "--set", f"heights_3axis.support_validation.ambiguous_height_policy={json.dumps(AMBIGUOUS_HEIGHT_POLICIES[params.ambiguous_height_policy])}",
                "--set", f"heights_3axis.support_validation.max_verified_support_height={params.max_verified_support_height}",
                "--set", f"heights_3axis.support_validation.height_outlier_policy={json.dumps('clamp_warn' if params.height_outlier_policy=='Clamp and warn' else 'require_refinement')}",
                "--set", f"heights_3axis.max_height={params.max_height if params.max_height > 0 else 'null'}",
                "--set", f"heights_3axis.support_validation.model_solid={json.dumps(str(solid) if solid else None)}",
                "--set", f"heights_3axis.platform_value={params.platform_value}",
                *(["--set", f"execution.native_threads_per_worker={params.native_threads_per_worker}"]
                  if params.native_threads_per_worker else []))
        configure_surface_workflow(config, params)
        self.progress_changed.emit(10)
        result = run_cli(bundle, python, "run", config)
        if not result:
            raise RuntimeError(f"Pipeline returned no run report. Job: {job}")
        blocks = load_toolpaths(result['outputs'].get('draft_paths') or result['outputs']['heights'], params.build_axis)
        from utils.bambuExport import store_export_path
        store_export_path(blocks,'pipeline_config',config)
        store_export_path(blocks,'pipeline_report',result['report_file'])
        label='Draft paths ready; heights and manufacturing checks not evaluated' if params.generation_mode=='Draft: paths only' else 'Projected toolpaths ready'
        print(f"{label}. Config: {config}\nReport: {result['report_file']}")
        self.progress_changed.emit(100)
        return blocks

    @classmethod
    def name(cls):
        return "Projected Toolpaths"

    @classmethod
    def introduction(cls):
        return "Generate model toolpaths from a sliced-layer collection. Choose Projected or Surface-field (experimental), pattern and height settings."

    @classmethod
    def help(cls):
        return ("Select a Slicer layer collection or numeric <main>_<sub> imported layers. "
                "Automatic selects Surface-field and layer-normal heights for 5-axis jobs and guide-interpolation layers; 3-axis or unknown selects Projected and fixed-axis heights. Unknown provenance is shown in the dialog. Explicit saved choices remain unchanged. "
                "Surface-field reuses the mesh boundary-distance and signed/vector-heat solvers and requires experimental layer-normal heights. "
                "Optional Remesh before Surface-field planning runs isotropic remeshing on saved copies, with target edge length, iterations, feature angle and sampled deviation checks. Paths and heights both use those audited copies; original layers are retained. This does not validate or repair the neural isosurface. "
                "Normal direction uses retained slicing-field gradients, with explicit winding choices for imported layers lacking gradients. It does not infer orientation from nearest points on preceding layers. "
                "Adaptive surface waypoint reduction starts with triangle-crossing paths and bounds 3D chord deviation, stored-normal interpolation error and segment arc length. Defaults are 0.005 mm, 2 degrees and 1 mm. It preserves existing retained positions/normals, sharp turns, seams and separate strands. Disable Reduce redundant waypoints to retain all sampled crossings. Saved raw configs without surface_field.waypoint_sampling keep legacy collinear reduction. "
                "Normal height limit flags large gaps without clamping. Fixed-axis fallback controls are disabled in layer-normal mode. "
                "A1/bare machine export is blocked for experimental normal-mode jobs. "
                "Toolpath spacing / width sets contour spacing and nominal bead width. Point distance controls "
                "sampling along contours and infill independently of width. Number of contours sets the requested "
                "perimeter count (ignored for raster-only). Sparse infill density is a fraction from 0 to 1; "
                "Inset model walls by half bead width moves wall centres inward and preserves the selected infill overlap. "
                "solid base/top layer counts select dense bands in sparse mode. "
                "Infill direction selects alternating 0/90 or 45/135 degree layers, or one fixed angle across all layers. "
                "Custom angle is used only by Single custom angle. Contours-only ignores infill direction. "
                "Lower layers for height calculation sets how many preceding main layers supply supporting surfaces. "
                "Z-up geometry is rotated to Y-up for the pipeline and rotated back for display. "
                "Each run retains OBJ inputs, layer mapping, editable config, raw/processed paths and logs. "
                "Travel edges are excluded from extrusion lines. Pipeline code and Python are located automatically. "
                "Use Run Projected Config for advanced settings and compatible support/model exports. "
                "This action generates paths and heights, not assembled machine G-code.")

    @classmethod
    def inputMeshTypes(cls):
        return [meshType.MULTIBLOCK, meshType.SLICED_LAYERS]

    @classmethod
    def inputFieldTypes(cls):
        return None


class ProjectedModelSupportToolpaths(ProjectedToolpaths):
    """Manifest-preserving route for one-material model and support jobs."""

    class Parameters(ProjectedToolpaths.Parameters):
        planning_approach: Literal["Projected", "Surface-field (experimental)"] = Field(default="Projected",title="Planning approach",description="Surface-field reuses the model-only surface solvers for BOTH parts, retaining the paired schedule and support roles. Requires experimental layer-normal diagnostics; machine export is blocked.")
        tool_motion: Literal["Fixed-axis", "Layer-normal (experimental)"] = Field(default="Fixed-axis",title="Tool motion / heights")
        compatible_folder: Path = Field(default=Path(), title="Model + support export folder (optional)",
            description="Leave unset when selecting Model layers or Support layers from a curved-support job. Both parts are read automatically from that saved job.",
            json_schema_extra={"fileMode":"Directory"})
        support_width: float = Field(default=.5, gt=0, title="Support nominal / hatch bead width (mm)",description='Hollow walls, hatch beads and platform paths use this width. Infilled contact patches can use a separate wall width below.')
        filled_support_wall_width: float = Field(default=.4,ge=0,title='Wall width on infilled support patches (mm; 0 = same)',description='Only patches with actual contact infill use this narrower wall. Hollow support walls and hatch beads retain Support bead width. The outer wall edge stays aligned.')
        support_infill_wall_overlap: float = Field(default=.1,ge=0,title='Support infill–wall overlap (mm)')
        support_contours: int = Field(default=1, ge=1, title="Regular support contours")
        regular_support_infill: bool = Field(default=True, title="Fill regular support interiors", description="Add infill inside support walls to back later strands. The default is 15%; height checks and the optional support-start screen are separate controls.")
        regular_support_density: float = Field(default=.15, gt=0, le=1, title="Regular support infill density (0–1)")
        platform_contours: int = Field(default=3, ge=1, title="Platform support contours")
        contact_contours: int = Field(default=1, ge=1, title="Contact support contours",description='The preset can replace one inner contour with infill, retaining at least one wall. Set both regular and contact counts to 1 for a consistent single wall.')
        reduce_contact_contour_for_infill: bool = Field(default=False,title='Replace an inner contact wall with infill')
        contact_density: float = Field(default=.35, gt=0, le=1, title="Support contact infill density (0–1)",
            description="Support contact patches only, above Minimum contact infill area. Independent of regular support and model infill. Platform bases use dense filling. 0.25 means 25%.")
        contact_flow: float = Field(default=1, gt=0, le=1, title="Contact infill flow multiplier")
        contact_min_fill_area: float = Field(default=5, ge=0, title="Minimum contact infill area (mm²)",
            description="Smaller contact patches retain contours only.")
        repair_small_support_holes: bool = Field(default=True,title='Repair small support holes (Projected)',
            description='Optional repair of small, model-distant holes. Mesh interpolation uses existing boundary heights and needs no scalar field. Requires the original closed model for clearance checks. Protected holes and source meshes are preserved; the support-start screen is optional.')
        support_hole_repair_method: Literal['Mesh interpolation','Saved field (advanced)'] = Field(default='Mesh interpolation',
            title='Small-hole height reconstruction',description='Mesh interpolation triangulates each approved hole from its own boundary vertices. Saved field reconstructs heights from the matching optimized scalar and can resolve validated facet conflicts; it requires field/mesh agreement.')
        check_support_backing: bool = Field(default=False,title='Check unsupported support runs (warning only)',
            description='Optional chronological support-start screen. Findings warn and continue. Off for course exercises; disabled checks are recorded as not evaluated.',
            json_schema_extra={'advanced': True})
        repair_support_backing: bool = Field(default=False,title='Repair support starts at existing anchors',
            description='Optional seam reversal or splitting at an already supported point, useful with infilled supports. Adds no new material. Requires the optional unsupported-run check. Findings warn and continue.')
        support_repair_field_source: Path = Field(default=Path(),title='Saved support field for repair (optional)',
            description='Normally read from the paired-layer job. Older exports can supply the saved optimized support field folder; this is input data, not a code folder.',
            json_schema_extra={'fileMode':'Directory'})
        refine_support_heights: bool = Field(default=False,title='Repair backing by inserting shared layers',description='Optional repair for failed backing, or height outliers under Require layer refinement. Repeats model/support extraction and paths using the saved optimized field/tree. Clamp and warn never inserts layers solely for height outliers.')
        maximum_refinement_passes: int = Field(default=2,ge=1,le=4,title='Maximum layer refinement passes')
        refinement_subdivisions: int = Field(default=4,ge=2,le=8,title='Subdivisions of affected scalar intervals')

    def run(self, params, **kwargs):
        if params.planning_approach.startswith("Surface-field") and params.tool_motion!="Layer-normal (experimental)":
            raise ValueError("Surface-field planning requires Layer-normal (experimental) heights.")
        if params.planning_approach=="Projected" and params.tool_motion!="Fixed-axis":
            raise ValueError("Paired Projected planning requires Fixed-axis heights. Choose Surface-field for paired layer-normal inspection.")
        if params.generation_mode=='Draft: paths only':
            return self._run_once(params, **kwargs)
        if params.tool_motion=="Layer-normal (experimental)":
            # The fixed-axis refiner reads batch_3axis diagnostics. Do not send
            # experimental ray misses into that incompatible repair workflow.
            return self._run_once(params, **kwargs)
        from utils.bambuExport import read_export_path
        from utils.supportWorkflow import refine_paired_layers,backing_findings
        from utils.curvedSupport import load_results
        current=params;refined=None
        for attempt in range(params.maximum_refinement_passes+1):
            blocks=self._run_once(current,**kwargs)
            over=int(blocks.field_data['support_normal_over_limit_points'][0])
            if params.height_outlier_policy=='Clamp and warn':over=0
            heights=read_export_path(blocks,'pipeline_heights')
            unbacked=backing_findings(heights) if params.check_support_backing else []
            if not (over or unbacked) or not params.refine_support_heights:break
            if attempt>=params.maximum_refinement_passes:
                print(f'WARNING: {over} excessive support heights and {len(unbacked)} unbacked runs remain after bounded refinement.',flush=True)
                break
            root=read_export_path(blocks,'compatible_export');heights=read_export_path(blocks,'pipeline_heights')
            refined=refine_paired_layers(root,heights,heights.parent.parent/f'height_refinement_{attempt+1}',subdivisions=params.refinement_subdivisions)
            current=params.model_copy(update=dict(compatible_folder=refined))
        if refined:
            axis=str(blocks.field_data['host_build_axis'][0])
            return dict(Toolpaths=blocks,**load_results(refined,axis))
        return blocks

    @managed_run
    def _run_once(self, params, **kwargs):
        if params.model_infill_wall_overlap>params.spacing*.5:raise ValueError('Model overlap must not exceed half the wall width.')
        if params.filled_support_wall_width>params.support_width:raise ValueError('Filled support wall width must not exceed nominal support width.')
        if params.support_infill_wall_overlap>params.support_width*.5:raise ValueError('Support overlap must not exceed half the infill width.')
        if params.support_infill_wall_overlap>(params.filled_support_wall_width or params.support_width):raise ValueError('Support overlap must not exceed the filled wall width.')
        from utils.bambuExport import read_export_path
        root=params.compatible_folder
        axis=params.build_axis
        source=getattr(kwargs.get('mesh'),'pv_mesh',None)
        if root==Path() and source is not None and 'compatible_export' in source.field_data:
            root=read_export_path(source,'compatible_export')
            if 'curved_support_display_axis' in source.field_data:
                axis=str(source.field_data['curved_support_display_axis'][0])
        root=root.expanduser().resolve()
        for name in ('compatible_export.json','model_layer_manifest.json','support_layer_manifest.json'):
            if not (root/name).is_file():
                raise ValueError('Select curved-support Model layers / Support layers, or choose their compatible export folder.')
        records=json.loads((root/'support_layer_manifest.json').read_text(encoding='utf-8'))
        if not records or any(r.get('role_classification')!='connected_patch_endpoint_proximity_v1' for r in records):
            raise ValueError('This export predates spatial support classification. Regenerate support layers from the saved tree, then select the new result.')
        from utils.supportWorkflow import paired_geometry_metadata
        report=paired_geometry_metadata(root)
        params=resolve_nominal_height(params,source,root)
        models=json.loads((root/'model_layer_manifest.json').read_text(encoding='utf-8'))
        print(f'Combined source: {root}\nLoading BOTH parts: {len(models)} model surface(s), '
              f'{len(records)} support surface(s). The selected collection identifies this saved job.',flush=True)
        job=create_job(params)
        config=job/'config.json'
        normal=params.tool_motion=="Layer-normal (experimental)"
        solid=snapshot_model_solid(params.model_solid,job,axis) if not normal and (params.generation_mode!='Draft: paths only' or params.repair_small_support_holes) else None
        python=params.python_executable
        if params.planning_approach.startswith("Surface-field"):
            from utils.runtimePython import worker_python
            python=Path(worker_python(("shapely","igl","pymeshlab","numpy","scipy","pyvista","potpourri3d")))
        mode,angle,alternate=infill_direction_settings(params.infill_direction,params.custom_angle)
        if axis=='z':
            angle=-angle;alternate=-alternate if alternate is not None else None
        overrides={
            'hybrid_contours.planar_infill.angle_degrees':angle-90,
            'hybrid_contours.planar_infill.alternate_angle_degrees':alternate-90 if alternate is not None else None,
            'hybrid_contours.parallel_spacing':params.spacing,
            'hybrid_contours.infill_wall_overlap':params.model_infill_wall_overlap,
            'hybrid_contours.model_half_width_inset':params.model_half_width_inset,
            'hybrid_contours.point_reduction.enabled':params.reduce_waypoints,
            'hybrid_contours.point_reduction.max_spacing_factor':params.waypoint_max_spacing/params.resample_spacing,
            'hybrid_contours.point_reduction.chord_error_mm':params.waypoint_chord_error,
            'hybrid_contours.point_reduction.normal_angle_degrees':params.waypoint_normal_angle,
            'toolpath_ordering.enabled':params.order_nearby_patches,
            'support_paths.point_reduction.enabled':params.reduce_waypoints,
            'support_paths.point_reduction.max_spacing_factor':params.waypoint_max_spacing/params.resample_spacing,
            'support_paths.point_reduction.chord_error_mm':params.waypoint_chord_error,
            'support_paths.point_reduction.normal_angle_degrees':params.waypoint_normal_angle,
            'hybrid_contours.parallel_resample_spacing':params.resample_spacing,
            'hybrid_contours.planar_infill.solid_base_main_layers':params.solid_base_layers,
            'hybrid_contours.planar_infill.solid_top_main_layers':params.solid_top_layers,
            'heights_3axis.previous_main_window':params.previous_main_window,
            'heights_3axis.nominal_layer_height':params.nominal_layer_height,
            'heights_3axis.support_validation.ambiguous_height_policy':AMBIGUOUS_HEIGHT_POLICIES[params.ambiguous_height_policy],
            'heights_3axis.support_validation.max_verified_support_height':params.max_verified_support_height,
            'heights_3axis.support_validation.height_outlier_policy':'clamp_warn' if params.height_outlier_policy=='Clamp and warn' else 'require_refinement',
            'heights_3axis.max_height':params.max_height if params.max_height > 0 else None,
            'heights_3axis.platform_value':report.get('plate',report.get('build_plate_projection_mm',params.platform_value)),
            'heights_3axis.contact_support_height.gap':report['contact_gap'],
            'support_paths.width':params.support_width,
            'support_paths.resample_spacing':params.resample_spacing,
            'support_paths.min_resample_spacing':min(.08,params.resample_spacing),
            'support_paths.regular.contour_count':params.support_contours,
            'support_paths.regular.infill_enabled':params.regular_support_infill,
            'support_paths.regular.density':params.regular_support_density,
            'support_paths.platform.contour_count':params.platform_contours,
            'support_paths.contact.contour_count':params.contact_contours,
            'support_paths.contact.reduce_contour_for_infill':params.reduce_contact_contour_for_infill,
            'support_paths.contact.filled_wall_width':params.filled_support_wall_width or params.support_width,
            'support_paths.contact.density':params.contact_density,
            'support_paths.contact.flow_ratio':params.contact_flow,
            'support_paths.contact.min_fill_area':params.contact_min_fill_area,
            'support_paths.contact.angle_degrees':angle,
            'support_paths.contact.alternate_angle_degrees':alternate,
            'support_paths.platform.infill_wall_overlap':min(.05,params.support_width*.1),
            'support_paths.contact.infill_wall_overlap':params.support_infill_wall_overlap,
            'support_paths.hole_repair.enabled':params.repair_small_support_holes and not normal,
            'support_paths.hole_repair.method':'mesh' if params.support_hole_repair_method=='Mesh interpolation' else 'field',
            'support_paths.backing_check.enabled':params.check_support_backing and not normal,
            'support_paths.backing_repair.enabled':params.repair_support_backing and params.check_support_backing and not normal,
            'support_paths.hole_repair.field_source':str(params.support_repair_field_source.resolve()) if params.support_repair_field_source!=Path() else None,
        }
        if solid:
            overrides['heights_3axis.support_validation.model_solid']=str(solid)
        if params.native_threads_per_worker:
            overrides['execution.native_threads_per_worker']=params.native_threads_per_worker
        args=[]
        for key,value in overrides.items():args.extend(('--set',f'{key}={json.dumps(value)}'))
        run_cli(params.pipeline_folder,python,'doctor')
        run_cli(params.pipeline_folder,python,'init-config','--pipeline','support-model',
            '--config',config,'--export-root',root,'--output-root',job/'outputs',
            '--model-pattern',params.pattern,'--spacing',params.spacing,'--resample-spacing',params.resample_spacing,
            '--boundary-count',params.boundary_count,'--density',params.density,'--layer-workers',params.layer_workers,
            '--axis-mode',mode,'--hatch-angle-degrees',angle,*args)
        configure_surface_workflow(config, params)
        self.progress_changed.emit(10)
        result=run_cli(params.pipeline_folder,python,'run',config)
        if not result:raise RuntimeError(f'Combined pipeline returned no report: {job}')
        blocks=load_toolpaths(result['outputs'].get('draft_paths') or result['outputs']['heights'],axis)
        from utils.bambuExport import store_export_path
        store_export_path(blocks,'pipeline_config',config)
        store_export_path(blocks,'pipeline_report',result['report_file'])
        store_export_path(blocks,'compatible_export',root)
        self.progress_changed.emit(100)
        return blocks

    @classmethod
    def name(cls):
        return 'Projected Model + Support Toolpaths'

    @classmethod
    def introduction(cls):
        return 'Select either Model layers or Support layers: BOTH parts are planned together. Choose Projected or Surface-field (experimental).'

    @classmethod
    def help(cls):
        return ('Select either Model layers or Support layers from Generate Curved Support Layers. Both parts are loaded '
                'from the same saved job. Model pattern controls apply to the model; support controls set regular '
                'contours, dense platform filling and contact filling/flow. Connected support patches retain independent '
                'roles. Surface-field reuses the model-only mesh-distance/vector-heat recipe on both parts, including optional remeshing and field-guided normal signs. '
                'Regular supports can retain hollow walls or add interior infill; platform supports are dense and contact infill uses its own density and widths. '
                'Experimental layer-normal jobs are inspection-only: projected hole/backing repairs, contact-gap extrusion correction and automatic gap refinement are not applied; machine export is blocked. '
                'Fixed-axis Projected jobs can be exported with Bambu A1 3MF. Older whole-layer '
                'classifications must be regenerated from the saved tree first. Code and interpreter paths are implicit.')


class RunProjectedConfig(AlgorithmBase):
    cooperativeCancellation = True

    class Parameters(_PipelineParameters):
        model_config = ConfigDict(validate_default=True)
        config_file: Path = Field(default=Path(), title="Job config", json_schema_extra={"nameFilter": "JSON config (*.json)", "fileMode": "ExistingFile"})
        display_build_axis: Literal["z", "y"] = "z"

    def run(self, params, **kwargs):
        config = Path(params.config_file).resolve()
        if not params.config_file or not config.is_file():
            raise ValueError("Select an existing projected pipeline JSON config.")
        from utils.toolpathRetention import pin_path
        pin_path(config, 'Explicitly rerun saved configuration')
        run_cli(params.pipeline_folder, params.python_executable, "doctor")
        result = run_cli(params.pipeline_folder, params.python_executable, "run", config)
        if not result:
            raise RuntimeError("Pipeline returned no run report.")
        blocks = load_toolpaths(result['outputs'].get('draft_paths') or result['outputs']['heights'], params.display_build_axis)
        from utils.bambuExport import store_export_path
        store_export_path(blocks,'pipeline_config',config)
        store_export_path(blocks,'pipeline_report',result['report_file'])
        return blocks

    @classmethod
    def name(cls):
        return "Run Projected Config"

    @classmethod
    def introduction(cls):
        return "Run an existing projected or compatible support/model JSON job and display its toolpaths."

    @classmethod
    def help(cls):
        return ("The config controls all numerical options and input/output paths. Input geometry must already "
                "be Y-up as required by the external pipeline. display_build_axis only rotates returned paths. "
                "A Z-up job created by Projected Toolpaths should use display_build_axis=z. "
                "For support/model jobs supply the pipeline's compatible export and manifests; "
                "ordinary support meshes do not contain the required role and schedule information. "
                "The config's clean_output_dirs setting controls replacement of its output directories.")

    @classmethod
    def inputMeshTypes(cls):
        return None

    @classmethod
    def inputFieldTypes(cls):
        return None
