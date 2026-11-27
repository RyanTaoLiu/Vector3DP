"""A1-only bare export and standalone Bambu packaging adapter."""
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from algorithms.algorithmBase import AlgorithmBase
from algorithms.toolpathGeneration.projectedToolpaths import _BUNDLE, default_pipeline_python
from utils.globalVars import BASE_DIR
from utils.meshType import meshType
from utils.projectedPipeline import run_cli
from utils.bambuExport import export_a1_job, archive_destination, store_export_path


_A1 = _BUNDLE.parent / "standalone_bambu_layer_slicer" / "a1_single_nozzle"
_JOBS = Path(BASE_DIR).resolve()/'data'/'projected_jobs'  # Final exports are persistent.


class BambuA1Export(AlgorithmBase):
    cooperativeCancellation = True

    class Parameters(BaseModel):
        model_config = ConfigDict(allow_inf_nan=False, validate_default=True)
        output_file: Path = Field(default=_JOBS / "bambu_exports" / "A1Job.gcode.3mf", title="Save 3MF as",
                                  description="Choose the final archive name and folder with the Save As picker. Intermediate files are kept in a separate export job folder beside it.",
                                  json_schema_extra={"fileMode": "AnyFile", "acceptMode": "AcceptSave",
                                                     "nameFilter": "Bambu G-code 3MF (*.gcode.3mf);;3MF (*.3mf)",
                                                     "windowTitle": "Save Bambu A1 3MF as"})

        @model_validator(mode="before")
        @classmethod
        def migrate_saved_destination(cls, values):
            if isinstance(values, dict) and "output_file" not in values and ("output_folder" in values or "job_name" in values):
                values = dict(values)
                values["output_file"] = Path(values.get("output_folder", _JOBS / "bambu_exports")) / (values.get("job_name", "A1Job") + ".gcode.3mf")
            return values

        @field_validator("output_file")
        @classmethod
        def validate_destination(cls, value):
            return archive_destination(value)
        reference_3mf: Path = Field(default=_A1 / "reference/A1_sample.gcode.3mf", title="A1 material / startup reference",
                                    description="A1 single-material G-code 3MF supplying startup, shutdown, and thermal settings. Bundled default: 0.4 mm nozzle, PLA, 220 C nozzle / 65 C bed.",
                                    json_schema_extra={"fileMode": "ExistingFile", "nameFilter": "Bambu G-code 3MF (*.gcode.3mf)"})
        center_on_plate: bool = Field(default=True, title="Center on A1 plate",
                                     description="Center selected paths at X128 Y128. If off, preserve model XY relative to plate center.")
        flow_multiplier: float = Field(default=0.92, gt=0, le=2, title="Flow multiplier",
                                       description="Applied once to the selected model/support bead volume during export; 1 means its nominal volume.")
        model_width_from_spacing: bool = Field(default=True, title="Calculate model bead width from spacing",
                                              description="Use path spacing and measured height to set model extrusion without moving paths. Includes all model walls and hatch; the bead can extend farther outside the boundary. Support and ironing retain their explicit widths. Disable for the previous fixed-width calculation.")
        correct_sloped_model_infill: bool = Field(default=True,title='Correct spacing on sloped model infill',
            description='Use the saved surface to calculate physical spacing for qualified interior hatch strips. Requires spacing-derived model extrusion. Walls, turns, holes and unsupported strips retain their existing policy; this is not a machine-clearance certificate.')
        check_support_backing: bool = Field(default=False,title='Check unsupported support runs (warning only)',
            description='Optional support-start diagnostics. Findings warn and continue; disabled checks are not evaluated.',
            json_schema_extra={'advanced': True})
        check_fixed_axis_head: bool = Field(default=False,title='Screen head clearance in layer paths',
            description='Requires your measured fixed-axis head preset. Checks swept bare layer-path moves against earlier finite bead enclosures; possible hits stop export. Assembly approach moves and rotating 5-axis tools are outside this screen.')
        collision_tool_json: Path = Field(default=Path(),title='Fitted head preset (Y-up JSON)',
            description='Used only when print-head clearance checking is enabled. No hardware dimensions are assumed.',
            json_schema_extra={'fileMode':'ExistingFile','nameFilter':'Tool JSON (*.json)'})
        first_layer_speed: float = Field(default=30, gt=0, le=300, title="First layer speed (mm/s)")
        wall_speed: float = Field(default=30, gt=0, le=300, title="Contour speed (mm/s)")
        infill_speed: float = Field(default=30, gt=0, le=300, title="Infill speed (mm/s)")
        travel_speed: float = Field(default=150, gt=0, le=500, title="Travel speed (mm/s)")
        print_acceleration: float = Field(default=500, gt=0, le=10000, title="Print acceleration (mm/s2)")
        travel_lift: float = Field(default=5, gt=0, le=50, title="Travel / layer lift (mm)")
        enable_platform: bool = Field(default=False, title="Add extra planar platform",
                                      description="Add a separate 0.2 mm platform. Leave off for model/support paths that already include platform bases. Adjust the additional Z offset if adding a platform below existing paths.")
        platform_margin: float = Field(default=2, ge=0, le=30, title="Platform margin (mm)")
        model_z_offset: float = Field(default=0., ge=0, le=100, title="Additional model Z offset (mm)",
                                      description="Added once to source path Z. Zero preserves bed-aligned model/support paths; 0.2 mm is usually needed when adding an extra platform below them.")

    def run(self, params, **kwargs):
        source = kwargs["mesh"].pv_mesh
        if 'draft_paths_only' in source.field_data and source.field_data['draft_paths_only'][0]:
            raise ValueError('Draft paths have no computed heights or manufacturing checks. Run Paths and heights before A1 export.')
        values = source.field_data.get("pipeline_heights")
        if values is None or len(values) != 1:
            raise ValueError("Select a toolpath collection produced by Projected Toolpaths or Run Projected Config, with its saved height files still present.")
        from utils.bambuExport import read_export_path
        source_dir = read_export_path(source, 'pipeline_heights').resolve()
        job = export_a1_job(params, source_dir, _BUNDLE, _A1, default_pipeline_python(), self.progress_changed.emit)
        store_export_path(source, "bambu_a1_archive", params.output_file.resolve())
        store_export_path(source, "bambu_a1_job", job)
        store_export_path(source, "bambu_a1_gcode", job / 'final.gcode')
        store_export_path(source, "bambu_a1_motion_report", job / 'motion_verification.json')
        print(f"{getattr(params,'printer_model','Bambu Lab A1')} export complete: {params.output_file.resolve()}")

    @classmethod
    def name(cls):
        return "Bambu A1 3MF"

    @classmethod
    def introduction(cls):
        return "Export bare layer snippets, then assemble a single-material Bambu A1 G-code 3MF. Select a generated toolpath collection."

    @classmethod
    def help(cls):
        return ("Uses the saved processed paths behind the selected collection, including its normals, widths, heights, roles, and travel breaks. "
                "Use Save 3MF as to choose the archive filename and folder. Bare snippets, settings and logs are retained in a separate job folder beside it. Speeds are mm/s; acceleration is mm/s2. "
                "The A1 reference supplies startup/shutdown, material, bed and nozzle temperatures; the default is PLA, 0.4 mm, 220/65 C. "
                "Only material 0 on T0 is supported. The default preserves existing platform bases and source Z. "
                "An optional extra platform is 0.2 mm high; additional model Z offset is independent. "
                "A1 motion/restart checks run before packaging; their report and an exact plain-G-code copy are saved with the export job. "
                "Export uses the saved job, not viewer-only edits. Inspect the generated file in Bambu Studio before printing.")

    @classmethod
    def inputMeshTypes(cls):
        return [meshType.MULTIBLOCK]

    @classmethod
    def inputFieldTypes(cls):
        return None
