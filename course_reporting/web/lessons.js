window.COURSE_LESSONS= {
  "package_label": "1 December 2026 — planar pipeline → Fertility fields and layer preview → half A-bracket strength and support → optional T",
  "lessons": [
    {
      "id": "start",
      "model": null,
      "title": "Start here: the interface",
      "question": "Know where the next result comes from.",
      "variants": [],
      "steps": [
        {
          "title": "Get the supplied course files",
          "body": "Open the classified folder below. Start with 01 Planar introduction > Half A model only. Download the core classified ZIP or individual inputs. Under Half A, the completed 8 mm worked project is a separate larger download containing supports, layers and toolpaths.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": "",
          "folder_link": "supplied-files/index.html"
        },
        {
          "title": "Open the interface and make a working project",
          "body": "Launch the extracted cross-platform package with its platform launcher. Use File → Import Mesh to load the chosen model. Save a personal working copy; keep its _files folder beside the project.",
          "menu": "File → Import Mesh…",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Find the model tree, viewer and log",
          "body": "Select the actual input in the model tree. Visibility only changes the display. A name beginning p: selects point data; c: selects cell data. Keep the concise log visible and wait for a stage to finish before continuing.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Follow the pipeline",
          "body": "Preparation → field → support geometry where needed → layers → paths → inspection/export. New upstream results do not silently regenerate old downstream results. Keep useful stages in the scene with distinct names.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Select a preset before making course edits",
          "body": "Selecting a Preset immediately applies its tested settings. Make the exercise overrides afterwards; Reapply selected preset restores the preset-controlled values. Loss switches are under Loss functions. Base band (mm) is under Geometry constraints; numerical loss weights remain under Advanced. Disabled controls show settings that are currently inapplicable.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Follow the course order",
          "body": "1. Half A-bracket: planar field to layers, paths and 3MF. 2. Fertility: five-axis collision optimization, three-field comparison and coarse layer preview. 3. Half A-bracket: one FEA solve, three strength optimizations, then the 8 mm three-axis result through supports to export. T-bracket is optional for later.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Save and compare your results",
          "body": "Use Help > Course Instructions and File > Export Course Result in this course-enabled interface. The guide and reports open locally. Keep using the same application launcher and keep each saved project beside its assets. Each operating system uses its own installed runtime.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        }
      ],
      "notes": [
        "The page is a guide. Computation runs in the desktop interface. Progress checkboxes do not change the saved project.",
        "For path exercises inspect height and support-backing diagnostics separately from field collisions. Unknown checks are not zero. A failed fresh run can still be reported; use the prepared half-A preview for the Bambu Studio discussion."
      ]
    },
    {
      "id": "planar",
      "model": "A-planar",
      "title": "1 · Half A: planar pipeline",
      "question": "See the whole pipeline before optimization.",
      "variants": [],
      "notes": [
        "This demonstration creates a coordinate field, not a neural optimization. The field-to-layer step is intentional.",
        "The model-only export demonstrates the software pipeline. Inspect unsupported overhangs; a 3MF file alone is not print approval."
      ],
      "steps": [
        {
          "title": "Open the half A-bracket model",
          "body": "Download the half-A model below, extract A_half_model.vtu and import it. The application source also includes the same geometry as A_bracket_half_scale_model_only.vtu under data/mesh. Keep the Z-up pose and save a working project. FEA is not needed for this introduction.",
          "menu": "File > Import Mesh",
          "image": null,
          "caption": "",
          "settings": {},
          "check": "",
          "download": "lesson-assets/A_half_model.vtu.zip",
          "download_label": "Download half A model only (ZIP; extract VTU)"
        },
        {
          "title": "Generate a planar field",
          "body": "Select the half model and generate a coordinate field with Axis Z and field name slicer_value. The scalar is s=z. A saved copy is also available below.",
          "menu": "Algorithm > Slicing > Field generation > Model > Analytic > Generate coordinate / planar scalar field",
          "image": null,
          "caption": "",
          "settings": {},
          "check": "",
          "download": "lesson-assets/A_half_planar.vtu.zip",
          "download_label": "Download half A planar field (VTU) (ZIP; extract VTU)"
        },
        {
          "title": "Slice from the field",
          "body": "Select the new model and p:slicer_value; use Extract model layers from scalar field. Start at nominal spacing 0.2 mm. This demonstrates the scalar-field route; do not substitute the direct planar slicer. Inspect the first/last layers and actual spacing.",
          "menu": "Algorithm > Slicing > Layer extraction > Model > Extract model layers from scalar field",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Generate model toolpaths",
          "body": "Select the model layer collection. Use Automatic or Projected, Fixed-axis, 0.5 mm path spacing and the nominal height recorded by the layer job. Inspect contours, infill and the linked height report.",
          "menu": "Algorithm > Slicing > Toolpath planning > Generate model toolpaths",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Export and inspect 3MF",
          "body": "Select the toolpath collection, choose the bundled Bambu A1 export, choose a filename and inspect the resulting G-code 3MF in Bambu Studio. Review warnings; support generation is introduced in exercise 3.",
          "menu": "Algorithm > Post-processing > Printer export > Bambu A1 > Export Bambu A1 G-code 3MF",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        }
      ]
    },
    {
      "id": "fertility",
      "model": "Fertility",
      "title": "2 · Fertility: field and layer preview",
      "question": "How does collision optimization change the support-friendly field relative to planar and collision loss disabled fields?",
      "variants": [
        [
          "Fertility_with_collision",
          "Five-axis · collision loss enabled"
        ],
        [
          "Fertility_without_collision",
          "Five-axis · collision loss disabled"
        ]
      ],
      "steps": [
        {
          "title": "Start with the planar Fertility mesh",
          "body": "Download 1. Start here: planar Fertility mesh. Extract the ZIP and import Fertility_planar_Z_up.vtu using File > Import Mesh. This mesh contains the 3D volume and a flat starting field. It is already tetrahedral and Z-up; keep its pose. Use this model as the input for training. Keep the same workspace open throughout this exercise.",
          "menu": "File > Import Mesh",
          "image": null,
          "caption": "",
          "settings": {},
          "check": "",
          "download": "lesson-assets/Fertility_planar_Z_up.vtu.zip",
          "download_label": "1. Start here: planar Fertility mesh (VTU ZIP)"
        },
        {
          "title": "Apply Support-friendly",
          "body": "Open 5-Axis Neural Scalar Field and select this volume. Apply Support-friendly first, then set Up axis Z to match all three supplied comparison fields. Keep the supplied Z-up comparison pose. Enable Generate layers and use Approximate layer spacing (mm) = 1.0 for a coarse course preview.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {
            "up_axis": "z",
            "initializer_orientation": "Build axis planar",
            "generate_layers": true,
            "layer_height_mm": 1.0
          },
          "check": ""
        },
        {
          "title": "Choose the losses",
          "body": "In Loss functions, keep Stress alignment off and Support-friendly surfaces on. Turn off Support-growth orientation (late). Keep Optimize collisions on. Under Collision checks and SDF, turn Check after training off for this course preview.",
          "menu": "",
          "image": "fertility-loss-controls.png",
          "caption": "Actual isolated Windows Qt offscreen capture with Fertility_planar_Z_up.vtu selected: Support-friendly surfaces and Optimize collisions are on; Stress alignment, Support-growth orientation (late) and Check after training are off. Up axis is Z. This shows controls, not a trained or collision-checked result.",
          "settings": {
            "collision_training": true,
            "check_after_training": false
          },
          "check": ""
        },
        {
          "title": "Set the three course overrides",
          "body": "After selecting Support-friendly, set Interior sample spacing (mm) to 2.5 under Optimization. Set Base band (mm) to 2.5 under Geometry constraints. Keep Apply support penalty in base band off under Advanced. Reapplying the preset resets these preset-controlled edits.",
          "menu": "",
          "image": "fertility-sampling-base.png",
          "caption": "Current Fertility dialog with the validated Z-up volume selected: Interior sample spacing is 2.5 mm under Optimization; Base band is 2.5 mm under Geometry constraints. Associated weights and Apply support penalty in base band remain under Advanced. Actual offscreen Qt capture.",
          "settings": {},
          "check": ""
        },
        {
          "title": "Check the tool",
          "body": "Open Tool geometry and dimensions and inspect the nominal shape and Training samples tabs. The bundled ABB cone/cylinder enclosure is approximate; it is not a measured Bambu A1 head. Use the intended profile before starting a new field job.",
          "menu": "",
          "image": "five-axis-tool-geometry.png",
          "caption": "Actual five-axis tool editor rendered offscreen: nominal cone/cylinder dimensions and separately defined training samples. This is an approximate collision enclosure, not measured tool CAD.",
          "settings": {},
          "check": ""
        },
        {
          "title": "Use geometry-matched initialization",
          "body": "Start from Build axis planar in the common Z print direction. Build an initializer/SDF for this exact volume and pose, or reuse only matching checkpoints. Keep the same starting field and controls for the collision loss enabled/disabled comparison.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Set the coarse layer preview",
          "body": "Under Layer output, enable Generate layers and set Approximate layer spacing (mm) to 1.0. This is a coarser preview than the 0.2 mm default, with fewer layers to inspect. It is a requested approximate spacing, not a guaranteed physical gap or a print setting. Keep Check after training off; collision optimization remains on.",
          "menu": "",
          "image": "fertility-layer-preview-controls.png",
          "caption": "Actual isolated Windows Qt offscreen capture: Check after training is off; Generate layers is on with Approximate layer spacing 1 mm. Up axis Z and Base band 2.5 mm are retained. No training or layer extraction was run for this control screenshot.",
          "settings": {
            "check_after_training": false,
            "generate_layers": true,
            "layer_height_mm": 1.0
          },
          "check": ""
        },
        {
          "title": "Train the field and preview coarse layers",
          "body": "Keep Optimize collisions on, Check after training off, and Generate layers on with Approximate layer spacing (mm) = 1.0. Train and load the field and layer collection. Inspect individual layers with distinct layer colours; hide the volume if it obscures them. The spacing is approximate: inspect the saved spacing report. Record the new result as Not checked for post-training nominal collisions. Keep your trained result in this workspace. The two supplied optimized meshes in the next step are ready-made references. Stop after the field/layer preview; no support tree, toolpaths or export in this exercise.",
          "menu": "",
          "image": "fertility-z-up-collision-on-field.png",
          "caption": "Validated saved Fertility_with_collision_Z_up.vtu shown by the current application renderer using slicer_value. The 16 scalar color bands are display colors, not extracted print layers or a clearance certificate. VTK framebuffer from an isolated Windows Qt window; no training or geometry transformation.",
          "settings": {
            "collision_training": true,
            "check_after_training": false,
            "generate_layers": true,
            "layer_height_mm": 1.0
          },
          "check": ""
        },
        {
          "title": "Import the two reference meshes and compare",
          "body": "Download the two reference VTU ZIPs labelled collision loss enabled and collision loss disabled. Extract both ZIPs. In your current workspace, use File > Import Mesh to add Fertility_with_collision_Z_up.vtu and Fertility_without_collision_Z_up.vtu. Keep the planar mesh you already imported. Rename the models clearly: Planar reference, Collision loss enabled reference, Collision loss disabled reference, and My trained result. Show one model at a time from the model tree to compare how the coloured field bands bend; also inspect the preview layers from your own run. Keep all models Z-up. Record one visible difference. Your new run has Check after training off, so its post-training collision status is Not checked.",
          "menu": "File > Import Mesh",
          "image": "Fertility_Z_up_comparison.png",
          "caption": "Supplied planar field and two five-axis fields trained with collision loss disabled/enabled, in the same Z-up pose. These labels describe training settings, not collision findings. Rendering of saved results; colours show scalar fields.",
          "settings": {},
          "check": ""
        },
        {
          "title": "Save your own workspace",
          "body": "Save your workspace as your own project, keeping its accompanying assets folder beside it. This saves the imported reference meshes, your trained result and your preview layers together. Record which results you generated and which are supplied references, the requested 1 mm approximate layer spacing, and Check after training off. You can reopen your own project later to continue.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        }
      ],
      "settings": {
        "Interior sample spacing (mm)": "3 → 2.5",
        "Support-growth orientation (late)": "Off for this exercise",
        "Base band (mm)": "2 → 2.5 after applying Support-friendly",
        "Optimize collisions": "On",
        "Check after training": "Off for the course preview",
        "Generate layers": "On",
        "Approximate layer spacing (mm)": "1.0 — coarse preview"
      },
      "notes": [
        "Collision loss enabled or disabled describes the training setting. It does not say whether the result contains actual collisions. Check after training is a separate test, kept off for this course preview.",
        "Use the three VTU mesh downloads below. Extract each ZIP, then use File > Import Mesh. Keep the models together in one workspace. A project is the workspace you save with your models and results; the supplied project downloads are optional.",
        "Main exercise: train five-axis with collision optimization on, post-training nominal check off, and Generate layers on at 1 mm approximate spacing. All three comparison fields are supplied.",
        "Use the common supplied Z-up volume and planar initialization along Z. Geometry, pose and build axis must match when reusing initializer or SDF files.",
        "The collision loss disabled reference deliberately retains 5,335 / 210,055 sampled collision origins. Collision loss is not a clearance certificate.",
        "Support-free and collision diagnostics are different metrics. No physical printing is requested.",
        "Saved VTU downloads are ZIP archives. Extract the .vtu file before importing it or selecting it for comparison.",
        "The revised preview settings do not retrain or recheck the supplied reference fields. New runs with the post-check off are Not checked; preview layers are not collision certification or a print program."
      ],
      "downloads": [
        {
          "label": "1. Start here: planar Fertility mesh (VTU ZIP)",
          "file": "lesson-assets/Fertility_planar_Z_up.vtu.zip"
        },
        {
          "label": "2. Reference: Fertility with collision loss enabled (VTU ZIP)",
          "file": "lesson-assets/Fertility_with_collision_Z_up.vtu.zip"
        },
        {
          "label": "3. Reference: Fertility with collision loss disabled (VTU ZIP)",
          "file": "lesson-assets/Fertility_without_collision_Z_up.vtu.zip"
        }
      ]
    },
    {
      "id": "a",
      "model": "A",
      "title": "3 · Half A: FEA, strength and supports",
      "question": "On the same stress volume, what changes between five-axis and two fixed-axis tools?",
      "variants": [
        [
          "A_3axis_8mm",
          "3-axis · 8 mm tool · full continuation"
        ],
        [
          "A_3axis_4p5mm",
          "3-axis · 4.5 mm tool · field comparison"
        ],
        [
          "A_5axis_collision",
          "5-axis · collision · field comparison"
        ]
      ],
      "steps": [
        {
          "title": "Optional: inspect the completed 8 mm worked example",
          "body": "Download this completed project and use File > Import Portable Project into a NEW folder. It includes the saved field, support tree, support solid, Model layers, Support layers and model/support toolpaths. Show one result collection at a time using the eye icons; the large collections start hidden. Keep the saved placement. This completed 8 mm scene is already lifted 7.5 mm: skip the lift step when inspecting it. Its matching A1 export is included. To generate your own exercise from the beginning, use the model-only input in the next steps. Use the current comparison ZIP for its matching FEA/fields when comparing the supplied benchmark.",
          "menu": "File > Import Portable Project",
          "image": null,
          "caption": "",
          "settings": {},
          "check": "The model tree contains the saved supports, layers and toolpaths.",
          "download": "https://github.com/RyanTaoLiu/Vector3DP/releases/download/course-materials-2026-11-27/A_half_8mm_completed_example_20261201.mapproject.zip",
          "download_label": "Completed half A · 8 mm · supports, layers, toolpaths and A1 export (.mapproject.zip; 1834 MiB)"
        },
        {
          "title": "Import the half A-bracket model",
          "body": "Download the model-only half A-bracket below and import it. It contains geometry and boundary-condition fields. Save a working project, then define the FEA loading or import the supplied common FEA volume in the next step. Saved optimized fields are available in the comparison section.",
          "menu": "File > Import Mesh",
          "image": null,
          "caption": "",
          "settings": {},
          "check": "",
          "download": "lesson-assets/A_half_model.vtu.zip",
          "download_label": "Download half A model only (ZIP; extract VTU)"
        },
        {
          "title": "Define or load the common stress data",
          "body": "For comparison with the supplied optimized fields, import the common half-A FEA volume linked below; it already contains the matching solved stresses. To create a new FEA study, use Define FEA Boundary Conditions to select fixed and loaded regions, set the load direction and magnitude, and record the units and material properties. Use one consistent loading setup for all three optimization variants. Compare newly solved variants with each other; the supplied fields match the supplied FEA volume.",
          "menu": "Algorithm > Pre-processing > Structural analysis > Define FEA Boundary Conditions",
          "image": null,
          "caption": "",
          "settings": {},
          "check": "",
          "download": "lesson-assets/A_half_FEA.vtu.zip",
          "download_label": "Download common half A FEA volume (ZIP; extract VTU)"
        },
        {
          "title": "Solve the simple FEA problem",
          "body": "For a new FEA study, solve once after defining the loads and constraints, then save the solved stress volume. If you imported the supplied common FEA volume, use its existing stresses and skip another solve. Inspect the stress vectors. Use copies of this exact solved volume for all three optimizations, keeping the loads, stress selection and geometry unchanged.",
          "menu": "Algorithm → Pre-processing → Structural analysis → Solve FEA and extract principal stresses",
          "image": null,
          "caption": "",
          "settings": {
            "youngsModulus": 1.0,
            "poissonsRatio": 0.3
          },
          "check": ""
        },
        {
          "title": "Run three optimizations from the same FEA result",
          "body": "Use the same solved half-model stress volume for (A) five-axis strength with collision, (B) three-axis strength with the 4.5 mm tool profile, and (C) three-axis strength with the 8 mm tool profile. Start each from strength-guided planar initialization. Apply the recipe first, then the settings shown for this exercise; retain collision checking. Tool dimensions/footprints follow the profiles, not only the clearance number. Save separately. Continue to supports only with the 8 mm three-axis result. On a slow laptop use a saved result for the exact half geometry, tool and pose.",
          "menu": "Algorithm → Slicing → Field generation → Model → Neural → 3-Axis Neural Scalar Field",
          "image": null,
          "caption": "",
          "settings": {
            "comparison_cases": [
              "5-axis + collision",
              "3-axis + collision: 4.5 mm tool",
              "3-axis + collision: 8 mm tool"
            ],
            "initializer_orientation": "Stress-informed planar",
            "check_after_training": true
          },
          "check": ""
        },
        {
          "title": "Lift the trained output and inspect model layers",
          "body": "For the 8 mm three-axis continuation only, lift its trained Z-up output by 7.5 mm ONCE. Keep the FEA source and the other two comparison fields separate. Existing placed saved results keep their recorded placement. Generate fresh downstream data when the field or spacing changes.",
          "menu": "Algorithm → Slicing → Layer extraction → Model → Extract model layers from scalar field",
          "image": null,
          "caption": "",
          "settings": {
            "TZ": 7.5,
            "S": 1.0,
            "sliceThickness": 0.2,
            "scalar": "slicer_value"
          },
          "check": ""
        },
        {
          "title": "Optimize the exterior support field",
          "body": "Select the trained tetrahedral model and its slicing scalar. Keep the same fixed-head profile and pose. Use the returned matching model with its support-field link, not the envelope preview. Inspect validation/collision diagnostics and keep the saved optimized field folder. Extend Scalar Into Support Envelope is a diagnostic alternative, not a required preceding step and not equivalent collision optimization.",
          "menu": "Algorithm → Slicing → Field generation → Support → Grid-based → Optimize Conservative Support Field",
          "image": null,
          "caption": "",
          "settings": {
            "build_axis": "z",
            "collision_mode": "fixed_axis",
            "tool_preset": "From model",
            "spacing": 1.5,
            "clearance": 0.4,
            "independent_validation": true,
            "anchor_spacing": 1.5
          },
          "check": "Continue only after inspecting the saved support-field validation; keep the field, tool and printer-frame pose matched."
        },
        {
          "title": "Route a field-guided support tree",
          "body": "Route from the matching support-field model using the saved half-A controls. The 0.6 mm fixed contact stage and 1.2 mm transition are intentional for this half-size model; the generic dialog defaults are longer. Inspect the routing audit and rooted contacts before continuing.",
          "menu": "Algorithm → Slicing → Support geometry → Field-guided trees → Create Curved Support Tree",
          "image": null,
          "caption": "",
          "settings": {
            "routing_strategy": "platform-first",
            "support_field_folder": "leave empty to use the selected model's matching saved field",
            "build_axis": "z",
            "platform_height": 0,
            "minimum_tip_radius": 0.6,
            "clearance": 0.4,
            "contact_spacing": 2.0,
            "contact_gradient_length": 0.6,
            "contact_transition_length": 1.2,
            "angle": 45.0,
            "max_steps": 900,
            "reroute_search": "wide",
            "reroute_radius": 3.0,
            "reroute_time_budget": 20.0
          },
          "check": "Keep routing recovery on. If sparse unrooted contacts remain, skip them explicitly and record the omitted count; they remain unsupported."
        },
        {
          "title": "Generate compatible model and support layers",
          "body": "Generate a fresh shared model/support schedule for the selected 8 mm three-axis field. Normal course spacing is 0.2 mm; optionally try coarse 0.6 mm for model spacing, support spacing and maximum target support height as listed below. Clear Exact shared scalar schedule for this fresh schedule: the supplied 533-level schedule belongs to the older 0.2 mm example. Keep support gradients included and generate all layers. Do not reuse field-specific reinforcement posts on a newly trained field without rechecking them. Review height and backing warnings. The coarse run is for software inspection, not a qualified print on the bundled 0.4 mm-nozzle profile.",
          "menu": "Algorithm → Slicing → Layer extraction → Model + support → Generate compatible model + support layers",
          "image": null,
          "caption": "",
          "settings": {
            "tree_preview": "selected tree preview",
            "clearance": 0.4,
            "layer_spacing": 0.2,
            "support_layer_spacing": 0.2,
            "maximum_support_layer_height": 0.5,
            "slicing_mode": "online",
            "include_support_gradients": true,
            "all_layers": true,
            "planar_platform_bases": true,
            "platform_base_layer_height": 0.2,
            "skip_unrooted_contacts": true,
            "shared_layer_values": "empty for a fresh schedule; legacy 0.2 mm comparison may use its matching supplied schedule",
            "reinforcement_posts_file": "leave empty for a fresh field; retain the supplied file only in its unchanged continuation project",
            "layer_values": "empty"
          },
          "check": "Optional coarse preview: model/support spacing 0.6 mm and target maximum support height 0.6 mm. Use matching nominal height in paths and inspect actual gaps; do not reuse old layers/paths."
        },
        {
          "title": "Plan both parts together",
          "body": "Generate model + support toolpaths together from the fresh paired stack. Keep the existing wall/infill controls below. Detect nominal height from the layer metadata; for the coarse preview confirm 0.6 mm and review the support-height limit separately. Retain height warnings and explicit skipped contacts. No old paths or heights should be reused after changing the schedule.",
          "menu": "Algorithm → Slicing → Toolpath planning → Generate model + support toolpaths",
          "image": null,
          "caption": "",
          "settings": {
            "planning_approach": "Projected",
            "tool_motion": "Fixed-axis",
            "compatible_folder": "automatic from selected Model layers or Support layers",
            "spacing": 0.5,
            "resample_spacing": 0.5,
            "support_width": 0.5,
            "filled_support_wall_width": 0.4,
            "support_infill_wall_overlap": 0.1,
            "support_contours": 1,
            "platform_contours": 3,
            "contact_contours": 1,
            "repair_small_support_holes": true,
            "refine_support_heights": false,
            "regular_support_infill": true,
            "regular_support_density": 0.15,
            "pattern": "hybrid",
            "boundary_count": 3,
            "model_half_width_inset": true,
            "contact_density": 0.35,
            "repair_support_backing": false,
            "check_support_backing": false
          },
          "check": "Record the height diagnostics. Unsupported support-run checking is off for the course; if enabled, findings warn and continue. Disabled checks are not evaluated."
        },
        {
          "title": "Export a Bambu A1 program",
          "body": "Export the selected 8 mm three-axis path collection to a named A1 G-code 3MF and inspect it. Use the recorded extrusion heights and review export warnings. The optional 0.6 mm spacing run is an inspection experiment; it has not been physically qualified for the bundled 0.4 mm nozzle. The supplied checked 3MF below remains the earlier fine-spacing result.",
          "menu": "Algorithm → Post-processing → Printer export → Bambu A1 → Export Bambu A1 G-code 3MF",
          "image": null,
          "caption": "",
          "settings": {
            "output_file": "your chosen .gcode.3mf filename",
            "reference_3mf": "bundled A1_sample.gcode.3mf",
            "flow_multiplier": 0.92,
            "center_on_plate": true,
            "first_layer_speed": 30,
            "wall_speed": 30,
            "infill_speed": 30,
            "travel_speed": 150,
            "enable_platform": false,
            "model_z_offset": 0,
            "check_support_backing": false
          },
          "check": ""
        },
        {
          "title": "Inspect in Bambu Studio",
          "body": "Open your newly generated A1 G-code 3MF in Bambu Studio Preview. Inspect platform, model/support roles, travel and the complete layer range. Keep the generated program; do not re-slice it as a planar mesh. The prepared verified course program is also linked below for comparison. This lesson ends at software inspection; physical printing is a separate trial.",
          "menu": "Open the generated .gcode.3mf in Bambu Studio",
          "image": null,
          "caption": "",
          "settings": {},
          "check": "",
          "download": "lesson-assets/A_HALF_COURSE_VERIFIED.gcode.3mf",
          "download_label": "Earlier fine-spacing course A1 program (not the new 0.6 mm run)"
        },
        {
          "title": "Save/report the exercise",
          "body": "Record field, layers and toolpaths separately as generated/provided/refined. Load result.course.json into the course page, inspect alignment/support/path metrics and write one observation. If File → Export Course Result is unavailable in your build, use the reporting toolkit CLI shown below.",
          "menu": "Save project, then File → Export Course Result in the reporting-enabled teaching interface",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Save and compare your fields",
          "body": "Select the common solved FEA volume and use File > Export Mesh As to save A_half_FEA.vtu. Export each optimized ORIGINAL volume field similarly: A_half_5axis.vtu, A_half_3axis_tool4p5.vtu and A_half_3axis_tool8.vtu. Keep the internal stress arrays and slicer_value. Do not export a remeshed slicing volume or layer collection for this comparison. Save the project as well, or Export Portable Project to retain checkpoints and tool links. Click Compare saved fields below (or use Tools > Compare saved scalar fields), drop the common FEA VTU and all field VTUs, choose the same tensile/top-stress percentage for everyone, and compare against both automatic references: Axis-aligned planar and Stress-informed planar. The latter fits a flat plane to the selected comparison stress cells; it is not the saved training initializer. Upload that initializer field separately if available for an exact starting-field comparison. Labels are editable. Save comparison JSON to retain the numbers locally. Different meshes/scales are rejected; rigid rotations/translations are supported. Collision status is not evaluated by this tool. Matching uses point count, tetrahedral connectivity/order and rigidly matching coordinates, not filenames. Use A_half_FEA.vtu from the supplied downloads with supplied fields. For your own FEA, compare fields trained from that same solved mesh and load case; a matching mesh alone does not prove the training history. For the current supplied benchmark, use the matching FEA and three fields together from the current comparison ZIP below. Its README records the measured ordering and separate sampled collision checks.",
          "menu": "Tools > Compare saved scalar fields",
          "image": null,
          "caption": "",
          "settings": {},
          "check": "Every accepted field must show the same number of selected stress cells. Review rejected fields rather than substituting interpolated data.",
          "compare_fields": true
        }
      ],
      "notes": [
        "Solve the half-model FEA once, then reuse that exact stress volume in all three optimizations. Loading a matching saved field is an allowed shortcut.",
        "Only the 8 mm three-axis variant proceeds through support field, routing, paired layers, paths and 3MF.",
        "0.6 mm shared spacing is an optional coarse software preview. Use a fresh schedule and matching nominal height, and inspect gaps; the supplied fine-spacing program is unchanged.",
        "Saved half-model FEA and all three optimized field VTUs are linked in the comparison section. They use the supplied historical loading; newly changed loads form a different comparison. For support-to-export fast-forward, use the separate saved half 8 mm portable project, then continue at placement. Raw VTUs are for inspection/comparison and do not include neural checkpoints."
      ],
      "variant_steps": {
        "A_3axis_8mm": [
          {
            "title": "Import the half A-bracket model",
            "body": "Download the model-only half A-bracket below and import it. It contains geometry and boundary-condition fields. Save a working project, then define the FEA loading or import the supplied common FEA volume in the next step. Saved optimized fields are available in the comparison section.",
            "menu": "File > Import Mesh",
            "image": null,
            "caption": "",
            "settings": {},
            "check": "",
            "download": "lesson-assets/A_half_model.vtu.zip",
            "download_label": "Download half A model only (ZIP; extract VTU)"
          },
          {
            "title": "Define or load the common stress data",
            "body": "For comparison with the supplied optimized fields, import the common half-A FEA volume linked below; it already contains the matching solved stresses. To create a new FEA study, use Define FEA Boundary Conditions to select fixed and loaded regions, set the load direction and magnitude, and record the units and material properties. Use one consistent loading setup for all three optimization variants. Compare newly solved variants with each other; the supplied fields match the supplied FEA volume.",
            "menu": "Algorithm > Pre-processing > Structural analysis > Define FEA Boundary Conditions",
            "image": null,
            "caption": "",
            "settings": {},
            "check": "",
            "download": "lesson-assets/A_half_FEA.vtu.zip",
            "download_label": "Download common half A FEA volume (ZIP; extract VTU)"
          },
          {
            "title": "Solve the simple FEA problem",
            "body": "For a new FEA study, solve once after defining the loads and constraints, then save the solved stress volume. If you imported the supplied common FEA volume, use its existing stresses and skip another solve. Inspect the stress vectors. Use copies of this exact solved volume for all three optimizations, keeping the loads, stress selection and geometry unchanged.",
            "menu": "Algorithm → Pre-processing → Structural analysis → Solve FEA and extract principal stresses",
            "image": null,
            "caption": "",
            "settings": {
              "youngsModulus": 1.0,
              "poissonsRatio": 0.3
            },
            "check": ""
          },
          {
            "title": "Optimize the 8 mm three-axis half-model field",
            "body": "Use the same solved half-model stress volume for (A) five-axis strength with collision, (B) three-axis strength with the 4.5 mm tool profile, and (C) three-axis strength with the 8 mm tool profile. Start each from strength-guided planar initialization. Apply the recipe first, then the settings shown for this exercise; retain collision checking. Tool dimensions/footprints follow the profiles, not only the clearance number. Save separately. Continue to supports only with the 8 mm three-axis result. On a slow laptop use a saved result for the exact half geometry, tool and pose. This selected route is 8 mm three-axis. Check the final collision summary and save the result before switching variants. Use Build new for a fresh stress solve unless the initializer/SDF has been verified for the exact geometry and stress-guided direction. Loading a completed supplied field skips this training step. Select Strength first, then apply the listed course edits; the resulting state is Custom / saved settings. Selecting Custom alone does not apply the Strength preset.",
            "menu": "Algorithm → Slicing → Field generation → Model → Neural → 3-Axis Neural Scalar Field",
            "image": null,
            "caption": "",
            "settings": {
              "recipe": "Custom / saved settings",
              "epochs": 100,
              "input_spacing_mm": 2.0,
              "learning_rate": 3e-05,
              "learning_rate_decay_every_epochs": 0,
              "training_seed": 42,
              "initializer_mode": "Build new",
              "sdf_mode": "Build new",
              "initializer_orientation": "Stress-informed planar",
              "tool_alignment": "Initializer normal",
              "stress_region": "Tensile",
              "tool_width_mm": 50.0,
              "tool_depth_mm": 50.0,
              "tool_offset_u_mm": 0.0,
              "tool_offset_v_mm": 0.0,
              "tool_clearance_mm": 8.0,
              "tool_top_mm": 100.0,
              "collision_training": true,
              "check_after_training": true,
              "check_spacing_mm": 1.0
            },
            "check": ""
          },
          {
            "title": "Lift the trained output and inspect model layers",
            "body": "For the 8 mm three-axis continuation only, lift its trained Z-up output by 7.5 mm ONCE. Keep the FEA source and the other two comparison fields separate. Existing placed saved results keep their recorded placement. Generate fresh downstream data when the field or spacing changes.",
            "menu": "Algorithm → Slicing → Layer extraction → Model → Extract model layers from scalar field",
            "image": null,
            "caption": "",
            "settings": {
              "TZ": 7.5,
              "S": 1.0,
              "sliceThickness": 0.2,
              "scalar": "slicer_value"
            },
            "check": ""
          },
          {
            "title": "Optimize the exterior support field",
            "body": "Select the trained tetrahedral model and its slicing scalar. Keep the same fixed-head profile and pose. Use the returned matching model with its support-field link, not the envelope preview. Inspect validation/collision diagnostics and keep the saved optimized field folder. Extend Scalar Into Support Envelope is a diagnostic alternative, not a required preceding step and not equivalent collision optimization.",
            "menu": "Algorithm → Slicing → Field generation → Support → Grid-based → Optimize Conservative Support Field",
            "image": null,
            "caption": "",
            "settings": {
              "build_axis": "z",
              "collision_mode": "fixed_axis",
              "tool_preset": "From model",
              "spacing": 1.5,
              "clearance": 0.4,
              "independent_validation": true,
              "anchor_spacing": 1.5
            },
            "check": "Continue only after inspecting the saved support-field validation; keep the field, tool and printer-frame pose matched."
          },
          {
            "title": "Route a field-guided support tree",
            "body": "Route from the matching support-field model using the saved half-A controls. The 0.6 mm fixed contact stage and 1.2 mm transition are intentional for this half-size model; the generic dialog defaults are longer. Inspect the routing audit and rooted contacts before continuing.",
            "menu": "Algorithm → Slicing → Support geometry → Field-guided trees → Create Curved Support Tree",
            "image": null,
            "caption": "",
            "settings": {
              "routing_strategy": "platform-first",
              "support_field_folder": "leave empty to use the selected model's matching saved field",
              "build_axis": "z",
              "platform_height": 0,
              "minimum_tip_radius": 0.6,
              "clearance": 0.4,
              "contact_spacing": 2.0,
              "contact_gradient_length": 0.6,
              "contact_transition_length": 1.2,
              "angle": 45.0,
              "max_steps": 900,
              "reroute_search": "wide",
              "reroute_radius": 3.0,
              "reroute_time_budget": 20.0
            },
            "check": "Keep routing recovery on. If sparse unrooted contacts remain, skip them explicitly and record the omitted count; they remain unsupported."
          },
          {
            "title": "Generate compatible model and support layers",
            "body": "Generate a fresh shared model/support schedule for the selected 8 mm three-axis field. Normal course spacing is 0.2 mm; optionally try coarse 0.6 mm for model spacing, support spacing and maximum target support height as listed below. Clear Exact shared scalar schedule for this fresh schedule: the supplied 533-level schedule belongs to the older 0.2 mm example. Keep support gradients included and generate all layers. Do not reuse field-specific reinforcement posts on a newly trained field without rechecking them. Review height and backing warnings. The coarse run is for software inspection, not a qualified print on the bundled 0.4 mm-nozzle profile.",
            "menu": "Algorithm → Slicing → Layer extraction → Model + support → Generate compatible model + support layers",
            "image": null,
            "caption": "",
            "settings": {
              "tree_preview": "selected tree preview",
              "clearance": 0.4,
              "layer_spacing": 0.2,
              "support_layer_spacing": 0.2,
              "maximum_support_layer_height": 0.5,
              "slicing_mode": "online",
              "include_support_gradients": true,
              "all_layers": true,
              "planar_platform_bases": true,
              "platform_base_layer_height": 0.2,
              "skip_unrooted_contacts": true,
              "shared_layer_values": "empty for a fresh schedule; legacy 0.2 mm comparison may use its matching supplied schedule",
              "reinforcement_posts_file": "leave empty for a fresh field; retain the supplied file only in its unchanged continuation project",
              "layer_values": "empty"
            },
            "check": "Optional coarse preview: model/support spacing 0.6 mm and target maximum support height 0.6 mm. Use matching nominal height in paths and inspect actual gaps; do not reuse old layers/paths."
          },
          {
            "title": "Plan both parts together",
            "body": "Generate model + support toolpaths together from the fresh paired stack. Keep the existing wall/infill controls below. Detect nominal height from the layer metadata; for the coarse preview confirm 0.6 mm and review the support-height limit separately. Retain height warnings and explicit skipped contacts. No old paths or heights should be reused after changing the schedule.",
            "menu": "Algorithm → Slicing → Toolpath planning → Generate model + support toolpaths",
            "image": null,
            "caption": "",
            "settings": {
              "planning_approach": "Projected",
              "tool_motion": "Fixed-axis",
              "compatible_folder": "automatic from selected Model layers or Support layers",
              "spacing": 0.5,
              "resample_spacing": 0.5,
              "support_width": 0.5,
              "filled_support_wall_width": 0.4,
              "support_infill_wall_overlap": 0.1,
              "support_contours": 1,
              "platform_contours": 3,
              "contact_contours": 1,
              "repair_small_support_holes": true,
              "refine_support_heights": false,
              "regular_support_infill": true,
              "regular_support_density": 0.15,
              "pattern": "hybrid",
              "boundary_count": 3,
              "model_half_width_inset": true,
              "contact_density": 0.35,
              "repair_support_backing": false,
              "check_support_backing": false
            },
            "check": "Record the height diagnostics. Unsupported support-run checking is off for the course; if enabled, findings warn and continue. Disabled checks are not evaluated."
          },
          {
            "title": "Export a Bambu A1 program",
            "body": "Export the selected 8 mm three-axis path collection to a named A1 G-code 3MF and inspect it. Use the recorded extrusion heights and review export warnings. The optional 0.6 mm spacing run is an inspection experiment; it has not been physically qualified for the bundled 0.4 mm nozzle. The supplied checked 3MF below remains the earlier fine-spacing result.",
            "menu": "Algorithm → Post-processing → Printer export → Bambu A1 → Export Bambu A1 G-code 3MF",
            "image": null,
            "caption": "",
            "settings": {
              "output_file": "your chosen .gcode.3mf filename",
              "reference_3mf": "bundled A1_sample.gcode.3mf",
              "flow_multiplier": 0.92,
              "center_on_plate": true,
              "first_layer_speed": 30,
              "wall_speed": 30,
              "infill_speed": 30,
              "travel_speed": 150,
              "enable_platform": false,
              "model_z_offset": 0,
              "check_support_backing": false
            },
            "check": ""
          },
          {
            "title": "Inspect in Bambu Studio",
            "body": "Open your newly generated A1 G-code 3MF in Bambu Studio Preview. Inspect platform, model/support roles, travel and the complete layer range. Keep the generated program; do not re-slice it as a planar mesh. The prepared verified course program is also linked below for comparison. This lesson ends at software inspection; physical printing is a separate trial.",
            "menu": "Open the generated .gcode.3mf in Bambu Studio",
            "image": null,
            "caption": "",
            "settings": {},
            "check": "",
            "download": "lesson-assets/A_HALF_COURSE_VERIFIED.gcode.3mf",
            "download_label": "Earlier fine-spacing course A1 program (not the new 0.6 mm run)"
          },
          {
            "title": "Save/report the exercise",
            "body": "Record field, layers and toolpaths separately as generated/provided/refined. Load result.course.json into the course page, inspect alignment/support/path metrics and write one observation. If File → Export Course Result is unavailable in your build, use the reporting toolkit CLI shown below.",
            "menu": "Save project, then File → Export Course Result in the reporting-enabled teaching interface",
            "image": null,
            "caption": "",
            "settings": {},
            "check": ""
          },
          {
            "title": "Save and compare your fields",
            "body": "Select the common solved FEA volume and use File > Export Mesh As to save A_half_FEA.vtu. Export each optimized ORIGINAL volume field similarly: A_half_5axis.vtu, A_half_3axis_tool4p5.vtu and A_half_3axis_tool8.vtu. Keep the internal stress arrays and slicer_value. Do not export a remeshed slicing volume or layer collection for this comparison. Save the project as well, or Export Portable Project to retain checkpoints and tool links. Click Compare saved fields below (or use Tools > Compare saved scalar fields), drop the common FEA VTU and all field VTUs, choose the same tensile/top-stress percentage for everyone, and compare against the automatic axis-aligned and stress-informed planar references. Labels are editable. Save comparison JSON to retain the numbers locally. Different meshes/scales are rejected; rigid rotations/translations are supported. Collision status is not evaluated by this tool. For the current supplied benchmark, use the matching FEA and three fields together from the current comparison ZIP below. Its README records the measured ordering and separate sampled collision checks.",
            "menu": "Tools > Compare saved scalar fields",
            "image": null,
            "caption": "",
            "settings": {},
            "check": "Every accepted field must show the same number of selected stress cells. Review rejected fields rather than substituting interpolated data.",
            "compare_fields": true
          }
        ],
        "A_3axis_4p5mm": [
          {
            "title": "Import the half A-bracket model",
            "body": "Download the model-only half A-bracket below and import it. It contains geometry and boundary-condition fields. Save a working project, then define the FEA loading or import the supplied common FEA volume in the next step. Saved optimized fields are available in the comparison section.",
            "menu": "File > Import Mesh",
            "image": null,
            "caption": "",
            "settings": {},
            "check": "",
            "download": "lesson-assets/A_half_model.vtu.zip",
            "download_label": "Download half A model only (ZIP; extract VTU)"
          },
          {
            "title": "Define or load the common stress data",
            "body": "For comparison with the supplied optimized fields, import the common half-A FEA volume linked below; it already contains the matching solved stresses. To create a new FEA study, use Define FEA Boundary Conditions to select fixed and loaded regions, set the load direction and magnitude, and record the units and material properties. Use one consistent loading setup for all three optimization variants. Compare newly solved variants with each other; the supplied fields match the supplied FEA volume.",
            "menu": "Algorithm > Pre-processing > Structural analysis > Define FEA Boundary Conditions",
            "image": null,
            "caption": "",
            "settings": {},
            "check": "",
            "download": "lesson-assets/A_half_FEA.vtu.zip",
            "download_label": "Download common half A FEA volume (ZIP; extract VTU)"
          },
          {
            "title": "Solve the simple FEA problem",
            "body": "For a new FEA study, solve once after defining the loads and constraints, then save the solved stress volume. If you imported the supplied common FEA volume, use its existing stresses and skip another solve. Inspect the stress vectors. Use copies of this exact solved volume for all three optimizations, keeping the loads, stress selection and geometry unchanged.",
            "menu": "Algorithm → Pre-processing → Structural analysis → Solve FEA and extract principal stresses",
            "image": null,
            "caption": "",
            "settings": {
              "youngsModulus": 1.0,
              "poissonsRatio": 0.3
            },
            "check": ""
          },
          {
            "title": "Optimize the 4.5 mm three-axis half-model field",
            "body": "Use the same solved half-model stress volume for (A) five-axis strength with collision, (B) three-axis strength with the 4.5 mm tool profile, and (C) three-axis strength with the 8 mm tool profile. Start each from strength-guided planar initialization. Apply the recipe first, then the settings shown for this exercise; retain collision checking. Tool dimensions/footprints follow the profiles, not only the clearance number. Save separately. Continue to supports only with the 8 mm three-axis result. On a slow laptop use a saved result for the exact half geometry, tool and pose. This selected route is 4.5 mm three-axis. Check the final collision summary and save the result before switching variants.",
            "menu": "Algorithm > Slicing > Field generation > Model > Neural > 3-Axis Neural Scalar Field",
            "image": null,
            "caption": "",
            "settings": {
              "initializer_orientation": "Stress-informed planar",
              "initializer_mode": "Build new",
              "sdf_mode": "Build new",
              "collision_training": true,
              "check_after_training": true,
              "generate_layers": false,
              "tool_alignment": "Initializer normal",
              "tool_width_mm": 57.0,
              "tool_depth_mm": 76.6,
              "tool_offset_u_mm": 0.0,
              "tool_offset_v_mm": -22.7,
              "tool_clearance_mm": 4.5,
              "tool_top_mm": 100.0
            },
            "check": ""
          },
          {
            "title": "Compare the three fields and stop",
            "body": "Compare stress alignment and the sampled collision checks on this exact half-model FEA input. Continue support-to-export only with the 8 mm three-axis result. Do not compare half-model metrics to full-scale reference scores as though they were the same solve.",
            "menu": "",
            "image": null,
            "caption": "",
            "settings": {},
            "check": ""
          },
          {
            "title": "Save and compare your fields",
            "body": "Select the common solved FEA volume and use File > Export Mesh As to save A_half_FEA.vtu. Export each optimized ORIGINAL volume field similarly: A_half_5axis.vtu, A_half_3axis_tool4p5.vtu and A_half_3axis_tool8.vtu. Keep the internal stress arrays and slicer_value. Do not export a remeshed slicing volume or layer collection for this comparison. Save the project as well, or Export Portable Project to retain checkpoints and tool links. Click Compare saved fields below (or use Tools > Compare saved scalar fields), drop the common FEA VTU and all field VTUs, choose the same tensile/top-stress percentage for everyone, and compare against the automatic axis-aligned and stress-informed planar references. Labels are editable. Save comparison JSON to retain the numbers locally. Different meshes/scales are rejected; rigid rotations/translations are supported. Collision status is not evaluated by this tool. For the current supplied benchmark, use the matching FEA and three fields together from the current comparison ZIP below. Its README records the measured ordering and separate sampled collision checks.",
            "menu": "Tools > Compare saved scalar fields",
            "image": null,
            "caption": "",
            "settings": {},
            "check": "Every accepted field must show the same number of selected stress cells. Review rejected fields rather than substituting interpolated data.",
            "compare_fields": true
          }
        ],
        "A_5axis_collision": [
          {
            "title": "Import the half A-bracket model",
            "body": "Download the model-only half A-bracket below and import it. It contains geometry and boundary-condition fields. Save a working project, then define the FEA loading or import the supplied common FEA volume in the next step. Saved optimized fields are available in the comparison section.",
            "menu": "File > Import Mesh",
            "image": null,
            "caption": "",
            "settings": {},
            "check": "",
            "download": "lesson-assets/A_half_model.vtu.zip",
            "download_label": "Download half A model only (ZIP; extract VTU)"
          },
          {
            "title": "Define or load the common stress data",
            "body": "For comparison with the supplied optimized fields, import the common half-A FEA volume linked below; it already contains the matching solved stresses. To create a new FEA study, use Define FEA Boundary Conditions to select fixed and loaded regions, set the load direction and magnitude, and record the units and material properties. Use one consistent loading setup for all three optimization variants. Compare newly solved variants with each other; the supplied fields match the supplied FEA volume.",
            "menu": "Algorithm > Pre-processing > Structural analysis > Define FEA Boundary Conditions",
            "image": null,
            "caption": "",
            "settings": {},
            "check": "",
            "download": "lesson-assets/A_half_FEA.vtu.zip",
            "download_label": "Download common half A FEA volume (ZIP; extract VTU)"
          },
          {
            "title": "Solve the simple FEA problem",
            "body": "For a new FEA study, solve once after defining the loads and constraints, then save the solved stress volume. If you imported the supplied common FEA volume, use its existing stresses and skip another solve. Inspect the stress vectors. Use copies of this exact solved volume for all three optimizations, keeping the loads, stress selection and geometry unchanged.",
            "menu": "Algorithm → Pre-processing → Structural analysis → Solve FEA and extract principal stresses",
            "image": null,
            "caption": "",
            "settings": {
              "youngsModulus": 1.0,
              "poissonsRatio": 0.3
            },
            "check": ""
          },
          {
            "title": "Optimize the five-axis half-model field",
            "body": "Use the same solved half-model stress volume for (A) five-axis strength with collision, (B) three-axis strength with the 4.5 mm tool profile, and (C) three-axis strength with the 8 mm tool profile. Start each from strength-guided planar initialization. Apply the recipe first, then the settings shown for this exercise; retain collision checking. Tool dimensions/footprints follow the profiles, not only the clearance number. Save separately. Continue to supports only with the 8 mm three-axis result. On a slow laptop use a saved result for the exact half geometry, tool and pose. This selected route is five-axis. Check the final collision summary and save the result before switching variants.",
            "menu": "Algorithm > Slicing > Field generation > Model > Neural > 5-Axis Neural Scalar Field",
            "image": null,
            "caption": "",
            "settings": {
              "initializer_orientation": "Stress-informed planar",
              "initializer_mode": "Build new",
              "sdf_mode": "Build new",
              "collision_training": true,
              "check_after_training": true,
              "generate_layers": false
            },
            "check": ""
          },
          {
            "title": "Compare the three fields and stop",
            "body": "Compare stress alignment and the sampled collision checks on this exact half-model FEA input. Continue support-to-export only with the 8 mm three-axis result. Do not compare half-model metrics to full-scale reference scores as though they were the same solve.",
            "menu": "",
            "image": null,
            "caption": "",
            "settings": {},
            "check": ""
          },
          {
            "title": "Save and compare your fields",
            "body": "Select the common solved FEA volume and use File > Export Mesh As to save A_half_FEA.vtu. Export each optimized ORIGINAL volume field similarly: A_half_5axis.vtu, A_half_3axis_tool4p5.vtu and A_half_3axis_tool8.vtu. Keep the internal stress arrays and slicer_value. Do not export a remeshed slicing volume or layer collection for this comparison. Save the project as well, or Export Portable Project to retain checkpoints and tool links. Click Compare saved fields below (or use Tools > Compare saved scalar fields), drop the common FEA VTU and all field VTUs, choose the same tensile/top-stress percentage for everyone, and compare against the automatic axis-aligned and stress-informed planar references. Labels are editable. Save comparison JSON to retain the numbers locally. Different meshes/scales are rejected; rigid rotations/translations are supported. Collision status is not evaluated by this tool. For the current supplied benchmark, use the matching FEA and three fields together from the current comparison ZIP below. Its README records the measured ordering and separate sampled collision checks.",
            "menu": "Tools > Compare saved scalar fields",
            "image": null,
            "caption": "",
            "settings": {},
            "check": "Every accepted field must show the same number of selected stress cells. Review rejected fields rather than substituting interpolated data.",
            "compare_fields": true
          }
        ]
      },
      "coarse_preview_settings": {
        "layer_spacing": 0.6,
        "support_layer_spacing": 0.6,
        "maximum_support_layer_height": 0.6,
        "shared_layer_values": "",
        "include_support_gradients": true,
        "all_layers": true
      }
    },
    {
      "id": "t",
      "model": "T",
      "title": "Optional · T-bracket",
      "question": "Why can a low alignment loss still leave a large twist?",
      "variants": [
        [
          "T_5axis_stress_init",
          "5-axis · stress initializer · no collision"
        ],
        [
          "T_5axis_Z_init",
          "5-axis · +Z initializer · no collision"
        ],
        [
          "T_3axis_8mm_stress_init",
          "3-axis · stress initializer · 8 mm · collision"
        ],
        [
          "T_3axis_8mm_Z_init",
          "Extra diagnostic · 3-axis +Z · 14 residual hits"
        ]
      ],
      "steps": [
        {
          "title": "Import the stressed T",
          "body": "Download the stressed T-bracket below, extract T_bracket_z_up_stress.vtu and import it. It already has tetrahedra and stress data, so skip a new FEA solve for this exercise. Select c:abs_max_principal_stress_vector. The 853 missing-stress cells are unavailable source data, not known zero stress.",
          "menu": "File > Import Mesh",
          "image": null,
          "caption": "",
          "settings": {},
          "check": "",
          "download": "lesson-assets/T_bracket_z_up_stress.vtu.zip",
          "download_label": "Download stressed T-bracket (ZIP; extract VTU)"
        },
        {
          "title": "Apply the assigned generator recipe",
          "body": "Open the assigned 3-Axis or 5-Axis Neural Scalar Field generator under Slicing > Field generation > Model > Neural. Select Strength, then inspect the loss checklist rather than assuming preset name alone establishes feasibility.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Set the five-axis initializer",
          "body": "For the two five-axis cases, use New initializer orientation = Stress-informed planar or Build axis planar (+Z), respectively. Set Optimize collisions off and Check after training off to match the planned five-axis no-collision comparison. Keep all other comparison settings matched.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Set the three-axis tool and checks",
          "body": "For the three-axis assigned case, use Stress-informed planar initialization, the supplied 8 mm-clearance tool profile, Optimize collisions on and Check after training on. Open Tool geometry and dimensions and verify the selected profile. Tool direction is fixed during the three-axis job; inspect the resulting printer-frame pose.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Build or reuse the initializer",
          "body": "To recreate from scratch use Build new initializer. To save fitting time, Load saved is allowed only with the matching initializer/SDF. Training a new field from a supplied initializer is still participant field optimization; opening a final supplied field is not the same stage.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Train and inspect the layers",
          "body": "Train and load field, or continue from the supplied field if needed. Inspect scalar contours and compare the two arms from the same camera. Extract layers at matched display spacing and compare principal-stress tangency and arm-plane mismatch.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Orient the five-axis field before supports",
          "body": "For five-axis results, select the generated tetrahedral model and slicer_value. Run Estimate support-oriented pose under Post-processing > Field orientation. Keep zOffsetRatio = 0.15 as the course starting value and inspect the resulting +Z placement. Use this oriented output for support-field optimization, trees, layers and toolpaths. A rigid pose change preserves stress alignment when the associated arrays rotate together. Previously generated downstream results must be regenerated. Keep the validated fixed-axis pose for three-axis exercises. Recheck pose-dependent collision diagnostics after placement.",
          "menu": "Algorithm > Post-processing > Field orientation > Estimate support-oriented pose",
          "image": null,
          "caption": "",
          "settings": {
            "zOffsetRatio": 0.15
          },
          "check": "Use the oriented output as the next stage input; inspect its placement above the Z=0 platform."
        },
        {
          "title": "Optional support-layer preview: skip stalled contacts",
          "body": "If you continue from the field into supports, select the matching generated tree in Generate Curved Support Layers. Leave Skip unrooted contacts and continue on. The algorithm generates layers from rooted branches and omits unfinished components without changing the saved tree. Record the omitted-contact count and inspect the affected region before discussing the result.",
          "menu": "Algorithm > Slicing > Layer extraction > Model + support > Generate compatible model + support layers",
          "image": null,
          "caption": "",
          "settings": {
            "skip_unrooted_contacts": true
          },
          "check": "Record rooted/total contacts and the skipped count. Omitted contacts remain unsupported."
        },
        {
          "title": "Discuss the twist",
          "body": "Compare stress alignment and arm-plane mismatch. Similar alignment can coexist with a large twist because these objectives leave some orientation freedom. Which additional control would you use? Check collision and support diagnostics separately.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Inspect the flagged diagnostic",
          "body": "Inspect the supplied three-axis +Z diagnostic. Its nominal check retains 14/78,803 sampled collision origins. The five-axis results have no collision check and are labelled Not evaluated.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Record the result",
          "body": "Save/export the course result and compare against the corresponding supplied case and planar reference. Record the initializer, axis mode, tool profile and collision/check switches used.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        }
      ],
      "notes": [
        "Optional extension after the three main exercises; no required T optimization during the main practical.",
        "Recreate your assigned variant from the first three choices. Use the extra three-axis +Z case to inspect its residual collisions.",
        "Stress alignment, collision, support and twist are different questions. A small loss is not proof that every requirement is satisfied. The five-axis cases have no collision check and are labelled Not evaluated.",
        "Five-axis downstream work starts from Estimate support-oriented pose. An already placed supplied project should retain its recorded pose; regenerate old supports/layers if the pose changes.",
        "For the optional T support preview, keep Skip unrooted contacts and continue on. Inspect and record the omitted count; skipping is an incomplete support result, not a repair of those contacts.",
        "For downstream toolpaths and export, leave Advanced > Check unsupported support runs off. If enabled, findings warn and continue.",
        "Three-axis neural fields are checked automatically before slicing and support generation. If thin tetrahedra reverse the interpolated field, the application samples the same trained network on a quality mesh for slicing. Keep the original FEA field selected for stress reports; no manual TetGen repair or retraining is needed for this numerical defect. Use the updated supplied starter ZIP so its sampling checkpoint is included."
      ]
    },
    {
      "id": "interpolation",
      "model": "emnbossed_Shape",
      "title": "Supplement · Surface interpolation",
      "question": "What do curved layers preserve that planar layers miss?",
      "variants": [
        [
          "emnbossed_Shape_interpolation",
          "Own-surface interpolation + planar comparison"
        ]
      ],
      "steps": [
        {
          "title": "Import the embossed-shape mesh",
          "body": "Choose the VTP or OBJ download above and extract the ZIP. Import emnbossed_Shape_z_up.vtp or emnbossed_Shape_z_up.obj with File > Import Mesh; import only one version. Both have identical vertices and faces, use millimetres, are centred in XY and have minimum Z = 0. Keep this pose with the embossed side facing upward. The control screenshot uses the VTP; the OBJ follows the same steps.",
          "menu": "File > Import Mesh",
          "image": null,
          "caption": "",
          "settings": {},
          "check": "",
          "download": "lesson-assets/emnbossed_Shape_z_up.vtp.zip",
          "download_label": "Download embossed-shape mesh (ZIP; extract VTP)"
        },
        {
          "title": "Interpolate the model’s own surfaces",
          "body": "Select the model and open Interpolate top/bottom surfaces (no TetGen). The model’s own underside and upper surface are used automatically. No separate guide files, volume mesh or scalar-field generation are needed.",
          "menu": "Algorithm > Slicing > Layer extraction > Model > Interpolate top/bottom surfaces (no TetGen)",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Generate and remesh curved layers",
          "body": "Use Build direction Z, Maximum layer gap 0.2 mm and First offset at thickest point 0.2 mm. For a quick geometry preview use a 0.4 mm maximum gap. Keep Remesh layers and Adaptive surface tessellation on, with Geometry deviation 0.005 mm. Apply and inspect an individual layer.",
          "menu": "",
          "image": "own-surface-interpolation-controls.png",
          "caption": "Current model-only dialog. Use the model’s own surfaces, Build direction Z, 0.2 mm maximum gap, adaptive tessellation on and 0.005 mm geometry deviation. Uniform edge size is inactive while adaptive tessellation is on.",
          "settings": {
            "Build direction": "Z",
            "Maximum layer gap (mm)": 0.2,
            "First offset at thickest point (mm)": 0.2,
            "Remesh layers": true,
            "Adaptive surface tessellation": true,
            "Geometry deviation (mm)": 0.005
          },
          "check": ""
        },
        {
          "title": "Inspect the correspondence and spacing",
          "body": "Layers interpolate bottom and top heights at the same XY positions. Embossed detail is retained from the model. The maximum gap is measured along Z; local gaps and the first offset can be smaller in thinner regions. Flat areas can retain larger facets while curved detail receives more triangles. Inspect the footprint, holes and several curved layers.",
          "menu": "",
          "image": "own-surface-layer-section.png",
          "caption": "Measured section through the full model at X = 0. Teal: 15 interpolated layers with 0.4 mm maximum gap. Dashed grey: planar layers, clipped at the model roof. Local curved-layer gaps are smaller where the model is thinner.",
          "settings": {},
          "check": ""
        },
        {
          "title": "Generate the planar comparison",
          "body": "Select the same oriented source model and use Extract planar layers (exact spacing), with axis Z and the same layer gap and first offset. Compare the embossed features against the curved layers.",
          "menu": "Algorithm > Slicing > Layer extraction > Model > Extract planar layers (exact spacing)",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Generate model toolpaths",
          "body": "Select the curved layer collection and open Generate model toolpaths. Choose Automatic (from layer job), which uses Projected planning and Fixed-axis heights for these Z-up layers. Use 0.5 mm path spacing and 0.25 mm initial waypoint spacing for the demonstration. The layer result supplies a snapshot of its matching, oriented model automatically. Use Nominal height source > Automatic (from layers) to read the extraction target. If metadata is absent, choose Manual and enter the gap used for extraction: 0.2 mm normally, or 0.4 mm for the fast preview. Local extrusion heights are computed separately.",
          "menu": "Algorithm > Slicing > Toolpath planning > Generate model toolpaths",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Keep detailed curves and compact straight runs",
          "body": "Keep Reduce redundant waypoints on. Under Advanced use Maximum straight waypoint span 1.5 mm, Waypoint chord error 0.005 mm and Waypoint normal tolerance 2 degrees. This keeps more points where the 3D path bends, including changing height, and fewer on nearly straight runs. Layer gap, bead spacing and waypoint spacing control different things.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {
            "Reduce redundant waypoints": true,
            "Maximum straight waypoint span (mm)": 1.5,
            "Waypoint chord error (mm)": 0.005,
            "Waypoint normal tolerance (degrees)": 2
          },
          "check": ""
        },
        {
          "title": "Try one change and compare",
          "body": "Change one waypoint tolerance, regenerate paths and compare the stored input/output point counts and visible embossed detail. To compare surface tessellations, disable Adaptive surface tessellation and try Uniform edge size 0.25 mm. Uniform refinement can be much larger; start with the adaptive option.",
          "menu": "",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        },
        {
          "title": "Optional: inspect a Bambu Studio preview",
          "body": "Select the generated toolpaths and choose Export Bambu A1 G-code 3MF. For a quick inspection archive, open Advanced and switch Correct spacing on sloped model infill off; detailed correction is much slower on this dense mesh. The prepared download below uses 15 layers at 0.4 mm maximum gap and the same adaptive waypoint controls. Use it to inspect geometry and file size in Bambu Studio.",
          "menu": "Algorithm > Post-processing > Printer export > Bambu A1 > Export Bambu A1 G-code 3MF",
          "image": null,
          "caption": "",
          "settings": {
            "Correct spacing on sloped model infill": false
          },
          "check": "",
          "download": "lesson-assets/emnbossed_Shape_preview.gcode.3mf",
          "download_label": "Download prepared emnbossed_Shape preview"
        },
        {
          "title": "Save and generate the local report",
          "body": "Save the project, then use File > Export Course Result. Choose the emnbossed_Shape interpolation case, select the generated layers and toolpaths, and leave Field empty because this exercise generates no volume field. Mark layers/toolpaths as Generated in this exercise. Open the local HTML report to compare geometry counts and linked-run waypoint reduction; load result.course.json on this page for comparison.",
          "menu": "File > Export Course Result",
          "image": null,
          "caption": "",
          "settings": {},
          "check": ""
        }
      ],
      "notes": [
        "Choose one mesh format: VTP or OBJ. Both downloads contain the same embossed-shape geometry in the same Z-up pose. Extract the ZIP and use File > Import Mesh once. The OBJ is a separate optional format download; the existing all-files ZIP contains the VTP.",
        "Supplementary material retained outside the main course sequence.",
        "Always use this model’s own top and bottom surfaces. This route is for single-valued height surfaces along the selected build direction.",
        "Maximum layer gap is a vertical bound, not a constant normal thickness. Inspect stored path-height diagnostics before machine export.",
        "A smaller waypoint error adds points near detail; it does not increase infill density or restore features absent from the input model."
      ],
      "downloads": [
        {
          "label": "Embossed shape mesh: VTP (ZIP)",
          "file": "lesson-assets/emnbossed_Shape_z_up.vtp.zip"
        },
        {
          "label": "Same embossed shape mesh: OBJ (ZIP)",
          "file": "lesson-assets/emnbossed_Shape_z_up.obj.zip"
        }
      ]
    }
  ],
  "reporting": [
    "Choose an exercise and select the actual field/layers/toolpaths in the scene. No participant ID is needed.",
    "For each stage record Generated in this exercise, Used supplied result, Refined a supplied result, or Detect supplied reference as appropriate.",
    "Choose the results folder. The course add-on saves a separate working copy, local report, metrics JSON and ZIP backup without overwriting the starter.",
    "Open the local report, or load result.course.json on the local course page. Compare several attempts with the supplied references and keep an observation. No upload or submission is required.",
    "Load several result.course.json files to compare your attempts side by side. Save comparison keeps the loaded metrics locally."
  ],
  "provided_projects": {
    "T_5axis_stress_init": "lesson-assets/T_5axis_stress_init.mapproject.zip",
    "T_5axis_Z_init": "lesson-assets/T_5axis_Z_init.mapproject.zip",
    "A_3axis_8mm": "https://github.com/RyanTaoLiu/Vector3DP/releases/download/course-materials-2026-11-27/A_half_8mm_completed_example_20261201.mapproject.zip",
    "T_3axis_8mm_stress_init": "lesson-assets/T_3axis_8mm_stress_init.mapproject.zip",
    "T_3axis_8mm_Z_init": "lesson-assets/T_3axis_8mm_Z_init.mapproject.zip",
    "Fertility_without_collision": "lesson-assets/Fertility_without_collision_Z_up.mapproject.zip",
    "Fertility_with_collision": "lesson-assets/Fertility_with_collision_Z_up.mapproject.zip",
    "A_3axis_8mm_field_starter": "lesson-assets/A_half_8mm_complete_practical.mapproject.zip"
  },
  "legacy_full_scale_projects": {
    "A_3axis_4p5mm": "lesson-assets/A_3axis_4p5mm.mapproject.zip",
    "A_5axis_collision": "lesson-assets/A_5axis_collision.mapproject.zip"
  },
  "asset_status": {
    "half_8mm": "complete worked project through supports, layers, toolpaths and A1 export",
    "half_4p5mm": "available as raw VTU for comparison",
    "half_5axis": "available as raw VTU for comparison",
    "fertility_three_fields": "available"
  },
  "saved_field_downloads": [
    {
      "title": "Start here: half A alignment and sampled collision comparison",
      "note": "Extract this ZIP and choose its A_half_FEA.vtu as the common FEA source; add its other three VTUs as fields. Use Tensile, 100% and +Z. Both planar references are automatic. Mean error decreases from planar +Z to stress-informed planar, 4.5 mm, 8 mm and five-axis. Both fixed-head fields have zero sampled hits. Five-axis has zero neural hits and 10/329,961 exported-VTU residual hits (0.003%); these are explicitly recorded, not a zero-hit pass. Read the included README for locations, training origins, tool poses and check scope.",
      "files": [
        {
          "label": "Current comparison: matching FEA + three fields + collision reports (ZIP)",
          "file": "lesson-assets/A_HALF_COLLISION_CHECKED_COMPARISON_20261201.zip"
        }
      ]
    },
    {
      "title": "Completed half A 8 mm worked example",
      "note": "Completed 8 mm result with the field, support tree and solid, model/support layers, toolpaths, matching A1 export and linked data. Import this portable project into a new folder and keep its saved placement. The large layer and toolpath collections start hidden. This recorded run is separate from the current field-comparison ZIP.",
      "files": [
        {
          "label": "Completed half A · 8 mm · supports, layers, toolpaths and A1 export",
          "file": "https://github.com/RyanTaoLiu/Vector3DP/releases/download/course-materials-2026-11-27/A_half_8mm_completed_example_20261201.mapproject.zip",
          "bytes": 1923180386,
          "sha256": "d202977bb1d3baa3b2496cb0842d2ca7e2e10d3e1b4418ba010a3f3dcf3b86bb"
        }
      ]
    },
    {
      "title": "Earlier half-trained references and downstream 8 mm project",
      "note": "For the current ordered comparison use the ZIP above, with its own matching FEA source. These earlier half-trained references and the optional 8 mm project are retained for inspection and downstream continuation. A new FEA loading needs its own corresponding fields. This starter contains the model, trained 8 mm field and saved settings. Generate model layers, the support field/tree, compatible model/support layers and toolpaths in the following exercise steps; those generated results are not included.",
      "files": [
        {
          "label": "Common half A FEA volume (ZIP; extract VTU)",
          "file": "lesson-assets/A_half_FEA.vtu.zip"
        },
        {
          "label": "Planar half A field (ZIP; extract VTU)",
          "file": "lesson-assets/A_half_planar.vtu.zip"
        },
        {
          "label": "Five-axis field (ZIP; extract VTU)",
          "file": "lesson-assets/A_half_5axis.vtu.zip"
        },
        {
          "label": "Three-axis · 4.5 mm tool (ZIP; extract VTU)",
          "file": "lesson-assets/A_half_3axis_tool4p5.vtu.zip"
        },
        {
          "label": "Three-axis · 8 mm tool (ZIP; extract VTU)",
          "file": "lesson-assets/A_half_3axis_tool8.vtu.zip"
        },
        {
          "label": "Optional half A 8 mm field starter (model + trained field)",
          "file": "lesson-assets/A_half_8mm_complete_practical.mapproject.zip"
        }
      ]
    },
    {
      "title": "Fertility: three supplied fields",
      "note": "For the Fertility exercise, use the first three mesh downloads: extract each VTU ZIP and add its VTU with File > Import Mesh in the same workspace. Save that workspace as your own project. The last two saved-workspace downloads are optional; they are not needed for these steps. All three meshes use the supplied Z-up pose. Fertility has no FEA stress data for the stress-only comparator. Enabled/disabled refers to collision loss during training, not to whether collisions were found.",
      "files": [
        {
          "label": "1. Start here: planar Fertility mesh (VTU ZIP)",
          "file": "lesson-assets/Fertility_planar_Z_up.vtu.zip"
        },
        {
          "label": "2. Reference: Fertility with collision loss enabled (VTU ZIP)",
          "file": "lesson-assets/Fertility_with_collision_Z_up.vtu.zip"
        },
        {
          "label": "3. Reference: Fertility with collision loss disabled (VTU ZIP)",
          "file": "lesson-assets/Fertility_without_collision_Z_up.vtu.zip"
        },
        {
          "label": "Optional saved workspace: Fertility collision loss enabled (.mapproject.zip)",
          "file": "lesson-assets/Fertility_with_collision_Z_up.mapproject.zip"
        },
        {
          "label": "Optional saved workspace: Fertility collision loss disabled (.mapproject.zip)",
          "file": "lesson-assets/Fertility_without_collision_Z_up.mapproject.zip"
        }
      ]
    },
    {
      "title": "Optional T-bracket: common stress input and saved fields",
      "note": "For .vtu.zip downloads, extract the VTU first. Import these portable projects in the interface. The extra +Z three-axis case retains 14 sampled collisions. T five-axis collision checks were not run; unknown is not zero.",
      "files": [
        {
          "label": "Common stressed T-bracket input (ZIP; extract VTU)",
          "file": "lesson-assets/T_bracket_z_up_stress.vtu.zip"
        },
        {
          "label": "5-axis · stress initializer · no collision",
          "file": "lesson-assets/T_5axis_stress_init.mapproject.zip"
        },
        {
          "label": "5-axis · +Z initializer · no collision",
          "file": "lesson-assets/T_5axis_Z_init.mapproject.zip"
        },
        {
          "label": "3-axis · stress initializer · 8 mm · collision",
          "file": "lesson-assets/T_3axis_8mm_stress_init.mapproject.zip"
        },
        {
          "label": "Extra diagnostic · 3-axis +Z · 14 residual hits",
          "file": "lesson-assets/T_3axis_8mm_Z_init.mapproject.zip"
        }
      ]
    }
  ],
  "tool_note": "Before collision training or checking, inspect the selected tool geometry and keep the field, tool profile and model pose matched. Profile names alone do not specify the complete tool dimensions.",
  "required_inputs": [
    {
      "lesson": "planar",
      "source_file": "course_reporting/web/lesson-assets/A_half_model.vtu",
      "download": "lesson-assets/A_half_model.vtu.zip",
      "sha256": "ab6cb219d8883e1f576be20fd6d2f1eb0db32620319ca932d697bc1f3576751c"
    },
    {
      "lesson": "fertility",
      "source_file": "course_reporting/web/lesson-assets/Fertility_planar_Z_up.vtu",
      "download": "lesson-assets/Fertility_planar_Z_up.vtu.zip",
      "sha256": "2ef809db26de7b203112b1a21afe2063562781c93453ae4125ed1f10006d3d18"
    },
    {
      "lesson": "a",
      "source_file": "course_reporting/web/lesson-assets/A_half_FEA.vtu",
      "download": "lesson-assets/A_half_FEA.vtu.zip",
      "sha256": "e12cfc521319182ae58d45263173733f00d5e07291d008cc6ef9f651e30edf3b"
    },
    {
      "lesson": "t",
      "source_file": "MultiAxisPrinting-dev/data/mesh/T_bracket_z_up_stress.vtu",
      "download": "lesson-assets/T_bracket_z_up_stress.vtu.zip",
      "sha256": "420c79149af10ae6fb59d1f5862173b1dd7955da48b3b8b63b82d455d21ea69e"
    },
    {
      "lesson": "interpolation",
      "source_file": "MultiAxisPrinting-dev/data/mesh/emnbossed_Shape_z_up.vtp",
      "download": "lesson-assets/emnbossed_Shape_z_up.vtp.zip",
      "sha256": "dd6f040ef4462e13cf4b4508e1ac01fd87fd2d4ab9b61e963de16131f73c1472"
    }
  ]
};
