"""Reproducible integration checks using real numerical workers and Qt rendering.

Run from an activated GUI environment: python scripts/validate_projected_pipeline.py
Optional: --real-input PATH_TO_EXPORTED_Y_UP_OBJ_LAYERS to replay an existing job.
Artifacts and the JSON report are retained under data/projected_jobs/audit_runs.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pyvista as pv
from PyQt5.QtWidgets import QApplication
from algorithms.algorithmBase import AlgorithmBase
from algorithms.algorithmManager import find_algorithm_dir_categorized
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.slicer.slicer import Slicer
from algorithms.toolpathGeneration.projectedToolpaths import ProjectedToolpaths, RunProjectedConfig
from components.meshView.meshPyvistaViewer import MeshPyvistaViewer
from components.meshView.meshTreeModel import MeshTreeModel
from utils.meshType import meshType
from utils.projectedPipeline import load_toolpaths, run_cli, transform_vectors


def square(z, x=0.0, size=10.0):
    mesh = pv.Plane(center=(x, 0, z), i_size=size, j_size=size, i_resolution=3, j_resolution=3).triangulate()
    mesh.points[:, 2] += 0.015 * mesh.points[:, 0]
    return mesh


def assert_paths(blocks, width=None):
    assert len(blocks) > 0, "No path layers"
    for block in blocks:
        assert block.n_lines > 0 and not block.faces.size and block.n_verts == 0
        assert np.isfinite(block.points).all()
        assert np.isfinite(block.point_data["Normals"]).all()
        assert np.all(block.point_data["height"] >= 0)
        lines = block.lines.reshape(-1, 3)
        assert not block.point_data["travel_destination"][lines[:, 2]].any(), "Travel drawn as extrusion"
        if width is not None:
            np.testing.assert_allclose(block.point_data["width"], width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--render", action="store_true", help="Exercise the real Qt/OpenGL viewer; requires graphics access")
    parser.add_argument("--only", nargs="+", help="Run only the named cases")
    parser.add_argument("--preview-config", type=Path, help="Existing config for a viewer-only check")
    args = parser.parse_args()
    destination = args.output or ROOT / "data" / "projected_jobs" / "audit_runs" / uuid4().hex[:10]
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    app = QApplication.instance() or QApplication([])
    results = []
    cache = {}
    if args.preview_config:
        preview = json.loads(args.preview_config.read_text())
        cache["paths"] = load_toolpaths(preview["paths"]["heights"])
    defaults = ProjectedToolpaths.Parameters()

    def check(name, action):
        if args.only and name not in args.only:
            return
        started = time.monotonic()
        log = destination / f"{name}.log"
        try:
            with log.open("w", encoding="utf-8") as output, redirect_stdout(output):
                detail = action()
            result = dict(case=name, status="passed", details=detail)
        except Exception:
            error = traceback.format_exc()
            with log.open("a", encoding="utf-8") as output:
                output.write(error)
            result = dict(case=name, status="failed", error=error)
        result.update(seconds=round(time.monotonic() - started, 3), log=str(log))
        results.append(result)
        (destination / "report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"{name}: {result['status']} ({result['seconds']}s)", flush=True)

    def generate(layers, **options):
        params = ProjectedToolpaths.Parameters(output_folder=str(destination / "jobs"), **options)
        result = ProjectedToolpaths().run(params, mesh=SimpleNamespace(pv_mesh=layers))
        assert_paths(result, params.spacing)
        config = json.loads(Path(result.field_data["pipeline_config"][0]).read_text())
        assert config["heights_3axis"]["previous_main_window"] == params.previous_main_window
        heights_meta = json.loads((Path(config["paths"]["heights"]) / "batch_3axis.meta.json").read_text())
        assert heights_meta["previous_main_window"] == params.previous_main_window
        metadata = json.loads((Path(config["paths"]["toolpaths"]) / "batch_paths.meta.json").read_text())
        return result, config, metadata

    def dialogs():
        catalog = find_algorithm_dir_categorized(ROOT / "src" / "algorithms", AlgorithmBase)
        model = MeshTreeModel()
        names = []
        def visit(branch):
            for key, value in branch.items():
                if key == "_classes":
                    for algorithm in value:
                        widget = AlgorithmWidget(algorithm, model=model)
                        if algorithm.name() in {"Projected Toolpaths", "Run Projected Config"}:
                            assert "pipeline_folder" not in algorithm.Parameters.model_fields
                            assert "python_executable" not in algorithm.Parameters.model_fields
                        if algorithm.name() == "Projected Toolpaths":
                            assert "previous_main_window" in algorithm.Parameters.model_fields
                        widget.close()
                        names.append(algorithm.name())
                else:
                    visit(value)
        visit(catalog)
        assert "ContourToolpathGerneration" not in names
        assert "CollectionDetect" not in names
        return names
    check("algorithm_dialogs", dialogs)

    # All directions, patterns, independent width/sampling, and multi-worker execution.
    directions = ProjectedToolpaths.Parameters.model_fields["infill_direction"].annotation.__args__
    for number, direction in enumerate(directions):
        def job(number=number, direction=direction):
            layers = pv.MultiBlock({f"{i}_C{i}_M_0": square(.2 * (i + 1)) for i in (0, 1)})
            layers["2_C2_M_0"] = None
            pattern = ("hybrid", "sparse", "raster", "hybrid", "sparse", "raster")[number]
            paths, config, metadata = generate(layers, pattern=pattern, infill_direction=direction,
                                               custom_angle=30, spacing=.6, resample_spacing=.2,
                                               boundary_count=2, solid_base_layers=0, solid_top_layers=0,
                                               layer_workers=2, previous_main_window=2)
            assert len(paths) == 2
            mapping = json.loads((Path(paths.field_data["pipeline_config"][0]).parent / "layer_mapping.json").read_text())
            assert len(mapping["skipped_layers"]) == 1
            expected = ((0, 90), (45, 135), (0, 0), (45, 45), (90, 90), (30, 30))[number]
            for index, block in enumerate(paths):
                projected = block.points
                edges = block.lines.reshape(-1, 3)[:, 1:]
                delta = projected[edges[:, 1]] - projected[edges[:, 0]]
                angles = np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) % 180
                difference = np.abs((angles - expected[index] + 90) % 180 - 90)
                assert np.count_nonzero(difference < .01) > 20, "Hatch orientation did not reach geometry"
            cache["paths"] = paths
            return dict(pattern=pattern, direction=direction, layers=len(paths), config=paths.field_data["pipeline_config"][0])
        check(f"direction_{number}", job)

    def contours_and_holes():
        # A real hole and disconnected component: no printing chord may cross uncovered area.
        ring = pv.Disc(center=(0, 0, .2), inner=2, outer=4, r_res=2, c_res=48).triangulate()
        islands = ring + square(.2, x=8, size=2)
        result, config, metadata = generate(pv.MultiBlock({"0_0": islands}), pattern="contours", boundary_count=2)
        points = transform_vectors(result[0].points, "z")
        edges = result[0].lines.reshape(-1, 3)[:, 1:]
        midpoint = (points[edges[:, 0]] + points[edges[:, 1]]) / 2
        radius = np.linalg.norm(midpoint[:, [0, 2]], axis=1)
        assert np.all(radius > 1.95), "Printing chord crosses the hole"
        assert not np.any((midpoint[:, 0] > 4.1) & (midpoint[:, 0] < 6.9)), "Printing chord crosses island gap"
        assert result[0].point_data["travel_destination"].any()
        return dict(edges=result[0].n_lines, travel_breaks=int(result[0].point_data["travel_destination"].sum()))
    check("contours_holes_islands", contours_and_holes)

    def overlapping_disconnected_patches():
        # Separate 3D sheets overlap completely in projection; union-before-split loses one.
        bottom = pv.Plane(center=(0, 0, .2), i_size=6, j_size=6, i_resolution=2, j_resolution=2).triangulate()
        top = bottom.copy()
        top.points[:, 2] += .4
        result, config, metadata = generate(pv.MultiBlock({"7_2": bottom + top}),
                                             pattern="hybrid", boundary_count=1, layer_workers=2)
        assert result.keys() == ['7_2'], 'Patch IDs changed the original layer identity'
        assert metadata['layers'][0]['connected_patch_count'] == 2
        assert len(metadata['layers'][0]['connected_patches']) == 2
        mesh = result[0]
        assert np.count_nonzero(np.isclose(mesh.points[:, 2], .2)) > 10
        assert np.count_nonzero(np.isclose(mesh.points[:, 2], .6)) > 10
        edges = mesh.lines.reshape(-1, 3)[:, 1:]
        assert np.all(np.abs(mesh.points[edges[:, 0], 2] - mesh.points[edges[:, 1], 2]) < .01), 'Extrusion joins separate patches'
        assert mesh.point_data['travel_destination'].any()
        return dict(layer_identity='7_2', independent_patches=2, result_layers=len(result))
    check("overlapping_disconnected_patches", overlapping_disconnected_patches)

    def saved_config():
        paths = cache["paths"]
        params = RunProjectedConfig.Parameters(config_file=paths.field_data["pipeline_config"][0])
        result = RunProjectedConfig().run(params)
        assert_paths(result, .6)
        assert len(result) == len(paths)
        return len(result)
    check("saved_config", saved_config)

    def threaded_dialog():
        model = MeshTreeModel()
        layers = pv.MultiBlock({"0_0": square(.2), "1_0": square(.4)})
        model.add_mesh(layers, "Audit input", mesh_type=meshType.MULTIBLOCK)
        widget = AlgorithmWidget(ProjectedToolpaths, model=model)
        errors = []
        widget._on_thread_failed = errors.append
        widget.param_root.child("output_folder").setValue(str(destination / "threaded_job"))
        widget._launch()
        deadline = time.monotonic() + 180
        while widget.thread.isRunning() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.02)
        assert not widget.thread.isRunning(), "GUI worker did not finish"
        app.processEvents()
        assert not errors, errors
        result = model.get_mesh("Audit input-Projected Toolpaths")
        assert result is not None and model.rowCount() == 2
        assert_paths(result.pv_mesh, .5)
        assert widget.apply_btn.isEnabled()
        widget.close()
        return dict(layers=len(result.pv_mesh), mesh_tree_rows=model.rowCount())
    check("threaded_dialog_round_trip", threaded_dialog)

    def slicer_to_paths():
        import tetgen
        surface = pv.Sphere(radius=4, theta_resolution=12, phi_resolution=12)
        tet = tetgen.TetGen(surface)
        tet.tetrahedralize(order=1, mindihedral=10, minratio=1.5)
        volume = tet.grid
        volume.points[:, 2] += 4
        volume.point_data["slice_scalar"] = volume.points[:, 2].copy()
        layers = Slicer().run(Slicer.Parameters(sliceThickness=1.5, needRemesh=True, targetEdgeLength=.7),
                              mesh=SimpleNamespace(pv_mesh=volume), field_name="slice_scalar")
        result, _, _ = generate(layers, pattern="hybrid", layer_workers=2)
        assert len(result) > 1
        return dict(slices=len(layers), path_layers=len(result))
    check("tetra_slicer_remesh_paths", slicer_to_paths)

    def support_model():
        export = destination / "compatible_export"
        for part in ("model", "support"):
            (export / f"{part}_layers").mkdir(parents=True)
            manifest = []
            for main in (0, 1):
                height = .2 * (2 * main + (1 if part == "support" else 2))
                mesh = square(height) + square(height, x=18)
                mesh.points = transform_vectors(mesh.points, "z")
                mesh.save(export / f"{part}_layers" / f"{main}_0.obj")
                manifest.append(dict(file=f"{main}_0.obj", scalar=float(main), part=part,
                                     is_platform_layer=part == "support" and main == 0,
                                     is_contact_layer=part == "support" and main == 1))
            (export / f"{part}_layer_manifest.json").write_text(json.dumps(manifest))
        (export / "compatible_export.json").write_text("{}")
        config = destination / "support_config.json"
        run_cli(defaults.pipeline_folder, defaults.python_executable, "init-config", "--pipeline", "support-model",
                "--config", config, "--export-root", export, "--output-root", destination / "support_outputs", "--layer-workers", 2)
        result = RunProjectedConfig().run(RunProjectedConfig.Parameters(config_file=str(config)))
        assert_paths(result)
        assert len(result) == 4
        metadata = json.loads((Path(result.field_data["pipeline_heights"][0]) / "batch_3axis.meta.json").read_text())
        assert all(layer['connected_patch_count'] == 2 for layer in metadata['layers'])
        schedule = json.loads((destination / "support_outputs" / "combined_input_surfaces" / "print_schedule.json").read_text())
        assert [row["part"] for row in schedule["layers"]] == ["support", "model", "support", "model"]
        bare = destination / "bare"
        run_cli(defaults.pipeline_folder, defaults.python_executable, "export-bare",
                result.field_data["pipeline_heights"][0], bare, "--machine-name", "example_machine")
        assert any(bare.rglob("*.gcode"))
        return dict(layers=len(result), bare_export=str(bare))
    check("support_model_and_bare_export", support_model)

    def actual_viewer():
        model = MeshTreeModel()
        viewer = MeshPyvistaViewer(model=model)
        viewer.resize(1000, 700)
        viewer.viewer.resize(1000, 700)
        viewer.viewer.ren_win.SetSize(1000, 700)
        viewer.viewer.ren_win.SetOffScreenRendering(1)
        model.add_mesh(cache["paths"], "Audited paths", mesh_type=meshType.MULTIBLOCK)
        app.processEvents()
        item = model.get_mesh("Audited paths")
        assert item.pv_actor is not None
        viewer._reset_camera_to_mesh(item)
        pixels = viewer.viewer.screenshot(str(destination / "viewer_all_layers.png"), window_size=(1000, 700))
        assert pixels.shape[:2] == (700, 1000) and pixels.std() > 5
        item.active_scalars_name = cache["paths"].keys()[0]
        viewer.rebuild_mesh_actor(item)
        viewer.viewer.screenshot(str(destination / "viewer_single_layer.png"))
        viewer.viewer.close()
        viewer.close()
        return dict(all_layers=str(destination / "viewer_all_layers.png"), single_layer=str(destination / "viewer_single_layer.png"))

    if args.real_input:
        def real_input():
            layers = pv.MultiBlock()
            for path in sorted(args.real_input.glob("*.obj"), key=lambda p: tuple(map(int, p.stem.split("_")))):
                mesh = pv.read(path)
                mesh.points = transform_vectors(mesh.points, "z", inverse=True)
                layers[path.stem] = mesh
            assert len(layers) > 0
            layers[f"{max(int(name.split('_')[0]) for name in layers.keys()) + 1}_0"] = None
            result, config, metadata = generate(layers, layer_workers=2)
            return dict(source=str(args.real_input), valid_input_layers=len(layers) - 1,
                        output_layers=len(result), config=result.field_data["pipeline_config"][0])
        check("replay_user_exported_layers", real_input)
    if args.render:
        check("actual_qt_viewer", actual_viewer)
    print(f"Report: {destination / 'report.json'}", flush=True)
    return 1 if any(row["status"] == "failed" for row in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
