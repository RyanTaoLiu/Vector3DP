"""Preview saved neural layers independently of Qt or training (CPU by default).

Exports VTK files for ParaView and PNGs; --interactive opens a PyVista viewer.
Each invocation captures its checkpoint into a new output folder, so it can
inspect latest.pt while another process continues training.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def extract(run, checkpoint, output, bundle, mode, count, height, max_layers, device):
    import numpy as np
    import pyvista as pv
    import torch
    sys.path.insert(0, str(bundle / "runtime"))
    from fields import load_field
    from slicing import build_layers

    config = json.loads((run / "config.json").read_text())
    # Open once: atomic replacement of latest.pt cannot mix different epochs.
    snapshot = output / "checkpoint.pt"
    with checkpoint.open("rb") as source, snapshot.open("xb") as target:
        shutil.copyfileobj(source, target)
    field, saved = load_field(snapshot, device)
    field.eval().requires_grad_(False)
    normal = saved["normalization"]
    center, scale = np.asarray(normal["center_mm"]), float(normal["scale_mm"])
    volume = pv.read(config["volume_mesh"])
    points = np.asarray(volume.points)
    if not np.allclose((points.min(0) + points.max(0)) / 2, center) or not np.isclose(np.ptp(points, axis=0).max() / 2, scale):
        raise ValueError("Checkpoint normalization differs from volume mesh.")
    values = []
    with torch.no_grad():
        for start in range(0, len(points), 8192):
            x = torch.tensor((points[start:start+8192] - center) / scale, dtype=torch.float32, device=device)
            values.append(field(x)["scalars"].cpu().numpy().reshape(-1))
    volume.point_data["field"] = np.concatenate(values)
    layers, schedule = build_layers(volume, field, center, scale, device,
        mode=mode, count=count, height_mm=height, max_layers=max_layers)
    for index, layer in enumerate(layers):
        layer.point_data["layer_index"] = np.full(layer.n_points, index)
        layer.field_data["layer_scalar"] = [schedule["records"][index]["scalar"]]
    layers.save(output / "layers.vtm")
    volume.save(output / "field.vtu")
    model = volume.extract_surface(algorithm="dataset_surface")
    model.clear_data()
    model.save(output / "model.vtp")
    report = dict(run=str(run), source_checkpoint=str(checkpoint), epoch=saved.get("epoch", 0),
        field_spec=field.spec, normalization=normal, slicing=schedule,
        limitation="Geometric layer preview; no collision, machine or mechanical verification.")
    (output / "preview.json").write_text(json.dumps(report, indent=2))
    print(f"Epoch {report['epoch']}: {len(layers)} layers; frequency {field.spec['frequency']}; truncated={schedule['truncated']}", flush=True)
    return model, layers, report


def show(scenes, output, interactive):
    import pyvista as pv
    plot = pv.Plotter(shape=(1, len(scenes)), off_screen=not interactive,
                      window_size=(900 * len(scenes), 850))
    actors = []
    for panel, (model, layers, report) in enumerate(scenes):
        plot.subplot(0, panel)
        plot.set_background("#f4f6f8")
        shell = plot.add_mesh(model, color="#b8c3cc", opacity=.12)
        all_layers = plot.add_mesh(layers.combine(), scalars="layer_index", cmap="turbo",
                                  show_scalar_bar=False, smooth_shading=False)
        selected = plot.add_mesh(layers[0], color="#e06020", show_edges=True)
        selected.SetVisibility(False)
        actors.append((shell, all_layers, selected))
        label = report.get('label', 'Initializer' if panel == 0 and len(scenes) > 1 else 'Saved field')
        plot.add_text(f"{label} | epoch {report['epoch']}\n"
                      f"{len(layers)} layers | omega {report['field_spec']['frequency']:.4g}",
                      font_size=12, color="#182535")
        plot.add_axes()
        if interactive:
            def select(value, layer_set=layers, actor=selected, stack=all_layers):
                index = min(len(layer_set)-1, max(0, int(round(value))))
                actor.mapper.SetInputData(layer_set[index])
                actor.SetVisibility(True)
                stack.SetVisibility(False)
            if len(layers) > 1:
                plot.add_slider_widget(select, [0, len(layers)-1], value=0,
                    title="Layer", pointa=(.1,.1), pointb=(.85,.1))
                # Creating the slider invokes its callback. Start with the full
                # stack visible; selecting a layer then switches to that layer.
                all_layers.SetVisibility(True)
                selected.SetVisibility(False)
        plot.view_isometric()
    plot.link_views()
    plot.reset_camera()
    if interactive:
        def toggle_all():
            for _, stack, selected in actors:
                stack.SetVisibility(not stack.GetVisibility())
                selected.SetVisibility(not stack.GetVisibility())
            plot.render()
        def toggle_model():
            for shell, _, _ in actors:
                shell.SetVisibility(not shell.GetVisibility())
            plot.render()
        plot.add_key_event("a", toggle_all)
        plot.add_key_event("m", toggle_model)
        print("Mouse: rotate/zoom. Slider: individual layer. A: all layers. M: model.", flush=True)
        plot.show(title="Neural layer verification", screenshot=str(output / "interactive.png"))
    else:
        plot.show(auto_close=False, interactive=False)
        plot.screenshot(output / "isometric.png")
        plot.view_xz()
        plot.screenshot(output / "side.png")
        plot.close()


def latest_run(jobs_folder):
    """Find the newest saved training checkpoint, excluding previews and test runs."""
    candidates = []
    for checkpoint in jobs_folder.rglob("latest.pt"):
        parts = checkpoint.relative_to(jobs_folder).parts[:-1]
        if any("smoke" in part.lower() or part.lower() in {"tests", "previews", "cache"} for part in parts):
            continue
        if (checkpoint.parent / "config.json").is_file():
            candidates.append(checkpoint)
    if not candidates:
        raise FileNotFoundError(f"No saved training runs found in {jobs_folder}")
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, str(path))).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="Training run folder containing config.json")
    source.add_argument("--latest", action="store_true", help="Pick the most recently saved run, excluding smoke tests and previews")
    source.add_argument("--view-preview", type=Path, help="Reopen exported preview without evaluating the network")
    source.add_argument("--saved-jobs", type=Path, nargs='+',
                        help="View existing exported job folders side by side, without reevaluating the network")
    parser.add_argument("--jobs-folder", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data" / "five_axis_field_jobs",
                        help="Folder searched by --latest")
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parents[2] / "MultiAxisFieldGenerator")
    parser.add_argument("--checkpoint", type=Path, default=Path("latest.pt"), help="Absolute or relative to run")
    parser.add_argument("--output", type=Path, help="New folder only; defaults to a unique previews subfolder")
    parser.add_argument("--compare-initial", action="store_true")
    parser.add_argument("--mode", choices=["uniform", "gradient"], default="uniform")
    parser.add_argument("--count", type=int, default=24, help="Uniform scalar levels; not physical layer spacing")
    parser.add_argument("--height", type=float, default=.4, help="Target mm spacing in gradient mode")
    parser.add_argument("--max-layers", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    from vtkmodules.vtkCommonCore import vtkSMPTools
    vtkSMPTools.SetBackend("Sequential")
    if args.saved_jobs:
        import numpy as np
        import pyvista as pv
        folders=[p.resolve() for p in args.saved_jobs]
        output=(args.output or folders[0]/'layer_previews'/(datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid4().hex[:8])).resolve()
        output.mkdir(parents=True,exist_ok=False)
        scenes=[]
        for folder in folders:
            report=json.loads((folder/'field_report.json').read_text())
            layers=pv.read(folder/'layers.vtm')
            if not len(layers) or any(layer is None or not layer.n_points for layer in layers):
                raise ValueError(f'Empty exported layer in {folder}')
            for index,layer in enumerate(layers):
                layer.point_data['layer_index']=np.full(layer.n_points,index)
            label={'stress_planar':'Stress-informed planar','z_planar':'Z-planar'}.get(folder.name,folder.name)
            config_path=folder/'run/config.json'
            if config_path.is_file():
                config=json.loads(config_path.read_text())
                schedule=config.get('collision_weight_schedule',[])
                if config.get('collision_training_enabled') and schedule:
                    label+=f" | {float(schedule[-1][1])/1000:g}k by epoch {int(schedule[-1][0])}"
                    label+=' | gradient normalized' if config.get('normalize_collision_by_gradient') else ' | raw loss'
            preview=dict(epoch=report['checkpoint_epoch'],field_spec=report['field_spec'],label=label)
            scenes.append((pv.read(folder/'model.obj'),layers,preview))
        (output/'saved_jobs.json').write_text(json.dumps(dict(jobs=[str(p) for p in folders]),indent=2))
        show(scenes,output,args.interactive)
        print(f'Preview saved: {output}',flush=True)
        return
    if args.view_preview:
        import pyvista as pv
        output = args.view_preview.resolve()
        scenes = []
        for label in ("initial", "current"):
            folder = output / label
            if (folder / "preview.json").is_file():
                scenes.append((pv.read(folder / "model.vtp"), pv.read(folder / "layers.vtm"),
                               json.loads((folder / "preview.json").read_text())))
        if not scenes:
            parser.error("No exported initial/current preview found in --view-preview")
        show(scenes, output, args.interactive)
        return
    import torch
    torch.set_num_threads(4)
    if args.latest:
        try:
            run = latest_run(args.jobs_folder.resolve())
        except FileNotFoundError as error:
            parser.error(str(error))
    else:
        run = args.run.resolve()
    print(f"Viewing run: {run}", flush=True)
    config = json.loads((run / "config.json").read_text())
    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else run / args.checkpoint
    output = args.output or run / "previews" / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8])
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    paths = [("initial", Path(config["start_checkpoint"]))] if args.compare_initial else []
    paths.append(("current", checkpoint))
    scenes = []
    for label, path in paths:
        target = output / label
        target.mkdir()
        scenes.append(extract(run, path, target, args.bundle.resolve(), args.mode,
            args.count, args.height, args.max_layers, args.device))
    show(scenes, output, args.interactive)
    print(f"Preview saved: {output}", flush=True)


if __name__ == "__main__":
    main()
