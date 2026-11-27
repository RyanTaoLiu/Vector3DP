"""Isolated Torch worker: build/train a portable job, then sample its field on the FEA mesh."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def validate_initializer(path, values):
    import numpy as np
    import pyvista as pv
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not checkpoint.get("normalization") or not checkpoint.get("field_spec"):
        raise ValueError("Saved initializer needs normalization and field_spec metadata. Build a new initializer with this tool.")
    if checkpoint.get("kind") == "sdf":
        raise ValueError("Choose a layer-field initializer, not an SDF checkpoint.")
    normal = checkpoint["normalization"]
    points = pv.read(values["volume_mesh"]).points
    low, high = points.min(0), points.max(0)
    if not np.allclose(normal["center_mm"], (low + high) / 2) or not np.isclose(normal["scale_mm"], (high - low).max() / 2):
        raise ValueError("Saved initializer normalization does not match this model's position and scale. Build a new initializer.")
    if normal.get("up_axis", values.get("up_axis", "y")) != values.get("up_axis", "y"):
        raise ValueError("Saved initializer build axis differs from Up axis. Match the axis or build a new initializer.")
    return checkpoint


def prepare_initializer(bundle, job):
    sys.path.insert(0, str(bundle.parent))
    from MultiAxisFieldGenerator.cli import load_job
    values, _ = load_job(job, action="build-initializer")
    settings_path = job.parent / "bridge_settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.is_file() else {}
    initializer = Path(values["start_checkpoint"])
    if not initializer.is_file():
        if settings.get("initializer_mode") == "Load saved":
            raise FileNotFoundError(f"Saved initializer does not exist: {initializer}")
        subprocess.run([sys.executable, "-u", "-m", "MultiAxisFieldGenerator", str(job),
                        "--action", "build-initializer"], cwd=bundle.parent, check=True)
    checkpoint = validate_initializer(initializer, values)
    print(f"Initializer network: {checkpoint['field_spec']}", flush=True)
    if checkpoint.get("initialization"):
        print(f"Initializer orientation: {json.dumps(checkpoint['initialization'])}", flush=True)
    target = settings.get("initializer_save_path")
    if target:
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        with initializer.open("rb") as source, target.open("xb") as destination:
            shutil.copyfileobj(source, destination)
        print(f"Saved reusable initializer: {target}", flush=True)
    print(f"Using initializer: {initializer}", flush=True)
    return values


def prepare_sdf(bundle, job):
    """Reuse a compatible checkpoint, or build it once at the job's target."""
    sys.path.insert(0, str(bundle.parent))
    sys.path.insert(0, str(bundle/'runtime'))
    from MultiAxisFieldGenerator.cli import load_job
    from validate_sdf import check_checkpoint
    values,_ = load_job(job,action='build-sdf')
    path = Path(values['sdf_checkpoint'])
    settings_path = job.parent/'bridge_settings.json'
    settings = json.loads(settings_path.read_text(encoding='utf-8')) if settings_path.is_file() else {}
    if path.is_file():
        check_checkpoint(path,Path(values['mesh']))
        print(f'Reusing compatible SDF: {path}',flush=True)
    else:
        if settings.get('sdf_mode') == 'Load saved':
            raise FileNotFoundError(f'Saved SDF does not exist: {path}')
        subprocess.run([sys.executable,'-u','-m','MultiAxisFieldGenerator',str(job),'--action','build-sdf'],
                       cwd=bundle.parent,check=True)
        check_checkpoint(path,Path(values['mesh']))
        print(f'Built reusable SDF: {path}',flush=True)
    target = settings.get('sdf_save_path')
    if target:
        target = Path(target)
        target.parent.mkdir(parents=True,exist_ok=True)
        with path.open('rb') as source,target.open('xb') as destination:
            shutil.copyfileobj(source,destination)
        print(f'Saved reusable SDF copy: {target}',flush=True)
    return values


def sample_job(bundle, job, device="auto", layer_height=0., max_layers=1000):
    import numpy as np
    import pyvista as pv
    import torch
    sys.path.insert(0, str(bundle / "runtime"))
    from fields import load_field, first_order_output

    folder = job.parent
    raw = json.loads(job.read_text(encoding="utf-8"))
    run = Path(raw["output"])
    run = run if run.is_absolute() else folder / run
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    field, checkpoint = load_field(run / "latest.pt", device)
    field.eval().requires_grad_(False)
    normalization = checkpoint["normalization"]
    center = np.asarray(normalization["center_mm"], dtype=float)
    scale = float(normalization["scale_mm"])
    mesh = pv.read(folder / "fea.vtu")
    points = np.asarray(mesh.points, dtype=float)
    low, high = points.min(0), points.max(0)
    if not np.allclose((low + high) / 2, center) or not np.isclose((high - low).max() / 2, scale):
        raise ValueError("FEA coordinates differ from the trained field normalization.")
    values, gradients = [], []
    for start in range(0, len(points), 8192):
        normalized = torch.tensor((points[start:start+8192] - center) / scale, dtype=torch.float32, device=device)
        out = first_order_output(field, normalized)
        values.append(out["scalars"].cpu().numpy().reshape(-1))
        gradients.append(out["grads"].cpu().numpy() / scale)
    values, gradients = np.concatenate(values), np.concatenate(gradients)
    if not np.isfinite(values).all() or not np.isfinite(gradients).all() or np.ptp(values) <= 1e-12:
        raise ValueError("Trained field must be finite and nonconstant before slicing.")
    mesh.point_data["slicer_value"] = values
    mesh.point_data["neural_gradient"] = gradients
    point_lengths = np.linalg.norm(gradients, axis=1)
    mesh.point_data["gradient_point"] = gradients / np.maximum(point_lengths[:, None], 1e-15)
    # These gradients describe the actual piecewise-linear scalar used by VTK contours.
    tets = mesh.cells.reshape(-1, 5)[:, 1:]
    edges = points[tets[:, 1:]] - points[tets[:, :1]]
    cell_gradients = np.linalg.solve(edges, (values[tets[:, 1:]] - values[tets[:, :1]])[..., None])[..., 0]
    cell_lengths = np.linalg.norm(cell_gradients, axis=1)
    cell_normals = cell_gradients / np.maximum(cell_lengths[:, None], 1e-15)
    mesh.cell_data["field_gradient"] = cell_gradients
    mesh.cell_data["gradient"] = cell_normals
    source = json.loads((folder / "fea_export.json").read_text(encoding="utf-8"))
    association = source["association"]
    region = config.get("stress_region", "all")
    top_percent = config.get('stress_top_percent', 100.)
    valid = np.zeros(0, dtype=bool)
    error = np.zeros(0)
    if source.get('field'):
        attributes = mesh.cell_data if association == "cell" else mesh.point_data
        directions = np.asarray(attributes[source["field"]], dtype=float)
        lengths = np.linalg.norm(directions, axis=1)
        normals = cell_normals if association == "cell" else mesh.point_data["gradient_point"]
        normal_lengths = cell_lengths if association == "cell" else point_lengths
        valid = np.isfinite(directions).all(1) & (lengths > 1e-12) & (normal_lengths > 1e-12)
        region = config.get("stress_region", "all")
        top_percent = config.get('stress_top_percent',100.)
        if region != "all" or top_percent < 100:
            # Match the trainer's containing-cell region mask, including point-vector inputs.
            sys.path.insert(0, str(bundle / "runtime"))
            from stress import StressRegion
            gate = StressRegion(folder / "fea.vtu", config["stress_signed_field"], region, config["stress_threshold"], top_percent)
            valid &= gate.mask(mesh.cell_centers().points if association == "cell" else mesh.points)
        error = np.full(len(directions), np.nan)
        error[valid] = np.degrees(np.arcsin(np.clip(np.abs(np.sum(normals[valid] * directions[valid], axis=1) / lengths[valid]), 0., 1.)))
        attributes["stress_orthogonality_error_deg"] = error
        attributes["stress_alignment_valid"] = valid.astype(np.uint8)
    collision_trained = bool(config["collision_training_enabled"])
    mesh.field_data["field_generator_run"] = [str(run.resolve())]
    mesh.field_data["field_generator_job"] = [str(job.resolve())]
    mesh.field_data["generator_axes"] = [5]
    mesh.field_data["collision_training_enabled"] = [int(collision_trained)]
    mesh.set_active_scalars("slicer_value")
    mesh.save(folder / "field.vtu")
    report = dict(run=str(run.resolve()), source=source, checkpoint_epoch=int(checkpoint.get("epoch", 0)),
                  field_spec=checkpoint["field_spec"],
                  initialization=config.get("initialization"),
                  stress_region=region,
                  stress_top_percent=top_percent,
                  alignment_association=association, valid_alignment_samples=int(valid.sum()),
                  mean_orthogonality_error_deg=float(np.mean(error[valid])) if valid.any() else None,
                  p95_orthogonality_error_deg=float(np.quantile(error[valid], .95)) if valid.any() else None,
                  collision_training_enabled=collision_trained,
                  nominal_collision_report=str(run / "nominal_validation" / "report.json")
                      if (run / "nominal_validation" / "report.json").is_file() else None,
                  machine_motion_checked=False,
                  limitation="Direction-tangent layers, not stress-following infill. Collision training is sampled and tool-specific.")
    if layer_height > 0:
        from slicing import build_layers
        volume = mesh.copy(deep=True)
        volume.point_data["field"] = values
        layers, schedule = build_layers(volume, field, center, scale, device, mode="gradient",
                                        height_mm=layer_height, max_layers=max_layers)
        named = pv.MultiBlock()
        named.field_data["generator_axes"] = [5]
        for index, layer in enumerate(layers):
            layer.field_data["generator_axes"] = [5]
            layer.field_data["layer_scalar"] = [schedule["records"][index]["scalar"]]
            named[f"{index}_C{index}_M_0"] = layer
        named.save(folder / "layers.vtm")
        report["slicing"] = schedule
    (folder / "field_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(dict(outputs=dict(field=str(folder / "field.vtu"), report=str(folder / "field_report.json")))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--initializer-only", action="store_true")
    parser.add_argument('--sdf-only',action='store_true',help='Build/reuse and validate the SDF without fitting a layer field.')
    parser.add_argument('--sdf-validation-samples',type=int,default=16384)
    parser.add_argument('--sdf-preview-resolution',type=int,default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--layer-height", type=float, default=0.)
    parser.add_argument("--max-layers", type=int, default=1000)
    args = parser.parse_args()
    bundle, job = args.bundle.resolve(), args.job.resolve()
    import os
    settings_path = job.parent / 'bridge_settings.json'
    settings = json.loads(settings_path.read_text(encoding='utf8')) if settings_path.exists() else {}
    native_threads = int(settings.get('native_threads', 0))
    if native_threads > 0:
        os.environ['MULTIAXIS_NATIVE_THREADS'] = str(native_threads)
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ[key] = str(native_threads)
    if args.sdf_only:
        values = prepare_sdf(bundle,job)
        sys.path.insert(0,str(bundle/'runtime'))
        from validate_sdf import validate
        validate(Path(values['mesh']),Path(values['sdf_checkpoint']),job.parent/'sdf_validation',
                 device=args.device,samples=args.sdf_validation_samples,resolution=args.sdf_preview_resolution)
        return
    if args.train or args.initializer_only:
        if args.train and not args.initializer_only:
            sys.path.insert(0,str(bundle.parent))
            from MultiAxisFieldGenerator.cli import load_job
            from MultiAxisFieldGenerator.runtime.collision_settings import collision_enabled
            pending,_ = load_job(job,action='build-initializer')
            needs_sdf = collision_enabled(pending.get('collision_weight',0),pending.get('epochs',50),pending.get('collision_weight_schedule'))
            if needs_sdf:
                prepare_sdf(bundle,job)
        values = prepare_initializer(bundle, job)
        if args.initializer_only:
            print(json.dumps(dict(outputs=dict(initializer=values["start_checkpoint"]))), flush=True)
            return
        actions = []
        actions.append("train")
        settings_path = job.parent / 'bridge_settings.json'
        settings = json.loads(settings_path.read_text(encoding='utf8')) if settings_path.exists() else {}
        if settings.get('check_after_training', needs_sdf):
            actions.append("check")
        for action in actions:
            command = [sys.executable, "-u", "-m", "MultiAxisFieldGenerator", str(job), "--action", action]
            try:
                subprocess.run(command, cwd=bundle.parent, check=True)
            finally:
                if action=='train':
                    from optimization_reports import report_job
                    report_job(job.parent,5)
    sample_job(bundle, job, args.device, args.layer_height, args.max_layers)


if __name__ == "__main__":
    main()
