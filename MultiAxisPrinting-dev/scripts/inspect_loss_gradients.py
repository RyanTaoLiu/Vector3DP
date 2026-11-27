"""Audit per-loss parameter gradients at saved neural-field checkpoints.

Use the generator Python environment. No optimizer steps are taken. The audit
uses repeatable diagnostic minibatches rather than replaying training batches.
Collision-enabled epochs are rejected rather than reporting incomplete totals.
"""
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from uuid import uuid4

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import torch

APP = Path(__file__).resolve().parents[1]
RUNTIME = APP.parent / "MultiAxisFieldGenerator" / "runtime"
sys.path.insert(0, str(RUNTIME))

from fields import load_field
from run_model import (
    parser as training_parser, prepare_data, draw_indices, regularization,
    surface_losses, orientation_weight_at_epoch, capture_orientation_reference,
    topology_regularization_scale_at_epoch, gradient_regularization_blend_at_epoch,
    collision_weight_at_epoch,
)
from root_sampling import PartRootDomain
from stress import StressConstraints


def gradient_statistics(losses, weights, parameters, include_disabled=False, verify_sum=False, return_vectors=False):
    """Measure gradients without writing .grad or changing any model parameter."""
    parameters = tuple(p for p in parameters if p.requires_grad)
    if not parameters:
        raise ValueError("The model has no trainable parameters")
    if set(losses) != set(weights) or any(not math.isfinite(w) or w < 0 for w in weights.values()):
        raise ValueError("Every loss needs a finite nonnegative weight")
    zero = torch.cat([torch.zeros_like(p).reshape(-1) for p in parameters]).double()
    vectors, components = {}, {}
    for name, loss in losses.items():
        weight = float(weights[name])
        raw_norm = None
        gradient = zero
        if weight > 0 or include_disabled:
            if loss.requires_grad:
                grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
                gradient = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                                      for p, g in zip(parameters, grads)]).detach().double()
            raw_norm = float(gradient.norm())
        vectors[name] = gradient * weight
        components[name] = dict(loss=float(loss.detach()), weight=weight,
                                weighted_loss=float(loss.detach())*weight,
                                raw_gradient_l2=raw_norm,
                                weighted_gradient_l2=float(vectors[name].norm()))
    total = sum(vectors.values(), zero.clone())
    total_squared = float(total.square().sum())
    norm_sum = sum(c["weighted_gradient_l2"] for c in components.values())
    for name, component in components.items():
        component["norm_share"] = component["weighted_gradient_l2"]/norm_sum if norm_sum else 0.
        component["projection_on_total"] = float(vectors[name].dot(total))/total_squared if total_squared else None
    cosines = {}
    for i, name in enumerate(vectors):
        cosines[name] = {}
        for other in list(vectors)[i+1:]:
            denominator = components[name]["weighted_gradient_l2"] * components[other]["weighted_gradient_l2"]
            cosine = float(vectors[name].dot(vectors[other]))/denominator if denominator else None
            cosines[name][other] = min(1., max(-1., cosine)) if cosine is not None else None
    if verify_sum:
        combined = sum((weights[name]*loss for name, loss in losses.items()))
        grads = torch.autograd.grad(combined, parameters, allow_unused=True)
        direct = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                            for p, g in zip(parameters, grads)]).detach().double()
        torch.testing.assert_close(total, direct, rtol=2e-4, atol=2e-6)
    if not torch.isfinite(total).all() or not all(
            math.isfinite(c["weighted_loss"]) and math.isfinite(c["weighted_gradient_l2"])
            for c in components.values()):
        raise FloatingPointError("Nonfinite loss or gradient in the audit")
    result = dict(components=components, cosine=cosines, total_gradient_l2=math.sqrt(total_squared),
                  cancellation_ratio=math.sqrt(total_squared)/norm_sum if norm_sum else 0.)
    return (result, vectors) if return_vectors else result


def mean_gradient_statistics(vector_sums, count, batch_rows):
    """Gradient of the batch-mean loss, distinct from mean batch gradient norms."""
    vectors = {name: value/count for name, value in vector_sums.items()}
    total = sum(vectors.values(), torch.zeros_like(next(iter(vectors.values()))))
    norms = {name: float(value.norm()) for name, value in vectors.items()}
    norm_sum = sum(norms.values())
    cosines = {}
    components = {}
    for i, (name, value) in enumerate(vectors.items()):
        # E||g||^2 - ||Eg||^2 measures the across-batch fluctuation of each
        # gradient; it is not an estimate of uncertainty in a population norm.
        mean_squared = np.mean([row["components"][name]["weighted_gradient_l2"]**2 for row in batch_rows])
        components[name] = dict(weighted_gradient_l2=norms[name],
                                norm_share=norms[name]/norm_sum if norm_sum else 0.,
                                batch_noise_rms=math.sqrt(max(0., mean_squared-norms[name]**2)))
        cosines[name] = {}
        for other in list(vectors)[i+1:]:
            denominator = norms[name]*norms[other]
            cosines[name][other] = min(1., max(-1., float(value.dot(vectors[other]))/denominator)) if denominator else None
    return dict(components=components, cosine=cosines, total_gradient_l2=float(total.norm()),
                cancellation_ratio=float(total.norm())/norm_sum if norm_sum else 0.)


def summary(values):
    finite = [v for v in values if v is not None]
    if not finite:
        return None
    return dict(mean=float(np.mean(finite)), median=float(np.median(finite)),
                min=float(np.min(finite)), max=float(np.max(finite)),
                p25=float(np.quantile(finite, .25)), p75=float(np.quantile(finite, .75)))


def summarize_batches(rows):
    components = {}
    for name in rows[0]["components"]:
        samples = [row["components"][name] for row in rows]
        components[name] = {key: summary([c[key] for c in samples]) for key in samples[0]}
        components[name]["largest_weighted_gradient_batches"] = sum(
            name == max(row["components"], key=lambda k: row["components"][k]["weighted_gradient_l2"])
            and row["components"][name]["weighted_gradient_l2"] > 0 for row in rows)
    cosine = {}
    for name, pairs in rows[0]["cosine"].items():
        cosine[name] = {}
        for other in pairs:
            values = [row["cosine"][name][other] for row in rows]
            stats = summary(values)
            if stats is not None:
                stats["negative_fraction"] = float(np.mean([v < 0 for v in values if v is not None]))
            cosine[name][other] = stats
    return dict(components=components, cosine=cosine,
                total_gradient_l2=summary([r["total_gradient_l2"] for r in rows]),
                cancellation_ratio=summary([r["cancellation_ratio"] for r in rows]))


def effective_weights(args, epoch):
    # Epoch zero is the initializer under the first optimization epoch's weights.
    epoch = max(1, epoch)
    topology = topology_regularization_scale_at_epoch(epoch, args.topology_regularization_ramp_epochs,
                                                       args.topology_regularization_start_factor)
    restored, unit = gradient_regularization_blend_at_epoch(epoch, args.gradient_norm_warmup_epochs,
                                                           args.gradient_norm_transition_epochs)
    collision = collision_weight_at_epoch(epoch, args.collision_weight, args.collision_weight_schedule)
    if collision > 0:
        raise ValueError("This audit currently supports collision-disabled epochs only; collision gradients would be missing from the total.")
    return dict(stress=args.stress_weight if args.stress_file else 0.,
                variation=topology*restored*args.variation_weight,
                small_gradient=topology*restored*args.small_gradient_weight,
                curvature=topology*args.curvature_weight,
                gradient_norm=unit*args.gradient_norm_weight,
                support=args.support_weight if args.objective != "stress" else 0.,
                base=args.base_weight, anchor=args.anchor_weight,
                orientation=orientation_weight_at_epoch(epoch, args.epochs, args.orientation_constraint_weight,
                                                        args.orientation_start_fraction, args.orientation_ramp_fraction))


def checkpoint_paths(run, config, epochs):
    paths = []
    for epoch in epochs:
        path = (Path(config["start_checkpoint"]) if epoch == 0 else
                run/"latest.pt" if epoch == -1 else run/"checkpoints"/f"epoch_{epoch:06d}.pt")
        if not path.is_file():
            raise FileNotFoundError(f"Requested checkpoint does not exist: {path}")
        if path not in paths:
            paths.append(path)
    return paths


def reference_axis(config, epoch, field, data, args, device, weight):
    if not weight:
        return None, "inactive"
    updates = config.get("orientation_constraint", {}).get("reference_updates", [])
    eligible = [u for u in updates if u["epoch"] <= epoch]
    if eligible:
        update = max(eligible, key=lambda u: u["epoch"])
        return torch.tensor(update["reference_axis"], dtype=torch.float32, device=device), f"saved_epoch_{update['epoch']}"
    if epoch == 0:
        axis, *_ = capture_orientation_reference(field, data["surface"], data["normals"], data["up_vector"],
            args.orientation_reference_samples, torch.Generator(device=device).manual_seed(args.seed+600))
        return axis, "recomputed_first_epoch_reference"
    raise ValueError("No saved orientation-reference update is available for this active checkpoint")


def audit_job(job, output, options):
    job = job.resolve()
    run = job if (job/"config.json").is_file() else job/"run"
    saved_config = json.loads((run/"config.json").read_text(encoding="utf-8"))
    defaults = vars(training_parser().parse_args(["--mesh", saved_config["mesh"],
                                                  "--start-checkpoint", saved_config["start_checkpoint"]]))
    args = SimpleNamespace(**(defaults | saved_config))
    for name in ("mesh", "volume_mesh", "stress_file", "start_checkpoint"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, Path(value))
    output.mkdir(parents=True, exist_ok=False)
    samples = output/"samples"
    (samples/"cache").mkdir(parents=True)
    for cache in (run/"cache").glob("grid_*.npz"):
        shutil.copyfile(cache, samples/"cache"/cache.name)
    device = torch.device(options.device if options.device != "auto" else
                          "cuda" if torch.cuda.is_available() else "cpu")
    data, metadata = prepare_data(args.mesh, args.grid_spacing, args.seed, args.validation_count,
                                  device, samples, up_axis=args.up_axis, base_band_mm=args.base_band_mm)
    scale = metadata["scale_mm"]
    stress = None
    if args.stress_file:
        import igl
        vertices, faces = igl.read_triangle_mesh(str(args.mesh))
        stress = StressConstraints(args, np.array(metadata["center_mm"]), scale, device, vertices, faces)
        domain = None
        if args.stress_sampling == "fps":
            stress.count = len(data["train"])
        else:
            if args.volume_mesh is None:
                raise ValueError("Resampled stress diagnostics need the saved tetrahedral volume mesh")
            domain = PartRootDomain(args.volume_mesh, metadata["center_mm"], scale, device,
                                    cell_mm=args.root_cell_mm, inset_mm=args.root_surface_inset_mm)
        stress.resample(domain, torch.Generator(device=device).manual_seed(options.seed+500))
    generator = torch.Generator(device=device).manual_seed(options.seed)
    batches = []
    for _ in range(options.batches):
        batches.append(dict(
            interior=draw_indices(len(data["train"]), args.interior_batch, device, generator),
            surface=draw_indices(len(data["surface"]), args.surface_batch, device, generator),
            base=draw_indices(len(data["base"]), args.base_batch, device, generator),
            stress=draw_indices(len(stress.points_epoch), args.stress_batch, device, generator) if stress else None))
    arrays = {f"{i}_{key}": ids.cpu().numpy() for i, batch in enumerate(batches) for key, ids in batch.items() if ids is not None}
    np.savez_compressed(samples/"batch_indices.npz", **arrays)
    answer = dict(job=str(job), run=str(run), device=str(device), batches=options.batches,
                  seed=options.seed, stress_sampling=args.stress_sampling,
                  stress_points=len(stress.points_epoch) if stress else 0,
                  training_batch_sizes={key: getattr(args, key) for key in
                                        ("interior_batch", "surface_batch", "base_batch", "stress_batch")},
                  source_sha256={name: hashlib.sha256((RUNTIME/name).read_bytes()).hexdigest()
                                 for name in ("run_model.py", "fields.py", "stress.py")},
                  saved_source_sha256=saved_config.get("source_sha256"), checkpoints=[])
    for path in checkpoint_paths(run, saved_config, options.epochs):
        field, checkpoint = load_field(path, device)
        field.eval().requires_grad_(True)
        normalization = checkpoint["normalization"]
        if not np.allclose(normalization["center_mm"], metadata["center_mm"]) or not np.isclose(normalization["scale_mm"], scale):
            raise ValueError("Checkpoint normalization differs from the diagnostic mesh")
        epoch = int(checkpoint.get("epoch", 0))
        weights = effective_weights(args, epoch)
        config = checkpoint.get("config", saved_config)
        axis, axis_source = reference_axis(config, epoch, field, data, args, device, weights["orientation"])
        rows = []
        vector_sums = None
        for batch_index, batch in enumerate(batches):
            variation, small, curvature, _, unit = regularization(field, data["train"][batch["interior"]],
                                                                 scale, args.curvature_radius_mm)
            stress_points = stress.points_epoch[batch["stress"]] if stress else None
            support, base, anchor, shared, orientation, _ = surface_losses(
                field, data, args.surface_batch, args.support_angle,
                surface_indices=batch["surface"], base_indices=batch["base"],
                collision_roots=stress_points, orientation_axis=axis,
                orientation_max_angle_deg=args.orientation_max_angle_deg)
            stress_loss = stress.loss(shared["grads"], batch["stress"]) if stress else unit*0
            losses = dict(stress=stress_loss, variation=variation, small_gradient=small,
                          curvature=curvature, gradient_norm=unit, support=support,
                          base=base, anchor=anchor, orientation=orientation)
            row, vectors = gradient_statistics(losses, weights, field.parameters(), options.include_disabled,
                                               verify_sum=batch_index == 0, return_vectors=True)
            rows.append(row)
            if vector_sums is None:
                vector_sums = {name: value.clone() for name, value in vectors.items()}
            else:
                for name, value in vectors.items():
                    vector_sums[name].add_(value)
            del vectors
            del losses, shared, variation, small, curvature, unit, support, base, anchor, orientation, stress_loss
        entry = dict(epoch=epoch, checkpoint=str(path), checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     weight_epoch=max(1, epoch), parameter_count=sum(p.numel() for p in field.parameters()),
                     orientation_reference_source=axis_source,
                     weights=weights, summary=summarize_batches(rows), batches=rows,
                     gradient_of_batch_mean=mean_gradient_statistics(vector_sums, len(rows), rows))
        answer["checkpoints"].append(entry)
        active = [(name, stats["weighted_gradient_l2"]["mean"]) for name, stats in entry["summary"]["components"].items()
                  if weights[name] > 0]
        print(f"{job.name}, epoch {epoch}: " + ", ".join(f"{name}={norm:.5g}" for name, norm in sorted(active, key=lambda item: -item[1])), flush=True)
        (output/"report.json").write_text(json.dumps(answer, indent=2, allow_nan=False), encoding="utf-8")
        del field, checkpoint
    return answer


def markdown_report(report):
    lines = ["# Neural-field loss-gradient audit", "",
             "Gradients are with respect to all trainable network parameters. Each checkpoint uses the same fixed diagnostic minibatches within its job. No optimization is performed.", "",
             "L2 norm shares describe relative gradient magnitudes, not fractions of improvement. Cosines below zero indicate opposing gradients. Cancellation ratio is ||sum weighted gradients|| / sum ||weighted gradient||. Adam preconditioning and momentum are not included.", "",
             "Both mean per-batch norms and gradients of the mean diagnostic loss are reported. The latter average gradient vectors before taking norms, reducing effects of minibatch noise. Batch-noise RMS is the across-batch gradient fluctuation, not a confidence interval.", "",
             "These are re-evaluations with the current loss implementations and each saved run's weights/schedules, not the exact gradients or minibatches used during training. Epoch 0 evaluates the initializer with first-epoch weights. Missing newer schedule options retain the runner's backward-compatible defaults. Collision-enabled epochs are unsupported.", ""]
    for job in report["jobs"]:
        lines += [f"## {Path(job['job']).name}", "", f"Device: {job['device']}; batches: {job['batches']}; stress sampling: {job['stress_sampling']}.", ""]
        for checkpoint in job["checkpoints"]:
            stats = checkpoint["summary"]
            lines += [f"### Epoch {checkpoint['epoch']}", "",
                      "| Loss | Weight | Mean weighted loss | Raw gradient L2 | Weighted gradient L2, mean [min, max] | Mean norm share |",
                      "|---|---:|---:|---:|---:|---:|"]
            for name, component in stats["components"].items():
                norm = component["weighted_gradient_l2"]
                raw = component["raw_gradient_l2"]
                lines.append(f"| {name} | {checkpoint['weights'][name]:.5g} | {component['weighted_loss']['mean']:.5g} | {raw['mean'] if raw is not None else 'disabled'} | {norm['mean']:.5g} [{norm['min']:.5g}, {norm['max']:.5g}] | {100*component['norm_share']['mean']:.1f}% |")
            lines += ["", f"Mean total gradient L2: {stats['total_gradient_l2']['mean']:.6g}; mean cancellation ratio: {stats['cancellation_ratio']['mean']:.4f}.", "",
                      "| Active pair | Mean cosine | Opposing batches |", "|---|---:|---:|"]
            for name, pairs in stats["cosine"].items():
                for other, cosine in pairs.items():
                    if cosine is not None:
                        lines.append(f"| {name} / {other} | {cosine['mean']:.4f} | {100*cosine['negative_fraction']:.0f}% |")
            lines.append("")
            mean = checkpoint["gradient_of_batch_mean"]
            lines += ["Gradient of the mean diagnostic loss (vectors averaged across batches):", "",
                      "| Loss | Weighted gradient L2 | Batch-noise RMS | Norm share |",
                      "|---|---:|---:|---:|"]
            for name, values in mean["components"].items():
                if checkpoint["weights"][name] > 0:
                    lines.append(f"| {name} | {values['weighted_gradient_l2']:.5g} | {values['batch_noise_rms']:.5g} | {100*values['norm_share']:.1f}% |")
            lines += ["", f"Total gradient of mean loss L2: {mean['total_gradient_l2']:.6g}; cancellation ratio: {mean['cancellation_ratio']:.4f}.", "",
                      "| Pair of mean gradients | Cosine |", "|---|---:|"]
            for name, pairs in mean["cosine"].items():
                for other, cosine in pairs.items():
                    if cosine is not None:
                        lines.append(f"| {name} / {other} | {cosine:.4f} |")
            lines.append("")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+", type=Path, help="Saved field-job folders, or their run folders")
    p.add_argument("--epochs", type=int, nargs="+", default=[0, -1], help="0 = initializer; -1 = latest; positive = saved numbered checkpoint")
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--seed", type=int, default=4142)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--include-disabled", action="store_true", help="Also compute unweighted gradients for losses with zero weight")
    p.add_argument("--output", type=Path, help="New report directory; existing directories are protected")
    options = p.parse_args(argv)
    if options.batches < 1 or options.seed < 0 or any(epoch < -1 for epoch in options.epochs):
        p.error("Batches must be positive; seed nonnegative; checkpoint epochs must be -1, 0, or positive")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    output = options.output or APP/"data"/"field_gradient_audits"/(datetime.now().strftime("%Y%m%d_%H%M%S_")+uuid4().hex[:8])
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(output=str(output), jobs=[])
    for index, job in enumerate(options.jobs):
        report["jobs"].append(audit_job(job, output/f"{index+1}_{job.name}", options))
        (output/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        (output/"report.md").write_text(markdown_report(report), encoding="utf-8")
    print(f"Report: {output / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
