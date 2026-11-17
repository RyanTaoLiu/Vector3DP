"""Interleave old/new sampling workloads on one frozen model; no updates."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import time

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
BUNDLE = Path(__file__).resolve().parents[2]/'MultiAxisFieldGenerator'
sys.path.insert(0, str(BUNDLE/'runtime'))
import numpy as np
import torch
from collision import (ToolSamples, ToolWitnessBuffer, collision_loss, collision_diagnostics, sample_abb_tool,
                       tool_witness_loss)
from fields import load_field
from root_sampling import PartRootDomain
from run_model import prepare_data, regularization, surface_losses


def legacy_samples(config, seed, volume_samples=128):
    """Reconstruct the pre-coverage-change sample set, including RNG order.

    Use anchor-only sidewalls/caps, plus the old outer-only interlaced rings
    shifted by one shared height fraction. Point order changes at the upper
    outer rim, but the sample set and component-normalized objective do not.
    """
    config = dict(config, cylinder_axial_spacing_mm=1e9, cylinder_axial_jitter=False)
    gen = torch.Generator().manual_seed(seed)
    phases = torch.Generator().manual_seed(seed)
    torch.rand((), generator=phases)  # inner phase
    phase = float(torch.rand((), generator=phases))*2*math.pi/config['angular_samples']
    base = sample_abb_tool(config, jitter=True, generator=gen, volume_samples=0)
    fraction = float(torch.rand((), generator=gen))
    heights = torch.tensor(config['outer_heights'], dtype=torch.float64)+fraction*config['outer_height_jitter_mm']
    angle = torch.arange(config['angular_samples'], dtype=torch.float64)*(2*math.pi/config['angular_samples'])
    angle += phase+math.pi/config['angular_samples']
    radial = config['outer_radius']*torch.stack((angle.cos(), angle.sin()), 1)
    extra = torch.cat((radial[None].expand(len(heights), -1, -1),
                       heights[:, None, None].expand(-1, len(angle), 1)), 2).reshape(-1, 3).float()
    offsets, groups = [base.offsets_mm, extra], [base.component_ids, torch.full((len(extra),), 2)]
    for component in range(3):
        u = torch.rand(volume_samples, 3, generator=gen)
        if component == 0:
            z = min(config['inner_heights'])*u[:, 0].pow(1/3)
            radius = torch.minimum(z*math.tan(math.radians(config['cone_angle_degrees'])),
                                   torch.full_like(z, config['inner_radius']))*u[:, 1].sqrt()
        else:
            name = 'inner' if component == 1 else 'outer'
            lower, upper = min(config[name+'_heights']), max(config[name+'_heights'])
            upper += config['outer_height_jitter_mm'] if component == 2 else 0.
            z = lower+(upper-lower)*u[:, 0]
            radius = config[name+'_radius']*u[:, 1].sqrt()
        theta = u[:, 2]*(2*math.pi)
        offsets.append(torch.stack((radius*theta.cos(), radius*theta.sin(), z), 1))
        groups.append(torch.full((volume_samples,), component))
    tool = ToolSamples(torch.cat(offsets), torch.cat(groups))
    if config['angular_samples'] == 10 and volume_samples == 128:
        assert tool.counts == [208, 270, 380], tool.counts
    return tool


def verify_legacy(reference, gate, bbox, scale, center, device):
    """Match all four archived old-sampler detection probes before timing it."""
    previous = json.loads((reference.parent.parent/'sampling_audit/report.json').read_text())
    config = json.loads((reference/'config.json').read_text())
    with np.load(reference/'nominal_validation/witnesses.npz') as data:
        roots = torch.tensor((data['roots_mm']-np.asarray(center))/scale, dtype=torch.float32, device=device)
    field, _ = load_field(reference/'latest.pt', device)
    field.requires_grad_(False)
    result = []
    for archived in previous['coverage_probes']:
        if archived['kind'] != 'training_jitter':
            continue
        tool = legacy_samples(config['tool'], archived['seed'], config['tool_volume_samples']).to(device)
        detected = pairs = 0
        for batch in roots.split(128):
            out = collision_diagnostics(field, batch, tool, scale, bbox, gate,
                topk_fraction=config['topk'], margin=config['margin'], chunk_size=32768)
            detected += int(out['collision_mask'].any(1).sum())
            pairs += int(out['collision_mask'].sum())
        assert (detected, pairs) == (archived['detected_poses'], archived['collision_pairs']), (detected, pairs, archived)
        result.append(dict(seed=archived['seed'], detected_poses=detected, collision_pairs=pairs))
    print(json.dumps(dict(legacy_reference_verified=result)), flush=True)
    return result


def profile(run, output, repeats, reference=None, seed_memory=False, normalization_comparison=False):
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((run/'config.json').read_text())
    device = torch.device('cuda')
    torch.set_num_threads(4)
    model, checkpoint = load_field(run/'latest.pt', device)
    model.batched_hessian = True
    gate, _ = load_field(config['sdf_checkpoint'], device)
    gate.requires_grad_(False).eval()
    shutil.copytree(run/'cache', output/'cache')
    data, metadata = prepare_data(Path(config['mesh']), config['grid_spacing'], config['seed'],
        config['validation_count'], device, output, config['up_axis'], config['base_band_mm'])
    scale = metadata['scale_mm']
    domain = PartRootDomain(Path(config['volume_mesh']), metadata['center_mm'], scale, device,
                           cell_mm=config['root_cell_mm'], inset_mm=config['root_surface_inset_mm'])
    generator = torch.Generator(device=device).manual_seed(1234)
    pool = torch.tensor((domain.pool_mm-np.asarray(metadata['center_mm']))/scale, device=device, dtype=torch.float32)
    roots = torch.cat((pool[torch.randperm(len(pool), device=device, generator=generator)[:192]], domain.sample(64, generator)))
    interior = data['train'][torch.randperm(len(data['train']), device=device, generator=generator)[:config['interior_batch']]]
    stress = data['train'][torch.randperm(len(data['train']), device=device, generator=generator)[:config['stress_batch']]]
    combined = torch.cat((roots, stress))
    axis = checkpoint['config']['orientation_constraint']['reference_axis']
    axis = torch.tensor(axis, device=device) if axis is not None else None
    spec = config['tool']
    saved = torch.load(run/'online_witnesses.pt', weights_only=True)
    legacy_reference = verify_legacy(reference, gate, data['bbox'], scale, metadata['center_mm'], device) if reference else None
    memory_source = 'saved_final_training_bank'
    if seed_memory:
        # Measure an active 64-pair revisit budget separately from the final
        # training bank, which may have become empty. No optimizer updates.
        memory = ToolWitnessBuffer(config['online_witness_capacity'])
        with np.load(run/'nominal_validation/witnesses.npz') as samples:
            known = torch.tensor((samples['roots_mm']-np.asarray(metadata['center_mm']))/scale,
                                 dtype=torch.float32, device=device)
        for seed in (1234, 2345, 3456, 4567):
            probe = sample_abb_tool(spec, jitter=True, volume_samples=config['tool_volume_samples'],
                                    generator=torch.Generator().manual_seed(seed)).to(device)
            for batch in known.split(128):
                found = collision_diagnostics(model, batch, probe, scale, data['bbox'], gate,
                    topk_fraction=config['topk'], margin=config['margin'], chunk_size=32768)
                memory.observe(batch, probe, found, topk_fraction=config['topk'], margin=config['margin'])
            if len(memory) >= config['online_witness_batch']:
                break
        saved = memory.state()
        memory_source = 'diagnostic_discoveries_at_known_failing_poses_not_the_historical_training_bank'
        print(json.dumps(dict(seeded_memory_pairs=len(memory))), flush=True)
    variants = (['raw_collision', 'normalized_collision'] if normalization_comparison else
                ['old_sampling', 'new_sampling', 'new_sampling_and_memory'])
    rows = []
    for repeat in range(repeats+2):
        # Rotate execution order to reduce clock/load/order bias.
        order = variants[repeat % len(variants):]+variants[:repeat % len(variants)]
        for variant in order:
            normalized = variant == 'normalized_collision' if normalization_comparison else config['normalize_collision_by_gradient']
            model.zero_grad(set_to_none=True)
            memory = ToolWitnessBuffer(config['online_witness_capacity'])
            if saved['roots'] is not None:
                for name in ('roots', 'offsets_mm', 'components', 'normalizers'):
                    setattr(memory, name, saved[name].to(device))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            tool = (legacy_samples(spec, 1234, config['tool_volume_samples']) if variant == 'old_sampling'
                    else sample_abb_tool(spec, jitter=True, volume_samples=config['tool_volume_samples'],
                                         generator=torch.Generator().manual_seed(1234))).to(device)
            reg = regularization(model, interior, scale, config['curvature_radius_mm'])
            first = surface_losses(model, data, config['surface_batch'], config['support_angle'],
                torch.Generator(device=device).manual_seed(4321), base_count=config['base_batch'],
                collision_roots=combined, orientation_axis=axis,
                orientation_max_angle_deg=config['orientation_max_angle_deg'],
                compute_support=False, compute_base=False, compute_anchor=False)
            col = collision_loss(model, roots, tool, scale, data['bbox'], gate,
                root_output={key:value[:len(roots)] for key,value in first[3].items()},
                topk_fraction=config['topk'], margin=config['margin'],
                normalize_collision_by_gradient=normalized,
                chunk_size=config['field_query_batch'], sdf_chunk_size=config['sdf_query_batch'])
            loss = (config['variation_weight']*reg[0]+config['small_gradient_weight']*reg[1]
                    +config['curvature_weight']*reg[2]+config['collision_weight']*col['loss']
                    +first[3]['grads'][len(roots):, 0].square().mean()+first[4])
            witness_count = 0
            if variant == 'new_sampling_and_memory' or normalization_comparison:
                selected = memory.draw(config['online_witness_batch'])
                if selected is not None:
                    ids, witness_roots, offsets, normalizers = selected
                    witness_count = len(ids)
                    retained = tool_witness_loss(model, witness_roots, offsets, normalizers,
                        scale, data['bbox'], gate, margin=config['margin'],
                        normalize_collision_by_gradient=normalized,
                        chunk_size=config['field_query_batch'])
                    loss = loss+config['collision_weight']*retained['loss']
                    memory.retire(ids, retained['scores'])
                memory.observe(roots, tool, col, topk_fraction=config['topk'], margin=config['margin'])
            loss.backward()
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-started
            row = dict(repeat=repeat, variant=variant, seconds=elapsed,
                normalize_collision_by_gradient=normalized,
                tool_points=len(tool.offsets_mm), witness_pairs=witness_count,
                peak_allocated_mb=torch.cuda.max_memory_allocated()/1024**2,
                active_pairs=col['active_pairs'], gradient_pairs=col['gradient_pairs'])
            if repeat >= 2:
                rows.append(row)
            print(json.dumps(row), flush=True)
            del loss, col, first, reg, tool
    summary = {variant:dict(median_step_seconds=statistics.median(row['seconds'] for row in rows if row['variant'] == variant),
                           median_peak_allocated_mb=statistics.median(row['peak_allocated_mb'] for row in rows if row['variant'] == variant))
               for variant in variants}
    base = summary[variants[0]]['median_step_seconds']
    for variant in variants:
        summary[variant]['relative_time_to_reference'] = summary[variant]['median_step_seconds']/base
    result = dict(summary=summary, rows=rows, saved_memory_pairs=len(saved['roots']) if saved['roots'] is not None else 0,
        memory_source=memory_source,
        comparison='gradient normalization only' if normalization_comparison else 'sampling and memory',
        legacy_reference_verified=legacy_reference,
        scope='Interleaved warmed-up forward/backward steps on one unchanged saved model and fixed root/interior/stress-shaped batches. Includes CPU tool sampling, SDF/field queries and memory maintenance. No optimizer updates, file saving, mining or validation. A synthetic stress-shaped gradient term replaces FEA loss; broad root-stream maintenance is omitted equally in all variants. Concurrent load still affects timing.')
    (output/'profile.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(summary=summary), indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=9)
    parser.add_argument('--legacy-reference-run', type=Path, help='Verify reconstruction against the archived 50k sampling audit')
    parser.add_argument('--seed-from-known-failures', action='store_true', help='Benchmark active revisits using new diagnostic discoveries; no training')
    parser.add_argument('--normalization-comparison', action='store_true', help='Interleave raw and normalized losses with identical updated sampling and memory')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    profile(args.run.resolve(), args.output.resolve(), args.repeats,
            args.legacy_reference_run.resolve() if args.legacy_reference_run else None,
            args.seed_from_known_failures, args.normalization_comparison)
