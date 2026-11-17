"""Profile fixed collision samples without updating a saved training model."""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import time

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
APP = Path(__file__).resolve().parents[1]
BUNDLE = APP.parent/'MultiAxisFieldGenerator'
sys.path.insert(0, str(BUNDLE/'runtime'))


def main():
    import numpy as np
    import torch
    from fields import load_field
    from collision import collision_loss, sample_abb_tool
    from run_model import prepare_data, regularization, surface_losses
    from root_sampling import PartRootDomain

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--checkpoint', default='epoch_000010.pt')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=4)
    parser.add_argument('--chunks', type=int, nargs='+', default=[32768,8192,4096])
    parser.add_argument('--optimized-only', action='store_true')
    parser.add_argument('--late-orientation', action='store_true', help='Include the checkpoint reference-cone surface queries.')
    parser.add_argument('--wait-for-export', action='store_true', help='Wait for this job to finish validation/export before using the GPU.')
    parser.add_argument('--batched-hessian', action='store_true', help='Also group Hessian vector products in optimized variants.')
    args = parser.parse_args()
    while args.wait_for_export and not (args.run.parent/'field_report.json').is_file():
        print('Waiting for the existing solve to finish validation/export before profiling.', flush=True)
        time.sleep(30)
    config = json.loads((args.run/'config.json').read_text())
    device = torch.device('cuda')
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(args.run/'cache', args.output/'cache')
    field, checkpoint = load_field(args.run/'checkpoints'/args.checkpoint, device)
    axis = None
    if args.late_orientation:
        axis = torch.tensor(checkpoint['config']['orientation_constraint']['reference_axis'], device=device)
    gate, _ = load_field(config['sdf_checkpoint'], device)
    gate.requires_grad_(False).eval()
    data, metadata = prepare_data(Path(config['mesh']), config['grid_spacing'], config['seed'],
        config['validation_count'], device, args.output, config['up_axis'], config['base_band_mm'])
    scale = metadata['scale_mm']
    domain = PartRootDomain(Path(config['volume_mesh']), metadata['center_mm'], scale, device)
    generator = torch.Generator(device=device).manual_seed(1234)
    pool = torch.tensor((domain.pool_mm-np.asarray(metadata['center_mm']))/scale, device=device, dtype=torch.float32)
    roots = torch.cat((pool[torch.randperm(len(pool), device=device, generator=generator)[:192]],
                       domain.sample(64, generator)))
    interior = data['train'][torch.randperm(len(data['train']),device=device,generator=generator)[:config['interior_batch']]]
    stress = data['train'][torch.randperm(len(data['train']),device=device,generator=generator)[:config['stress_batch']]]
    combined_roots = torch.cat((roots, stress))
    tool_spec = json.loads(Path(config['tool_config']).read_text())
    tool = sample_abb_tool(tool_spec, jitter=True, volume_samples=config['tool_volume_samples'],
                           generator=torch.Generator().manual_seed(1234)).to(device)
    rows = []

    def timed(function):
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = function()
        torch.cuda.synchronize()
        return result, time.perf_counter()-started

    # Interleave configurations so slowdowns from another GPU process affect
    # each configuration across the measurement period, rather than one block.
    variants = [(chunk, sparse, pruning) for chunk in args.chunks
                for sparse, pruning in (((True,True),) if args.optimized_only else
                                         ((False, False), (True, False), (True, True)))]
    reference_gradient = reference_loss = None
    for repeat in range(args.repeats+1):
        for chunk, sparse, pruning in variants:
            field.batched_hessian = args.batched_hessian and sparse
            field.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            reg, reg_time = timed(lambda: regularization(field, interior, scale, config['curvature_radius_mm']))
            options = dict(compute_support=False, compute_base=False, compute_anchor=False) if sparse else {}
            try:
                first, first_time = timed(lambda: surface_losses(field, data, config['surface_batch'],
                    config['support_angle'], torch.Generator(device=device).manual_seed(4321),
                    base_count=config['base_batch'], collision_roots=combined_roots,
                    orientation_axis=axis, orientation_max_angle_deg=config['orientation_max_angle_deg'], **options))
            except TypeError:
                if sparse:
                    continue
                raise
            output = {key:value[:len(roots)] for key,value in first[3].items()}
            col, col_time = timed(lambda: collision_loss(field, roots, tool, scale, data['bbox'], gate,
                root_output=output, chunk_size=chunk, sdf_chunk_size=chunk,
                normalize_collision_by_gradient=config['normalize_collision_by_gradient'],
                prune_zero_penalty=pruning))
            loss = (.02*reg[0]+reg[1]+.1*reg[2]+10000*col['loss']+
                    first[0]*0+first[1]*0+first[2]*0+
                    first[3]['grads'][len(roots):,0].square().mean()+first[4])
            _, backward_time = timed(loss.backward)
            vector = torch.cat([p.grad.detach().reshape(-1) for p in field.parameters() if p.grad is not None]).cpu()
            if reference_gradient is None:
                reference_gradient = vector.clone()
                reference_loss = float(loss.detach())
            torch.testing.assert_close(vector, reference_gradient, rtol=3e-3, atol=3e-6)
            assert abs(float(loss.detach())-reference_loss) < 1e-6
            row = dict(repeat=repeat, query_chunk=chunk, skip_disabled=sparse, prune_zero_penalty=pruning,
                batched_hessian=field.batched_hessian,
                regularization_seconds=reg_time, first_order_seconds=first_time,
                collision_forward_seconds=col_time, backward_seconds=backward_time,
                total_seconds=reg_time+first_time+col_time+backward_time,
                peak_allocated_mb=torch.cuda.max_memory_allocated()/1024**2,
                active_pairs=col['active_pairs'], total_pairs=col['total_pairs'],
                gradient_pairs=col['gradient_pairs'],
                max_parameter_gradient_error=float((vector-reference_gradient).abs().max()),
                loss=float(loss.detach()), collision_loss=float(col['loss'].detach()))
            if repeat:
                rows.append(row)
            print(json.dumps(row), flush=True)
            del loss, col, output, first, reg
    summary = []
    for chunk, sparse, pruning in variants:
        selected = [r for r in rows if r['query_chunk']==chunk and r['skip_disabled']==sparse and r['prune_zero_penalty']==pruning]
        if not selected:
            continue
        summary.append(dict(query_chunk=chunk, skip_disabled=sparse, prune_zero_penalty=pruning,
            **{key:statistics.median(r[key] for r in selected) for key in
               ('regularization_seconds','first_order_seconds','collision_forward_seconds','backward_seconds',
                'total_seconds','peak_allocated_mb')}))
    result = dict(checkpoint=str(args.run/'checkpoints'/args.checkpoint), late_orientation=args.late_orientation,
        rows=rows, summary=summary,
        scope='Same fixed root/tool/interior batches and unchanged weights; no model or optimizer updates. Stress-shaped synthetic term replaces the full stress dataset. Concurrent GPU work can affect timings.')
    (args.output/'profile.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(summary=summary), indent=2), flush=True)


if __name__ == '__main__':
    main()
