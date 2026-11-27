"""Inspect tool sampling and loss gradients at a saved field; never update it."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
BUNDLE=Path(__file__).resolve().parents[2]/'MultiAxisFieldGenerator'
sys.path.insert(0,str(BUNDLE/'runtime'))
import igl
import numpy as np
from scipy.spatial import cKDTree
import torch
from collision import collision_diagnostics,collision_loss,sample_abb_tool,scalar_values
from fields import load_field
from root_sampling import PartRootDomain
from run_model import prepare_data,regularization
from stress import StressConstraints


def audit(run,output,coverage_only=False):
    output.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((run/'config.json').read_text())
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    field,saved=load_field(run/'latest.pt',device)
    gate,_=load_field(cfg['sdf_checkpoint'],device)
    gate.eval().requires_grad_(False)
    normal=saved['normalization']; center=np.asarray(normal['center_mm']); scale=normal['scale_mm']
    with np.load(run/'nominal_validation/witnesses.npz') as data:
        witness_world=data['roots_mm'].copy(); obstacle_world=data['obstacles_mm'].copy()
    witness=torch.tensor((witness_world-center)/scale,dtype=torch.float32,device=device)
    obstacle=torch.tensor((obstacle_world-center)/scale,dtype=torch.float32,device=device)
    shutil.copytree(run/'cache',output/'cache')
    data,_=prepare_data(Path(cfg['mesh']),cfg['grid_spacing'],cfg['seed'],cfg['validation_count'],device,output,
                        cfg['up_axis'],cfg['base_band_mm'])
    domain=PartRootDomain(Path(cfg['volume_mesh']),center,scale,device,
                          cell_mm=cfg['root_cell_mm'],inset_mm=cfg['root_surface_inset_mm'])
    extra=torch.tensor((domain.pool_mm-center)/scale,dtype=torch.float32,device=device)
    pool=torch.unique(torch.cat((data['train'],extra)),dim=0)
    distances=cKDTree(pool.cpu().numpy()*scale+center).query(witness_world)[0]
    report=dict(run=str(run),known_failing_poses=len(witness),training_root_pool=len(pool),
                nearest_pool_root_distance_mm=dict(median=float(np.median(distances)),p95=float(np.quantile(distances,.95)),
                    max=float(distances.max()),within_0p1_mm=int((distances<=.1).sum()),within_1_mm=int((distances<=1.).sum())),
                coverage_probes=[],gradient_audits=[])
    with torch.no_grad():
        at_witness=scalar_values(gate,obstacle)
    report['known_witness_obstacle_rejected_by_sdf']=int((at_witness>=0).sum())
    seen=np.zeros(len(witness),dtype=bool)
    probes=[('dense',0)]+[('training_jitter',seed) for seed in (1234,2345,3456,4567)]
    if coverage_only:
        probes.append(('dense_with_volume',1234))
    for kind,seed in probes:
        volume_samples=1024 if kind=='dense_with_volume' else cfg['tool_volume_samples'] if kind=='training_jitter' else 0
        tool=sample_abb_tool(cfg['tool_config'],dense=kind.startswith('dense'),jitter=kind=='training_jitter',
            volume_samples=volume_samples,
            generator=torch.Generator().manual_seed(seed)).to(device)
        hits=[]; strata_hits=[]; volume_hits=[]; pairs=0
        strata_count=len(tool.offsets_mm)-3*volume_samples
        for batch in witness.split(128):
            out=collision_diagnostics(field,batch,tool,scale,data['bbox'],gate,
                topk_fraction=cfg['topk'],margin=cfg['margin'],
                normalize_collision_by_gradient=cfg['normalize_collision_by_gradient'],
                collision_gradient_epsilon=cfg['collision_gradient_epsilon'],chunk_size=32768,sdf_chunk_size=32768)
            mask=out['collision_mask']
            hits.append(mask.any(1).cpu().numpy()); pairs+=int(mask.sum())
            strata_hits.append(mask[:,:strata_count].any(1).cpu().numpy())
            volume_hits.append(mask[:,strata_count:].any(1).cpu().numpy())
        detected=np.concatenate(hits)
        if kind=='training_jitter': seen |= detected
        row=dict(kind=kind,seed=seed,tool_points=len(tool.offsets_mm),detected_poses=int(detected.sum()),collision_pairs=pairs,
            volume_points_per_component=volume_samples,strata_detected_poses=int(np.concatenate(strata_hits).sum()),
            volume_detected_poses=int(np.concatenate(volume_hits).sum()))
        report['coverage_probes'].append(row)
        print(json.dumps(row),flush=True)
    report['detected_across_four_training_jitters']=int(seen.sum())
    if coverage_only:
        report['scope']='Frozen final model at known nominal failing poses; no optimizer updates. Tool sampling changes only; the learned SDF gate is retained, so missed poses can also reflect gate exclusions. Strata include sidewalls, caps and cone radial/axial points; they are not exclusively surface points. Dense-plus-volume is a diagnostic, not a training change.'
        (output/'report.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(dict(output=str(output)),indent=2),flush=True)
        return
    vertices,faces=igl.read_triangle_mesh(cfg['mesh'])
    stress=StressConstraints(SimpleNamespace(**cfg),center,scale,device,vertices,faces)
    stress.count=len(data['train']); stress.resample(domain,torch.Generator(device=device).manual_seed(17))
    parameters=list(field.parameters())
    def gradient(loss):
        values=torch.autograd.grad(loss,parameters,allow_unused=True)
        vector=torch.cat([(value if value is not None else torch.zeros_like(parameter)).detach().reshape(-1)
                          for parameter,value in zip(parameters,values)]).cpu()
        if not torch.isfinite(vector).all(): raise FloatingPointError('Nonfinite diagnostic gradient')
        return vector
    for seed in (1234,2345,3456):
        gen=torch.Generator(device=device).manual_seed(seed)
        interior=data['train'][torch.randperm(len(data['train']),device=device,generator=gen)[:cfg['interior_batch']]]
        ids=torch.randperm(len(stress.points_epoch),device=device,generator=gen)[:cfg['stress_batch']]
        stress_points=stress.points_epoch[ids].detach().requires_grad_(True)
        stress_loss=cfg['stress_weight']*stress.loss(field(stress_points,compute_grads=True)['grads'],ids)
        stress_value=float(stress_loss.detach()); stress_gradient=gradient(stress_loss)
        reg=regularization(field,interior,scale,cfg['curvature_radius_mm'])
        geometry_loss=cfg['variation_weight']*reg[0]+cfg['small_gradient_weight']*reg[1]+cfg['curvature_weight']*reg[2]
        geometry_value=float(geometry_loss.detach()); geometry_gradient=gradient(geometry_loss)
        # Constructed late-stage batch: half pool coverage, quarter known
        # failures, quarter fresh geometry. It is not the historical batch.
        roots=torch.cat((pool[torch.randperm(len(pool),device=device,generator=gen)[:128]],
            witness[torch.randperm(len(witness),device=device,generator=gen)[:64]],domain.sample(64,gen)))
        tool=sample_abb_tool(cfg['tool_config'],jitter=True,volume_samples=cfg['tool_volume_samples'],
            generator=torch.Generator().manual_seed(seed)).to(device)
        col=collision_loss(field,roots,tool,scale,data['bbox'],gate,topk_fraction=cfg['topk'],margin=cfg['margin'],
            normalize_collision_by_gradient=cfg['normalize_collision_by_gradient'],chunk_size=32768,sdf_chunk_size=32768)
        value=float(col['loss'].detach()); collisions=int(col['collision_mask'].any(1).sum())
        collision_gradient=gradient(10000*col['loss'])
        base_gradient=stress_gradient+geometry_gradient
        dot=float(collision_gradient@base_gradient)
        denominator=float(collision_gradient.norm()*base_gradient.norm())
        row=dict(seed=seed,constructed_batch_colliding_roots=collisions,stress_weighted_loss=stress_value,
            geometry_weighted_loss=geometry_value,collision_weighted_loss_10k=10000*value,
            stress_gradient_norm=float(stress_gradient.norm()),geometry_gradient_norm=float(geometry_gradient.norm()),
            collision_gradient_norm_10k=float(collision_gradient.norm()),collision_gradient_norm_30k=float(3*collision_gradient.norm()),
            collision_to_other_gradient_ratio_10k=float(collision_gradient.norm()/base_gradient.norm()),
            collision_to_other_gradient_ratio_30k=float(3*collision_gradient.norm()/base_gradient.norm()),
            cosine_collision_vs_other=dot/denominator if denominator else None)
        report['gradient_audits'].append(row)
        print(json.dumps(row),flush=True)
    report['scope']='Frozen final model; no optimizer updates. Coverage probes use known nominal failing poses. Gradient batches deliberately include 64 known failing poses; they do not reproduce historical training batches. 30k gradients are the exact linear rescaling of 10k gradients.'
    (output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(output=str(output)),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--coverage-only',action='store_true',help='Skip gradient audits and include a denser interior-volume coverage probe')
    args=parser.parse_args()
    audit(args.run.resolve(),args.output.resolve(),coverage_only=args.coverage_only)
