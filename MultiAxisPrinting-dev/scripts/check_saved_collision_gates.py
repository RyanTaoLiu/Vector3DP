"""Recheck a saved layer field on identical poses using old/new/exact SDF gates.

This performs no optimization and does not modify the saved run. The tool-point
sampling is the original dense training-envelope validation, distinct from the
independent analytical nominal-enclosure test.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
BUNDLE=Path(__file__).resolve().parents[2]/'MultiAxisFieldGenerator'
sys.path.insert(0,str(BUNDLE/'runtime'))
import igl
import numpy as np
import torch
from collision import collision_diagnostics,sample_abb_tool
from fields import load_field
from validate_sdf import check_checkpoint


def check(run,new_sdf,output):
    if output.exists(): raise FileExistsError(output)
    cfg=json.loads((run/'config.json').read_text())
    old_sdf=Path(cfg['sdf_checkpoint'])
    saved,vertices,faces=check_checkpoint(new_sdf,Path(cfg['mesh']))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    field,checkpoint=load_field(run/'latest.pt',device)
    field.eval()
    normal=checkpoint['normalization']
    center=np.asarray(normal['center_mm']); scale=normal['scale_mm']
    if not np.allclose(center,saved['normalization']['center_mm']) or not np.isclose(scale,saved['normalization']['scale_mm']):
        raise ValueError('Field and SDF normalization differ.')
    with np.load(run/'validation_points.npz') as data: roots_mm=data['roots_mm'].copy()
    roots=torch.tensor((roots_mm-center)/scale,dtype=torch.float32,device=device)
    bbox=torch.tensor((np.stack((vertices.min(0),vertices.max(0)))-center)/scale,dtype=torch.float32,device=device)
    tool=sample_abb_tool(cfg['tool_config'],dense=True).to(device)
    old_gate,_=load_field(old_sdf,device)
    new_gate,_=load_field(new_sdf,device)
    def exact_gate(points,compute_grads=False):
        world=points.detach().cpu().numpy()*scale+center
        values=igl.signed_distance(world,vertices,faces)[0]
        return torch.tensor(values,dtype=points.dtype,device=device)
    results={name:dict(roots=len(roots),colliding_roots=0,colliding_pairs=0,active_pairs=0,total_pairs=0)
             for name in ('old_sdf','new_sdf','exact_mesh')}
    masks={name:[] for name in results}
    missed={name:dict(missed_collision_pairs=0,spurious_collision_pairs=0,part_points_rejected=0,outside_points_accepted=0)
            for name in ('old_sdf','new_sdf')}
    started=time.perf_counter()
    for offset in range(0,len(roots),128):
        batch=roots[offset:offset+128]
        outputs={}
        for name,gate in (('old_sdf',old_gate),('new_sdf',new_gate),('exact_mesh',exact_gate)):
            out=collision_diagnostics(field,batch,tool,scale,bbox,gate,
                topk_fraction=cfg['topk'],margin=cfg['margin'],
                normalize_collision_by_gradient=cfg['normalize_collision_by_gradient'],
                collision_gradient_epsilon=cfg['collision_gradient_epsilon'],chunk_size=32768,sdf_chunk_size=32768)
            outputs[name]=out
            counts=results[name]
            hit=out['collision_mask']
            counts['colliding_roots']+=int(hit.any(1).sum())
            counts['colliding_pairs']+=int(hit.sum())
            counts['active_pairs']+=out['active_pairs']; counts['total_pairs']+=out['total_pairs']
            masks[name].append(hit.any(1).cpu().numpy())
        exact=outputs['exact_mesh']
        for name in missed:
            out=outputs[name]
            missed[name]['missed_collision_pairs']+=int((exact['collision_mask'] & ~out['collision_mask']).sum())
            missed[name]['spurious_collision_pairs']+=int((~exact['collision_mask'] & out['collision_mask']).sum())
            missed[name]['part_points_rejected']+=int((exact['inside_mask'] & ~out['inside_mask']).sum())
            missed[name]['outside_points_accepted']+=int((~exact['inside_mask'] & out['inside_mask']).sum())
        print(f'Collision gate check: {min(offset+128,len(roots))}/{len(roots)} poses',flush=True)
    for counts in results.values(): counts['collision_root_fraction']=counts['colliding_roots']/len(roots)
    report=dict(run=str(run),field_checkpoint=str(run/'latest.pt'),
        field_sha256=hashlib.sha256((run/'latest.pt').read_bytes()).hexdigest(),
        old_sdf=str(old_sdf),new_sdf=str(new_sdf),new_sdf_sha256=hashlib.sha256(new_sdf.read_bytes()).hexdigest(),
        identical_root_and_tool_queries=True,tool_points=len(tool.offsets_mm),results=results,
        gate_errors_against_exact_mesh=missed,seconds=time.perf_counter()-started,
        note='Re-evaluation of the existing field, not retraining. Exact mesh membership still uses sampled tool points; it does not replace analytical nominal-enclosure validation.')
    output.mkdir(parents=True)
    np.savez_compressed(output/'root_classifications.npz',roots_mm=roots_mm,
                        **{name:np.concatenate(parts) for name,parts in masks.items()})
    (output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--new-sdf',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    check(args.run.resolve(),args.new_sdf.resolve(),args.output.resolve())
