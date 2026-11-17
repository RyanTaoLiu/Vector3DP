"""Audit spatial roles on cached real support slices without regenerating them."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pyvista as pv

APP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(APP.parent/'CurvedSupportGenerator/runtime'))
from SupportGenerationCurved.spatial_roles import region_specs,classify_patches
from SupportGenerationCurved.transferred_field import TransferredSupportField
from SupportGenerationCurved.tree_geometry import TaperedTree


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--all-layers',action='store_true')
    args=parser.parse_args()
    root=args.run.resolve()
    report=json.loads((root/'tree_geometry_report.json').read_text())
    records=json.loads((root/'tree_layer_manifest.json').read_text())
    lines=pv.read(root/'support_centerlines.vtp')
    edges=lines.lines.reshape(-1,3)[:,1:]
    direction=np.array([0.,1.,0.]);plate=report['build_plate_projection_mm']
    original=pv.read(Path(report['skeleton_source'])/'support_centerlines.vtp')
    roots=np.asarray(original.point_data['is_root'],dtype=bool)&(original.points@direction>plate+1e-6)
    rows=np.column_stack((lines.points[edges[:,0]],lines.points[edges[:,1]],
        lines.cell_data['radius_a'],lines.cell_data['radius_b'],lines.cell_data['kind']))
    summary=json.loads((root/'summary.json').read_text())
    geometry=TaperedTree(rows,pv.read(summary['mesh']).triangulate(),direction,plate,
        report['side_clearance'],report['contact_gap'],terminal_cap='rounded')
    geometry.model_contact_roots=original.points[roots]
    if report.get('transferred_support_field',{}).get('mode')!='relaxed':
        raise ValueError('This audit requires a saved relaxed tetrahedral support field.')
    field=TransferredSupportField(pv.read(root/'envelope_field.vtu'),None,geometry,mode='relaxed')
    schedule=np.loadtxt(root/'main_scalar_values.txt')
    specs=region_specs(schedule,[r['layer'] for r in records],geometry,field,
        contact_layers_below=report.get('contact_layers_below',0),margin=report['geometry_spacing'])
    selected={records[0]['layer'],records[len(records)//2]['layer'],*report.get('model_base_layer_indices',[])}
    if args.all_layers:selected={r['layer'] for r in records}
    results=[]
    for record in records:
        if record['layer'] not in selected:continue
        mesh=pv.read(record['file'])
        points=mesh.points.copy();faces=mesh.faces.copy()
        flags=classify_patches(mesh,record['layer'],specs)
        if not np.array_equal(points,mesh.points) or not np.array_equal(faces,mesh.faces):
            raise AssertionError('Role annotation changed geometry.')
        if len(flags)!=mesh.n_cells or np.any(flags>7):
            raise AssertionError('Invalid or incomplete cell classification.')
        results.append(dict(layer=record['layer'],old_roles=record['roles'],cells=mesh.n_cells,
            role_cell_counts={str(int(flag)):int(np.count_nonzero(flags==flag)) for flag in np.unique(flags)}))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    summary=dict(checked_layers=len(results),total_source_layers=len(records),
        checked_triangles=sum(r['cells'] for r in results),
        platform_layers=[r['layer'] for r in results if any(int(f)&1 for f in r['role_cell_counts'])],
        contact_layers=[r['layer'] for r in results if any(int(f)&2 for f in r['role_cell_counts'])],
        model_base_layers=[r['layer'] for r in results if any(int(f)&4 for f in r['role_cell_counts'])],
        mixed_role_layers=[r['layer'] for r in results if len(r['role_cell_counts'])>1])
    args.output.write_text(json.dumps(dict(source=str(root),flag_bits={'platform':1,'contact':2,'model_base':4},
        summary=summary,samples=results,geometry_modified=False),indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
