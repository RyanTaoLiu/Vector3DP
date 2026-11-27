"""Summarize and render saved routing forests without modifying either one."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkCommonCore import vtkSMPTools


def host(mesh):
    mesh=mesh.copy(deep=True)
    points=np.asarray(mesh.points)[:,[0,2,1]].copy();points[:,1]*=-1
    mesh.points=points
    return mesh


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('candidate',type=Path)
    args=parser.parse_args()
    vtkSMPTools.SetBackend('Sequential')
    folders=[args.baseline.resolve(),args.candidate.resolve()]
    summaries=[json.loads((p/'summary.json').read_text()) for p in folders]
    reports=[json.loads((p/'module_report.json').read_text()) for p in folders]
    trees=[pv.read(p/'support_centerlines.vtp') for p in folders]
    if summaries[0]['input']!=summaries[1]['input']:raise ValueError('Input configurations differ.')
    count=reports[0]['seed_count']
    if count!=reports[1]['seed_count'] or not np.array_equal(trees[0].points[:count],trees[1].points[:count]):
        raise ValueError('Contact seeds differ.')
    parents=dict(trees[0].lines.reshape(-1,3)[:,1:].tolist())
    failed=[]
    for seed in range(count):
        node=seed
        while node in parents:node=parents[node]
        if not trees[0]['is_root'][node]:failed.append(seed)
    model=host(pv.read(summaries[0]['mesh']))
    plot=pv.Plotter(shape=(1,2),off_screen=True,window_size=(1500,950))
    for index,(tree,report) in enumerate(zip(trees,reports)):
        tree=host(tree);plot.subplot(0,index);plot.set_background('#f5f7f9')
        plot.add_mesh(model,color='#b8c3cc',opacity=.2)
        plot.add_mesh(tree,color='#19808b',opacity=.45,line_width=1)
        parents=dict(tree.lines.reshape(-1,3)[:,1:].tolist())
        for seed in failed:
            path=[seed]
            while path[-1] in parents:path.append(parents[path[-1]])
            plot.add_mesh(pv.lines_from_points(tree.points[path]),color='#cf4937' if index==0 else '#237a30',line_width=3)
        stalled=np.flatnonzero(tree['is_stalled'])
        if len(stalled):plot.add_points(tree.points[stalled],color='red',point_size=12,render_points_as_spheres=True)
        plot.add_text(('Before' if index==0 else 'Improved routing')+
                      f"\n{report['rooted_contacts']}/{report['seed_count']} rooted | {report['stalled_fronts']} stalled fronts",
                      font_size=13,color='#182535')
        plot.view_isometric();plot.reset_camera();plot.add_axes()
    plot.link_views()
    plot.show(screenshot=str(folders[1]/'routing_comparison.png'));plot.close()
    keys=['seed_count','rooted_contacts','unrooted_contacts','stalled_fronts','merges','planning_seconds',
          'cone_escape_attempts','cone_escape_steps']
    result=dict(baseline={k:reports[0].get(k) for k in keys},candidate={k:reports[1].get(k) for k in keys},
                same_input_configuration=True,same_contact_seeds=True,previously_unrooted_contacts=failed,
                recovery=reports[1].get('stalled_recovery'),
                verification=json.loads((folders[1]/'routing_verification.json').read_text()))
    runtime=Path(__file__).resolve().parents[2]/'CurvedSupportGenerator/runtime/SupportGenerationCurved'
    result['routing_source_sha256']={name:hashlib.sha256((runtime/name).read_bytes()).hexdigest()
        for name in ['progressive_skeleton.py','stalled_recovery.py']}
    (folders[1]/'routing_comparison.json').write_text(json.dumps(result,indent=2))
    print(folders[1]/'routing_comparison.json')


if __name__=='__main__':main()
