"""Replay a saved model with updated growth and bounded recovery, preserving it."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from utils.curvedSupport import JOBS, execute_skeleton, load_job, new_job
from utils.bambuExport import read_export_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-job', type=Path, required=True)
    args = parser.parse_args()
    source = args.source_job.resolve()
    summary = json.loads((source/'skeleton/summary.json').read_text(encoding='utf-8'))
    original = json.loads((source/'skeleton/module_report.json').read_text(encoding='utf-8'))
    pipeline = load_job(source/'job.json')
    audit = new_job(JOBS/'update_checks')
    comparison = {'source_job':str(source), 'audit':str(audit), 'stages':[]}
    def record(name, folder, report):
        keys = ('seed_count','rooted_contacts','unrooted_contacts','stalled_fronts','iterations',
                'planning_seconds','total_seconds','clearance_escape_band_mm','clearance_escape_weight',
                'model_lift_review_recommended','stalled_recovery','warnings')
        comparison['stages'].append({'stage':name,'folder':str(folder), **{key:report[key] for key in keys if key in report}})
        (audit/'comparison.json').write_text(json.dumps(comparison,indent=2),encoding='utf-8')
        print(f"{name}: rooted={report['rooted_contacts']}, unrooted={report['unrooted_contacts']}, stalled={report['stalled_fronts']}",flush=True)
    record('original', source/'skeleton', original)
    options=[]
    keys=('step','angle','merge_distance','max_steps','clearance','contact_spacing','maximum_contacts',
          'overhang_angle','minimum_support_height','near_band','vertical_distance','landing_min_up_dot',
          'root_contact_radius','root_min_contact_radius','plate')
    for key in keys:
        if key in summary['arguments']:
            options.extend(['--'+key.replace('_','-'), summary['arguments'][key]])
    fresh = new_job(audit)
    tree = execute_skeleton(pipeline,fresh,'z',options)
    folder = read_export_path(tree,'curved_support_skeleton_source')
    report = json.loads((folder/'module_report.json').read_text(encoding='utf-8'))
    record('updated_growth',folder,report)
    if report['unrooted_contacts']:
        retry = new_job(audit)
        tree = execute_skeleton(pipeline,retry,'z',options+['--reroute-source',folder,
            '--reroute-search','wide','--reroute-radius',20,'--reroute-time-budget',8])
        recovered = read_export_path(tree,'curved_support_skeleton_source')
        report = json.loads((recovered/'module_report.json').read_text(encoding='utf-8'))
        record('updated_growth_and_wide_recovery',recovered,report)
    print(f'Comparison saved: {audit / "comparison.json"}',flush=True)


if __name__=='__main__':
    main()
