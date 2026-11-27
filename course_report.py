"""Local course report CLI. Uses the interface's existing numerical runtime."""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'MultiAxisPrinting-dev/src')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    export=sub.add_parser('export',help='Report a saved .mapproject and selected scene datasets.')
    export.add_argument('project',type=Path)
    export.add_argument('--participant',help=argparse.SUPPRESS)  # Legacy scripts only; not needed for local comparisons.
    export.add_argument('--case',required=True);export.add_argument('--output',type=Path,default=Path('course_results'))
    for stage in ('field','layers','toolpaths'):
        export.add_argument('--'+stage,help='Exact scene item name; use none to omit an optional stage.')
        export.add_argument('--'+stage+'-origin',choices=['auto','participant','provided','refined','unknown'],default='auto')
    export.add_argument('--notes',default='')
    collect=sub.add_parser('collect',help='Compare saved local results from a folder of reports/bundles.')
    collect.add_argument('source',type=Path);collect.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    from course_reporting.report import export_result,collect_results
    if args.command=='collect':
        data=collect_results(args.source,args.output);print(json.dumps(data['summary'],indent=2));return
    from course_reporting.report import load_saved_project
    project=load_saved_project(args.project)
    result=export_result(project,args.output,args.participant,args.case,
        selections={stage:getattr(args,stage) for stage in ('field','layers','toolpaths')},
        origins={stage:getattr(args,stage+'_origin') for stage in ('field','layers','toolpaths')},notes=args.notes)
    print(json.dumps({key:value for key,value in result.items() if key!='submission'},indent=2))


if __name__=='__main__':main()
